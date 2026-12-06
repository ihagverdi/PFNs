import contextlib
import math
import os
from dataclasses import dataclass, replace
from functools import partial

import pytest
import torch
from pfns import train as train_module
from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.model.bar_distribution import (
    BarDistributionConfig,
    FullSupportBarDistribution,
)
from pfns.model.transformer_config import TransformerConfig
from pfns.optimizer import OptimizerConfig
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.prior import AdhocPriorConfig, Batch
from pfns.train import compute_loss, load_checkpoint, MainConfig, save_checkpoint, train
from pfns.utils import torch_nanmean
from torch import nn
from torch.amp import GradScaler
from torch.optim.optimizer import register_optimizer_step_post_hook


def _get_batch(batch_size, seq_len, num_features, single_eval_pos, **kwargs):
    x = torch.randn(batch_size, seq_len, num_features)
    y = x.sum(-1)
    return Batch(x=x, y=y, target_y=y)


def _config(**kwargs):
    return MainConfig(
        priors=[AdhocPriorConfig(get_batch_methods=_get_batch)],
        optimizer=OptimizerConfig("adam", lr=1e-3),
        model=TransformerConfig(
            criterion=BarDistributionConfig(
                borders=torch.linspace(-3, 3, 11).tolist(), full_support=True
            ),
            emsize=16,
            nhid=32,
            nlayers=1,
            nhead=2,
        ),
        batch_shape_sampler=BatchShapeSamplerConfig(
            batch_size=2, max_seq_len=6, max_num_features=2
        ),
        steps_per_epoch=2,
        train_mixed_precision=False,
        verbose=False,
        **kwargs,
    )


def _record_loaders(monkeypatch):
    """Make train() use data loaders that record their batches."""
    loaders = []

    class RecordingLoader(StandardDataLoader):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.batches = []
            loaders.append(self)

        def __iter__(self):
            for batch in super().__iter__():
                self.batches.append(batch)
                yield batch

    monkeypatch.setattr(
        train_module.data_loading, "StandardDataLoader", RecordingLoader
    )
    return loaders


def test_compute_loss_cross_entropy():
    torch.manual_seed(0)
    output = torch.randn(2, 4, 3)
    targets = torch.randint(0, 3, (2, 4)).float()
    criterion = nn.CrossEntropyLoss(weight=torch.ones(3), reduction="none")

    loss, nan_share = compute_loss(
        output, targets.clone(), criterion, n_targets_per_input=1, x_only_mode=False
    )

    expected = nn.functional.cross_entropy(
        output.reshape(-1, 3), targets.long().flatten()
    )
    assert torch.allclose(loss, expected)
    assert nan_share == 0.0


def test_compute_loss_cross_entropy_without_class_weights():
    torch.manual_seed(0)
    output = torch.randn(2, 4, 3)
    targets = torch.randint(0, 3, (2, 4)).float()
    criterion = nn.CrossEntropyLoss(reduction="none")

    loss, nan_share = compute_loss(
        output, targets.clone(), criterion, n_targets_per_input=1, x_only_mode=False
    )

    expected = nn.functional.cross_entropy(
        output.reshape(-1, 3), targets.long().flatten()
    )
    assert torch.allclose(loss, expected)
    assert nan_share == 0.0


def test_compute_loss_gaussian_nll():
    torch.manual_seed(0)
    output = torch.randn(2, 4, 2)
    targets = torch.randn(2, 4)
    criterion = nn.GaussianNLLLoss(reduction="none")

    loss, nan_share = compute_loss(
        output, targets.clone(), criterion, n_targets_per_input=1, x_only_mode=False
    )

    expected = nn.functional.gaussian_nll_loss(
        output[..., 0], targets, output[..., 1].abs()
    )
    assert torch.allclose(loss, expected)
    assert nan_share == 0.0


@pytest.mark.parametrize("x_only_mode", [False, True])
def test_compute_loss_gaussian_nll_nan_targets_give_finite_gradients(x_only_mode):
    torch.manual_seed(0)
    if x_only_mode:  # one target per feature
        output = torch.randn(2, 4, 3, 2, requires_grad=True)
        targets = torch.randn(2, 4, 3)
        nan_position = (0, 0, 1)
    else:
        output = torch.randn(2, 4, 2, requires_grad=True)
        targets = torch.randn(2, 4)
        nan_position = (0, 0)
    targets[nan_position] = float("nan")

    loss, _ = compute_loss(
        output,
        targets.clone(),
        nn.GaussianNLLLoss(reduction="none"),
        n_targets_per_input=1,
        x_only_mode=x_only_mode,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(output.grad).all()
    assert (output.grad[nan_position] == 0).all()


def _bar_distribution_losses(nan_positions):
    torch.manual_seed(0)
    criterion = FullSupportBarDistribution(torch.linspace(-3, 3, 11))
    output = torch.randn(2, 4, 10)
    targets = torch.randn(2, 4)
    for position in nan_positions:
        targets[position] = float("nan")
    loss, nan_share = compute_loss(
        output, targets.clone(), criterion, n_targets_per_input=1, x_only_mode=False
    )
    # The per-target losses in the shapes that compute_loss uses: (2, 4, 1).
    return loss, nan_share, criterion(output.unsqueeze(2), targets[..., None, None])


def test_compute_loss_averages_over_targets_that_are_not_nan():
    loss, nan_share, losses = _bar_distribution_losses([(0, 0), (0, 1)])

    expected = (losses[0, 2:].mean() + losses[1].mean()) / 2
    assert torch.allclose(loss, expected)
    assert nan_share == 0.0


def test_compute_loss_ignores_sequences_without_targets():
    loss, nan_share, losses = _bar_distribution_losses([(0, slice(None))])

    assert torch.allclose(loss, losses[1].mean())
    assert nan_share == 0.5


def test_compute_loss_without_nan_targets_is_unchanged():
    loss, nan_share, losses = _bar_distribution_losses([])

    # The formula of compute_loss before NaN targets were excluded.
    assert torch.equal(loss, torch_nanmean(losses.mean(-1).mean(1)))
    assert nan_share == 0.0


def test_compute_loss_mse_ignores_nan_targets():
    torch.manual_seed(0)
    output = torch.randn(2, 4, 1)
    targets = torch.randn(2, 4)
    targets[0, 0] = float("nan")
    criterion = nn.MSELoss(reduction="none")

    loss, _ = compute_loss(
        output, targets.clone(), criterion, n_targets_per_input=1, x_only_mode=False
    )

    errors = (output[..., 0] - targets) ** 2
    expected = (errors[0, 1:].mean() + errors[1].mean()) / 2
    assert torch.allclose(loss, expected)


def test_validation_batches_differ_from_training_batches(monkeypatch):
    loaders = _record_loaders(monkeypatch)
    c = _config(epochs=1, validation_period=1, num_workers=2)
    train(c, device="cpu", reusable_config=False)

    train_loader, test_loader = loaders
    assert len(train_loader.batches) == len(test_loader.batches) == 2
    for train_batch, test_batch in zip(train_loader.batches, test_loader.batches):
        assert not torch.equal(train_batch.x, test_batch.x)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_each_validation_uses_the_same_batches(monkeypatch, num_workers):
    loaders = _record_loaders(monkeypatch)
    c = _config(epochs=2, validation_period=1, num_workers=num_workers)
    train(c, device="cpu", reusable_config=False)

    test_batches = loaders[1].batches
    assert len(test_batches) == 4  # two validations of two steps
    for first, second in zip(test_batches[:2], test_batches[2:]):
        assert torch.equal(first.x, second.x)
        assert torch.equal(first.y, second.y)


def test_validation_keeps_the_training_batches(monkeypatch):
    def training_batches(validation_period):
        loaders = _record_loaders(monkeypatch)
        torch.manual_seed(0)
        c = _config(epochs=2, validation_period=validation_period, num_workers=0)
        train(c, device="cpu", reusable_config=False)
        return loaders[0].batches

    with_validation, without_validation = training_batches(1), training_batches(None)
    assert len(with_validation) == len(without_validation) == 4
    for first, second in zip(with_validation, without_validation):
        assert torch.equal(first.x, second.x)


def test_steps_with_nan_gradients_are_skipped(monkeypatch, capsys):
    def nan_loss(*args, **kwargs):
        loss, nan_share = compute_loss(*args, **kwargs)
        return loss * float("nan"), nan_share

    monkeypatch.setattr(train_module, "compute_loss", nan_loss)
    c = replace(_config(epochs=1, num_workers=0), verbose=True)
    torch.manual_seed(0)
    initial = dict(c.model.create_model().named_parameters())
    torch.manual_seed(0)
    model = train(c, device="cpu", reusable_config=False)["model"]

    for name, value in model.named_parameters():
        assert torch.equal(value, initial[name]), name
    assert "| skipped steps 2 " in capsys.readouterr().out


# Two epochs of three steps; the steps 1, 2 and 5, counted over both epochs, have
# a NaN loss.
_NAN_STEPS = {1, 2, 5}
_SKIPPED_STEPS_PER_EPOCH = [2, 1]


def _train_with_nan_steps(monkeypatch, make_scaler):
    """Train with mixed precision and the scaler of make_scaler.

    Returns the scalers that train() created, the result of each epoch, the
    number of optimizer steps that were taken and the trained model.
    """
    scalers = []

    def recording_scaler():
        scalers.append(make_scaler())
        return scalers[-1]

    num_losses = [0]

    def loss_with_nan_steps(*args, **kwargs):
        loss, nan_share = compute_loss(*args, **kwargs)
        if num_losses[0] in _NAN_STEPS:
            loss = loss * float("nan")
        num_losses[0] += 1
        return loss, nan_share

    epoch_results = []
    train_epoch = train_module.train_or_evaluate_epoch

    def recording_epoch(*args, **kwargs):
        epoch_results.append(train_epoch(*args, **kwargs))
        return epoch_results[-1]

    num_optimizer_steps = [0]

    def count_optimizer_step(optimizer, args, kwargs):
        num_optimizer_steps[0] += 1

    monkeypatch.setattr(train_module, "GradScaler", recording_scaler)
    monkeypatch.setattr(train_module, "compute_loss", loss_with_nan_steps)
    monkeypatch.setattr(train_module, "train_or_evaluate_epoch", recording_epoch)
    c = replace(
        _config(epochs=2, num_workers=0), steps_per_epoch=3, train_mixed_precision=True
    )
    handle = register_optimizer_step_post_hook(count_optimizer_step)
    try:
        model = train(c, device="cpu", reusable_config=False)["model"]
    finally:
        handle.remove()
    assert num_losses[0] == 6
    return scalers, epoch_results, num_optimizer_steps[0], model


@pytest.mark.parametrize("growth_interval", [1, 2000])
def test_steps_skipped_by_the_grad_scaler_are_counted(monkeypatch, growth_interval):
    """Each step that the GradScaler skips counts as skipped, and no other step.

    With growth_interval 1 the scale grows after every step that the scaler
    takes; with 2000 it stays the same.
    """
    scalers, epoch_results, num_optimizer_steps, model = _train_with_nan_steps(
        monkeypatch, partial(GradScaler, "cpu", growth_interval=growth_interval)
    )

    assert len(scalers) == 1 and scalers[0].is_enabled()
    assert [r.skipped_steps for r in epoch_results] == _SKIPPED_STEPS_PER_EPOCH
    assert num_optimizer_steps == 6 - len(_NAN_STEPS)
    for name, value in model.named_parameters():
        assert torch.isfinite(value).all(), name


def test_steps_with_nan_gradients_are_skipped_with_a_disabled_grad_scaler(
    monkeypatch,
):
    """Without CUDA, GradScaler() disables itself and would take every step."""

    def scaler_without_cuda():
        with monkeypatch.context() as m:
            m.setattr(torch.cuda, "is_available", lambda: False)
            with pytest.warns(UserWarning, match="CUDA is not available"):
                return GradScaler()

    scalers, epoch_results, num_optimizer_steps, model = _train_with_nan_steps(
        monkeypatch, scaler_without_cuda
    )

    assert len(scalers) == 1 and not scalers[0].is_enabled()
    assert [r.skipped_steps for r in epoch_results] == _SKIPPED_STEPS_PER_EPOCH
    assert num_optimizer_steps == 6 - len(_NAN_STEPS)
    for name, value in model.named_parameters():
        assert torch.isfinite(value).all(), name


@dataclass(frozen=True)
class _NoTrainingRowsAtEvenSteps(BatchShapeSamplerConfig):
    """Batch shapes without training rows at the even steps of an epoch."""

    def sample_batch_shape(self, epoch: int, step: int):
        shape = super().sample_batch_shape(epoch, step)
        return replace(shape, single_eval_pos=0 if step % 2 == 0 else 3)


class _CpuDistributedDataParallel(torch.nn.parallel.DistributedDataParallel):
    """DistributedDataParallel for a CPU model.

    train() passes the GPU of its rank as device_ids and output_device, which a
    CPU model does not take. All other arguments go to DistributedDataParallel.
    """

    def __init__(self, module, device_ids=None, output_device=None, **kwargs):
        super().__init__(module, **kwargs)


def test_distributed_training_through_steps_without_training_rows(
    monkeypatch, tmp_path
):
    """Without training rows the item attention weights get no gradient.

    DistributedDataParallel, as train() builds it, must still accept the steps
    after such a step. The run uses one process of the gloo backend on the CPU.
    """

    def init_single_process_group(device):
        torch.distributed.init_process_group(
            "gloo",
            store=torch.distributed.FileStore(str(tmp_path / "store"), 1),
            rank=0,
            world_size=1,
        )
        return True, 0, "cpu"

    monkeypatch.setattr(train_module, "init_dist", init_single_process_group)
    monkeypatch.setattr(
        torch.nn.parallel, "DistributedDataParallel", _CpuDistributedDataParallel
    )
    c = replace(
        _config(epochs=2, num_workers=0),
        batch_shape_sampler=_NoTrainingRowsAtEvenSteps(
            batch_size=2, max_seq_len=6, max_num_features=2
        ),
    )
    torch.manual_seed(0)
    try:
        result = train(c, device="cpu", reusable_config=False)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    assert math.isfinite(result["total_loss"])


def test_loaders_use_the_config_seed(monkeypatch):
    loaders = _record_loaders(monkeypatch)
    c = _config(epochs=1, validation_period=1, num_workers=0)
    train(c, device="cpu", reusable_config=False)

    assert len(loaders) == 2
    assert all(loader.seed == c.batch_shape_sampler.seed for loader in loaders)


def _resume(c):
    return train(
        c,
        device="cpu",
        reusable_config=False,
        load_object_function=partial(torch.load, weights_only=False),
    )


@pytest.mark.parametrize("num_workers", [0, 2])
def test_resume_continues_the_data_epochs(monkeypatch, tmp_path, num_workers):
    loaders = _record_loaders(monkeypatch)
    path = str(tmp_path / "checkpoint.pt")
    c = _config(
        epochs=2,
        num_workers=num_workers,
        train_state_dict_save_path=path,
        train_state_dict_load_path=path,
    )
    run_epoch = train_module.train_or_evaluate_epoch

    def stop_at_epoch_2(*args, epoch, **kwargs):  # as if the job ended there
        if epoch == 2:
            raise KeyboardInterrupt
        return run_epoch(*args, epoch=epoch, **kwargs)

    monkeypatch.setattr(train_module, "train_or_evaluate_epoch", stop_at_epoch_2)
    train(c, device="cpu", reusable_config=False)
    monkeypatch.setattr(train_module, "train_or_evaluate_epoch", run_epoch)
    _resume(c)

    first_run, resumed_run = loaders[0], loaders[2]  # 1 and 3 are for validation
    # batch.step is step + 10000 * epoch of the data
    assert sorted(batch.step for batch in first_run.batches) == [10000, 10001]
    assert sorted(batch.step for batch in resumed_run.batches) == [20000, 20001]


def test_resume_rejects_a_changed_config(tmp_path):
    path = str(tmp_path / "checkpoint.pt")
    c = _config(epochs=1, num_workers=0, train_state_dict_save_path=path)
    train(c, device="cpu", reusable_config=False)

    changed = replace(
        c,
        epochs=2,
        optimizer=OptimizerConfig("adam", lr=1e-2),
        train_state_dict_load_path=path,
    )
    with pytest.raises(ValueError, match=r"in: epochs, optimizer\.lr\. "):
        _resume(changed)


def test_resume_allows_other_paths_and_logging(tmp_path):
    first_path, second_path = str(tmp_path / "first.pt"), str(tmp_path / "second.pt")
    c = _config(epochs=1, num_workers=0, train_state_dict_save_path=first_path)
    train(c, device="cpu", reusable_config=False)

    resumed = replace(
        c,
        train_state_dict_save_path=second_path,
        train_state_dict_load_path=first_path,
        verbose=True,
        progress_bar=True,
        num_workers=1,
    )
    _resume(resumed)  # starts after the last epoch, so it trains no further


def test_checkpoint_keeps_the_loss_scale(tmp_path):
    c = _config(epochs=1)
    path = str(tmp_path / "checkpoint.pt")
    model = c.model.create_model()
    optimizer = c.optimizer.create_optimizer(model.parameters())
    scaler = GradScaler("cpu")
    scaler.scale(torch.tensor(1.0))  # creates the scale
    scaler.update(new_scale=8.0)
    save_checkpoint(model, optimizer, path, epoch=1, config=c, scaler=scaler)

    model = c.model.create_model()
    optimizer = c.optimizer.create_optimizer(model.parameters())
    resumed_scaler = GradScaler("cpu")
    load_checkpoint(
        model,
        optimizer,
        None,
        path,
        "cpu",
        load_function=partial(torch.load, weights_only=False),
        scaler=resumed_scaler,
    )

    assert resumed_scaler.get_scale() == 8.0


def _failing_torch_save(obj, f, *args, **kwargs):
    """Stand-in for torch.save that writes part of a file and then fails."""
    if isinstance(f, str):
        with open(f, "wb") as file:
            file.write(b"partial")
    else:
        f.write(b"partial")
    raise OSError("No space left on device")


@pytest.mark.parametrize("custom_save_function", [False, True])
def test_failed_checkpoint_save_raises(monkeypatch, tmp_path, custom_save_function):
    c = _config(epochs=1)
    model = c.model.create_model()
    optimizer = c.optimizer.create_optimizer(model.parameters())
    if custom_save_function:
        save_function = _failing_torch_save
    else:
        save_function = None
        monkeypatch.setattr(torch, "save", _failing_torch_save)

    with pytest.raises(OSError):
        save_checkpoint(
            model,
            optimizer,
            str(tmp_path / "checkpoint.pt"),
            epoch=1,
            config=c,
            save_function=save_function,
        )


def test_failed_checkpoint_save_keeps_the_previous_checkpoint(monkeypatch, tmp_path):
    c = _config(epochs=1)
    path = str(tmp_path / "checkpoint.pt")
    model = c.model.create_model()
    optimizer = c.optimizer.create_optimizer(model.parameters())
    save_checkpoint(model, optimizer, path, epoch=1, config=c)
    assert os.listdir(tmp_path) == ["checkpoint.pt"]

    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with contextlib.suppress(OSError):  # that it raises is tested on its own
        save_checkpoint(model, optimizer, path, epoch=2, config=c)
    monkeypatch.undo()

    assert torch.load(path, weights_only=False)["epoch"] == 1
    assert os.listdir(tmp_path) == ["checkpoint.pt"]


def test_checkpoint_in_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    c = _config(epochs=1)
    model = c.model.create_model()
    optimizer = c.optimizer.create_optimizer(model.parameters())
    save_checkpoint(model, optimizer, "checkpoint.pt", epoch=1, config=c)
    assert (tmp_path / "checkpoint.pt").exists()
