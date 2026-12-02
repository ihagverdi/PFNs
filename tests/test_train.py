import torch
from pfns import train as train_module
from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.model.bar_distribution import BarDistributionConfig
from pfns.model.transformer_config import TransformerConfig
from pfns.optimizer import OptimizerConfig
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.prior import AdhocPriorConfig, Batch
from pfns.train import compute_loss, MainConfig, train
from torch import nn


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


def test_validation_batches_differ_from_training_batches(monkeypatch):
    loaders = _record_loaders(monkeypatch)
    c = _config(epochs=1, validation_period=1, num_workers=2)
    train(c, device="cpu", reusable_config=False)

    train_loader, test_loader = loaders
    assert len(train_loader.batches) == len(test_loader.batches) == 2
    for train_batch, test_batch in zip(train_loader.batches, test_loader.batches):
        assert not torch.equal(train_batch.x, test_batch.x)
