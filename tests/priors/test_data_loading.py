import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.priors import data_loading
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.prior import Batch


def _get_batch(batch_size, seq_len, num_features, single_eval_pos, **kwargs):
    x = torch.randn(batch_size, seq_len, num_features)
    y = torch.randn(batch_size, seq_len)
    return Batch(x=x, y=y, target_y=y)


def _loader(num_steps, num_workers, loader_class=StandardDataLoader, **kwargs):
    sampler = BatchShapeSamplerConfig(batch_size=2, max_seq_len=5, max_num_features=2)
    loader = loader_class(
        get_batch_method=_get_batch,
        num_steps=num_steps,
        batch_shape_sampler_function=sampler.sample_batch_shape,
        num_workers=num_workers,
        **kwargs,
    )
    loader.model = None
    return loader


@pytest.mark.parametrize("num_workers", [0, 2])
def test_loader_yields_each_step_once(num_workers):
    steps = [batch.step for batch in _loader(num_steps=3, num_workers=num_workers)]
    assert sorted(steps) == [10000, 10001, 10002]


class _LoaderSubclass(StandardDataLoader):
    pass


def test_loader_subclass_keeps_its_class():
    loader = _loader(num_steps=1, num_workers=0, loader_class=_LoaderSubclass)
    assert type(loader) is _LoaderSubclass


def test_loader_seed_selects_the_data():
    def batches(seed):
        return [batch.x for batch in _loader(num_steps=2, num_workers=2, seed=seed)]

    first, same, other = batches(0), batches(0), batches(1)
    assert all(torch.equal(a, b) for a, b in zip(first, same))
    assert not any(torch.equal(a, b) for a, b in zip(first, other))


def test_loader_with_a_fixed_epoch_rejects_persistent_workers():
    with pytest.raises(ValueError):
        _loader(num_steps=1, num_workers=2, fixed_epoch=1, persistent_workers=True)


def _worker_draws(monkeypatch, worker_id, rank, epoch):
    """Run worker_init_fn as one worker of one rank and return its first draws."""
    monkeypatch.setattr(data_loading.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(data_loading.dist, "get_rank", lambda: rank)
    worker_info = SimpleNamespace(dataset=SimpleNamespace(epoch_count=None))
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: worker_info)
    monkeypatch.setattr(torch, "set_num_threads", lambda num_threads: None)
    # worker_init_fn sets these variables; setenv restores them after the test.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")

    numpy_state, python_state = np.random.get_state(), random.getstate()
    with torch.random.fork_rng(devices=[]):
        data_loading.worker_init_fn(worker_id, epoch=epoch)
        draws = (torch.rand(1).item(), np.random.rand(), random.random())
    np.random.set_state(numpy_state)
    random.setstate(python_state)
    return draws


# Pairs of (worker_id, rank, epoch) whose seeds were equal under the former seed
# worker_id + 100 * rank + 10000 * epoch.
@pytest.mark.parametrize(
    "first, second",
    [((100, 0, 1), (0, 1, 1)), ((0, 100, 1), (0, 0, 2))],
)
def test_workers_draw_different_data(monkeypatch, first, second):
    first_draws = _worker_draws(monkeypatch, *first)
    second_draws = _worker_draws(monkeypatch, *second)
    for first_draw, second_draw in zip(first_draws, second_draws):
        assert first_draw != second_draw


def test_worker_draws_are_reproducible(monkeypatch):
    assert _worker_draws(monkeypatch, 1, 0, 1) == _worker_draws(monkeypatch, 1, 0, 1)
