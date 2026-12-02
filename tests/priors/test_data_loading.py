import pytest
import torch
from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.prior import Batch


def _get_batch(batch_size, seq_len, num_features, single_eval_pos, **kwargs):
    x = torch.randn(batch_size, seq_len, num_features)
    y = torch.randn(batch_size, seq_len)
    return Batch(x=x, y=y, target_y=y)


def _loader(num_steps, num_workers, loader_class=StandardDataLoader):
    sampler = BatchShapeSamplerConfig(batch_size=2, max_seq_len=5, max_num_features=2)
    loader = loader_class(
        get_batch_method=_get_batch,
        num_steps=num_steps,
        batch_shape_sampler_function=sampler.sample_batch_shape,
        num_workers=num_workers,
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
