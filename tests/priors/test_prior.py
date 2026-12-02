import torch
from pfns.priors.prior import AdhocPriorConfig, Batch


def _get_batch(batch_size, seq_len, num_features, **kwargs):
    x = torch.zeros(batch_size, seq_len, num_features)
    y = torch.zeros(batch_size, seq_len)
    return Batch(x=x, y=y, target_y=y)


def test_adhoc_prior_without_prior_kwargs():
    get_batch = AdhocPriorConfig(get_batch_methods=_get_batch).create_get_batch_method()
    batch = get_batch(batch_size=2, seq_len=5, num_features=3)
    assert batch.x.shape == (2, 5, 3)
