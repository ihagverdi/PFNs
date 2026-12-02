import pytest
import torch
from pfns.model.transformer import TableTransformer


@pytest.mark.parametrize("n_train,n_test", [(4, 6), (6, 3)])
def test_rope_with_cached_trainset(n_train, n_test):
    torch.manual_seed(0)
    model = TableTransformer(
        ninp=32,
        nhead=2,
        nhid=64,
        nlayers=2,
        use_rope=True,
        attention_between_features=True,
        features_per_group=1,
        zero_init=False,
        batch_first=True,
    ).eval()
    x_train = torch.randn(2, n_train, 2)
    y_train = torch.randn(2, n_train)
    x_test = torch.randn(2, n_test, 2)

    with torch.no_grad():
        joint = model(x=torch.cat([x_train, x_test], 1), y=y_train)
        model.cache_trainset_representation = True
        model(x=x_train, y=y_train, test_x=x_test)  # fills the cache
        cached = model(x=None, y=None, test_x=x_test)
        cached_again = model(x=None, y=None, test_x=x_test)

    assert torch.allclose(cached, joint, atol=1e-5)
    assert torch.equal(cached_again, cached)
