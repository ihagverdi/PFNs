import torch
from pfns.model.transformer import TableTransformer


def test_empty_cache_without_attention_between_features():
    torch.manual_seed(0)
    model = TableTransformer(
        ninp=32,
        nhead=2,
        nhid=64,
        nlayers=2,
        attention_between_features=False,
        features_per_group=2,
        batch_first=True,
    ).eval()
    x = torch.randn(2, 8, 2)
    y = torch.randn(2, 5)

    with torch.no_grad():
        before = model(x=x, y=y)
        model.empty_trainset_representation_cache()  # nothing to empty
        after = model(x=x, y=y)

    assert torch.equal(before, after)
