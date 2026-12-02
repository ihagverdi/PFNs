import torch
from pfns.model.bar_distribution import BarDistributionConfig
from pfns.model.transformer_config import TransformerConfig


def _config(feature_positional_embedding="subspace"):
    return TransformerConfig(
        criterion=BarDistributionConfig(
            borders=torch.linspace(-3, 3, 11).tolist(), full_support=True
        ),
        emsize=16,
        nhid=32,
        nlayers=2,
        nhead=2,
        model_extra_args={
            "zero_init": False,
            "feature_positional_embedding": feature_positional_embedding,
        },
    )


def test_reloaded_model_has_the_same_feature_embeddings():
    torch.manual_seed(0)
    model = _config().create_model().eval()
    reloaded = _config().create_model().eval()
    reloaded.load_state_dict(model.state_dict())
    x = torch.randn(2, 8, 3)
    y = torch.randn(2, 5)

    with torch.no_grad():
        assert torch.equal(model(x=x, y=y), reloaded(x=x, y=y))
