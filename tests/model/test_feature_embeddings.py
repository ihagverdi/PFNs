import pytest
import torch
from pfns.model.bar_distribution import BarDistributionConfig
from pfns.model.transformer import TableTransformer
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


@pytest.mark.parametrize(
    "feature_positional_embedding",
    ["normal_rand_vec", "uni_rand_vec", "learned", "subspace"],
)
def test_feature_embeddings_do_not_depend_on_dtype_or_device(
    feature_positional_embedding,
):
    model = TableTransformer(
        ninp=64,
        nhead=4,
        nhid=128,
        nlayers=1,
        feature_positional_embedding=feature_positional_embedding,
        seed=1,
    )

    def embeddings(dtype, device):
        model.to(device)
        x = torch.zeros(1, 1, 5, 64, dtype=dtype, device=device)
        with torch.no_grad():
            x, _ = model.add_embeddings(x, None, num_features=5, seq_len=1)
        return x.float().cpu()

    reference = embeddings(torch.float32, "cpu")
    in_bf16 = embeddings(torch.bfloat16, "cpu")
    assert torch.allclose(in_bf16, reference, rtol=1e-2, atol=1e-2)
    if torch.cuda.is_available():
        on_gpu = embeddings(torch.float32, "cuda")
        assert torch.allclose(on_gpu, reference, atol=1e-4)
