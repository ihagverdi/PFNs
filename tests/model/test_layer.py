import pytest
import torch
from pfns.model.bar_distribution import BarDistributionConfig
from pfns.model.encoders import EncoderConfig
from pfns.model.layer import PerFeatureLayer
from pfns.model.transformer_config import TransformerConfig


def _layer(attention_between_features, multiquery=False):
    torch.manual_seed(0)
    return PerFeatureLayer(
        d_model=16,
        nhead=2,
        dim_feedforward=32,
        zero_init=False,
        attention_between_features=attention_between_features,
        multiquery_item_attention_for_test_set=multiquery,
    ).eval()


@pytest.mark.parametrize(
    "attention_between_features,multiquery",
    [(False, False), (True, False), (True, True)],
)
def test_no_training_items_keeps_test_items_independent(
    attention_between_features, multiquery
):
    layer = _layer(attention_between_features, multiquery)
    num_feature_blocks = 3 if attention_between_features else 1
    state = torch.randn(2, 5, num_feature_blocks, 16)
    changed = state.clone()
    changed[:, 1:] += torch.randn_like(changed[:, 1:])

    with torch.no_grad():
        out = layer(state.clone(), single_eval_pos=0)
        out_changed = layer(changed, single_eval_pos=0)
        out_alone = layer(state[:, :1].clone(), single_eval_pos=0)

    assert torch.equal(out[:, 0], out_changed[:, 0])
    assert torch.allclose(out[:, :1], out_alone, atol=1e-6)


@pytest.mark.parametrize("attention_between_features", [False, True])
def test_no_context_predictions_do_not_depend_on_other_queries(
    attention_between_features,
):
    torch.manual_seed(0)
    model = (
        TransformerConfig(
            criterion=BarDistributionConfig(
                borders=torch.linspace(-3, 3, 11).tolist(), full_support=True
            ),
            encoder=EncoderConfig(),
            emsize=16,
            nhid=32,
            nlayers=2,
            nhead=2,
            features_per_group=1 if attention_between_features else 2,
            attention_between_features=attention_between_features,
            model_extra_args={"zero_init": False},
        )
        .create_model()
        .eval()
    )
    x = torch.randn(2, 6, 2)
    changed = x.clone()
    changed[:, 1:] += 1.0
    y = torch.zeros(2, 0)

    with torch.no_grad():
        out = model(x=x, y=y)
        out_changed = model(x=changed, y=y)
        out_alone = model(x=x[:, :1], y=y)

    assert torch.equal(out[:, 0], out_changed[:, 0])
    assert torch.allclose(out[:, :1], out_alone, atol=1e-6)
