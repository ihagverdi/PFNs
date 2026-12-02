import pytest
import torch
from pfns.model.bar_distribution import BarDistributionConfig
from pfns.model.encoders import (
    EncoderConfig,
    InputNormalizationEncoderStep,
    NanHandlingEncoderStep,
    SeqEncStep,
    VariableNumFeaturesEncoderStep,
)
from pfns.model.transformer_config import TransformerConfig


def _model(encoder=None, features_per_group=2, attention_between_features=False):
    torch.manual_seed(0)
    return (
        TransformerConfig(
            criterion=BarDistributionConfig(
                borders=torch.linspace(-3, 3, 11).tolist(), full_support=True
            ),
            encoder=encoder,
            emsize=16,
            nhid=32,
            nlayers=2,
            nhead=2,
            features_per_group=features_per_group,
            attention_between_features=attention_between_features,
            model_extra_args={"zero_init": False},
        )
        .create_model()
        .eval()
    )


def test_variable_num_features_counts_training_rows_only():
    step = VariableNumFeaturesEncoderStep(num_features=2)
    x = torch.randn(6, 3, 2)
    x[:, :, 1] = 0.5  # constant feature
    changed = x.clone()
    changed[4, :, 1] = 2.0  # varies in a test row only

    out = step({"main": x}, single_eval_pos=4)["main"]
    out_changed = step({"main": changed}, single_eval_pos=4)["main"]

    assert torch.equal(out[:4], out_changed[:4])
    assert torch.equal(out[5], out_changed[5])
    # one of two features is used in the training rows: scale sqrt(2 / 1)
    assert torch.allclose(out[:4, :, 0], x[:4, :, 0] * 2**0.5)


@pytest.mark.parametrize("single_eval_pos", [0, 1])
def test_variable_num_features_with_fewer_than_two_training_rows(single_eval_pos):
    step = VariableNumFeaturesEncoderStep(num_features=2)
    x = torch.randn(5, 3, 2)
    changed = x.clone()
    changed[3:] += 1.0

    out = step({"main": x}, single_eval_pos=single_eval_pos)["main"]
    out_changed = step({"main": changed}, single_eval_pos=single_eval_pos)["main"]

    assert torch.equal(out, x)  # all features count as used: no rescaling
    assert torch.equal(out[:3], out_changed[:3])


def test_default_x_encoder_does_not_use_test_rows():
    model = _model(encoder=None)  # default x encoder with VariableNumFeatures
    x = torch.randn(2, 8, 2)
    x[:, :, 1] = 0.3
    changed = x.clone()
    changed[:, 6, 1] = 1.7  # only test row 6 changes, in the constant feature
    y = torch.randn(2, 5)

    with torch.no_grad():
        out = model(x=x, y=y, only_return_standard_out=False)
        out_changed = model(x=changed, y=y, only_return_standard_out=False)

    assert torch.equal(out["train_embeddings"], out_changed["train_embeddings"])
    assert torch.equal(out["standard"][:, 0], out_changed["standard"][:, 0])


def test_variable_num_features_without_features():
    step = VariableNumFeaturesEncoderStep(num_features=2)
    out = step({"main": torch.zeros(5, 3, 0)}, single_eval_pos=3)["main"]
    assert torch.equal(out, torch.zeros(5, 3, 2))


def test_nan_handling_replaces_infinite_values_by_the_finite_mean():
    step = NanHandlingEncoderStep()
    x = torch.tensor([[1.0], [float("inf")], [3.0], [float("-inf")], [float("nan")]])
    state = step({"main": x}, single_eval_pos=4)
    out, indicators = state["main"], state["nan_indicators"]

    assert torch.equal(step.feature_means_, torch.tensor([2.0]))
    assert torch.equal(out, torch.tensor([[1.0], [2.0], [3.0], [2.0], [2.0]]))
    assert indicators.flatten().tolist() == [0.0, 2.0, 0.0, 4.0, -2.0]


def test_infinite_training_target_gives_finite_predictions():
    model = _model(encoder=EncoderConfig())
    x = torch.randn(2, 8, 2)
    y = torch.randn(2, 5)
    y[1, 1] = float("inf")
    y[1, 2] = float("-inf")

    with torch.no_grad():
        out = model(x=x, y=y)

    assert torch.isfinite(out).all()


def _train_normalization_step():
    return InputNormalizationEncoderStep(
        normalize_on_train_only=True, normalize_x=True, remove_outliers=True
    )


def test_train_normalization_without_training_rows_does_not_use_test_rows():
    step = _train_normalization_step()
    x = 3.0 * torch.randn(6, 4, 2) + 1.0
    changed = x.clone()
    changed[1:] += torch.randn_like(changed[1:])

    out = step({"main": x}, single_eval_pos=0)["main"]
    out_changed = step({"main": changed}, single_eval_pos=0)["main"]

    assert torch.equal(out[0], out_changed[0])
    assert torch.equal(out, x)  # no statistics: the input is kept


def test_train_normalization_with_one_training_row():
    step = _train_normalization_step()
    x = 3.0 * torch.randn(6, 4, 2) + 1.0
    changed = x.clone()
    changed[1:] += 1.0

    out = step({"main": x}, single_eval_pos=1)["main"]
    out_changed = step({"main": changed}, single_eval_pos=1)["main"]

    assert torch.isfinite(out).all()
    # one row gives a mean but no spread: no outlier clipping, only centering
    assert torch.allclose(out, x - x[0])
    assert torch.allclose(out_changed[1:], out[1:] + 1.0)


class _ShiftStep(SeqEncStep):
    """A step that implements only _forward, as the SeqEncStep docstring allows."""

    def _forward(self, x, **kwargs):
        return (x + 1.0,)


def test_seq_enc_step_with_forward_only():
    x = torch.randn(5, 3, 2)
    out = _ShiftStep()({"main": x}, single_eval_pos=3)["main"]
    assert torch.equal(out, x + 1.0)
