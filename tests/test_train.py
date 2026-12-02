import torch
from pfns.train import compute_loss
from torch import nn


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
