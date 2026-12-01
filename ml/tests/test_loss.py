"""WTA ties and winner-only regression."""

import torch

from ml.loss import wta_loss


def test_exact_ade_tie_selects_lowest_mode():
    torch.manual_seed(0)
    target = torch.zeros(2, 4, 2)
    trajectories = torch.zeros(2, 3, 4, 2)
    trajectories[:, 0] = 1.0
    trajectories[:, 1] = -1.0  # same ADE as mode 0
    trajectories[:, 2] = 3.0
    logits = torch.zeros(2, 3, requires_grad=True)
    output = wta_loss(trajectories, logits, target, cls_weight=0.5)
    assert torch.equal(output.winners, torch.zeros(2, dtype=torch.long))
    assert torch.equal(output.win_counts, torch.tensor([2, 0, 0]))


def test_only_winner_receives_regression_gradient():
    target = torch.ones(1, 3, 2)
    trajectories = torch.zeros(1, 3, 3, 2, requires_grad=True)
    with torch.no_grad():
        trajectories[:, 0] = 0.2
        trajectories[:, 1] = 5.0
        trajectories[:, 2] = -4.0
    logits = torch.zeros(1, 3, requires_grad=True)
    output = wta_loss(trajectories, logits, target, cls_weight=0.0)
    output.total.backward()
    assert torch.count_nonzero(trajectories.grad[:, 0]) > 0
    assert torch.count_nonzero(trajectories.grad[:, 1]) == 0
    assert torch.count_nonzero(trajectories.grad[:, 2]) == 0
    assert torch.all(logits.grad == 0)


def test_classification_uses_raw_logits_and_default_weight():
    target = torch.zeros(1, 2, 2)
    trajectories = torch.zeros(1, 3, 2, 2)
    logits = torch.tensor([[0.0, 4.0, 0.0]], requires_grad=True)
    unscaled = wta_loss(trajectories, logits, target, cls_weight=0.5)
    scaled_logits = logits * 3
    scaled = wta_loss(trajectories, scaled_logits, target, cls_weight=0.5)
    assert not torch.allclose(unscaled.classification, scaled.classification)
    assert torch.allclose(unscaled.total, unscaled.regression + 0.5 * unscaled.classification)
