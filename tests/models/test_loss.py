"""Unit tests for MarginRankingLoss and optional BCELogitsContrastiveLoss.

Verifies Step 3.3.1 requirements:
- Margin loss direction: higher S(pos) decreases loss; higher S(neg) increases loss.
- Zero loss when the positive margin is satisfied (S(pos) >= S(neg) + gamma).
- Positive loss when ranking condition is violated (S(pos) < S(neg) + gamma).
- Multiple negatives per positive without silently changing weighting semantics.
- Flat negative tensors (B * K, 1) and 2D negative tensors (B, K).
- Empty batch behavior.
- Gradient propagation and mathematical correctness of derivatives.
- Invalid dimensions and non-finite input rejection (NaN / Inf).
- BCELogitsContrastiveLoss optional wrapper behavior.
"""

from __future__ import annotations

import pytest
import torch

from graphsentinel.models.loss import BCELogitsContrastiveLoss, MarginRankingLoss

# ==============================================================================
# MarginRankingLoss Direction & Value Invariant Tests
# ==============================================================================


def test_margin_ranking_loss_direction() -> None:
    """Increasing S(pos) must decrease loss; increasing S(neg) must increase loss."""
    loss_fn = MarginRankingLoss(margin=1.0)

    s_pos_base = torch.tensor([[2.0]])
    s_neg_base = torch.tensor([[1.5]])
    base_loss = loss_fn(s_pos_base, s_neg_base)

    # 1. Increase S(pos) -> Loss should decrease (or stay at 0)
    s_pos_higher = torch.tensor([[2.5]])
    loss_higher_pos = loss_fn(s_pos_higher, s_neg_base)
    assert loss_higher_pos < base_loss

    # 2. Increase S(neg) -> Loss should increase
    s_neg_higher = torch.tensor([[2.5]])
    loss_higher_neg = loss_fn(s_pos_base, s_neg_higher)
    assert loss_higher_neg > base_loss


def test_zero_loss_when_margin_satisfied() -> None:
    """When S(pos) >= S(neg) + gamma, the loss must be exactly 0.0."""
    loss_fn = MarginRankingLoss(margin=1.0)

    # Exact threshold: S(pos) - S(neg) == gamma (3.0 - 2.0 == 1.0)
    s_pos = torch.tensor([[3.0], [5.0], [10.0]])
    s_neg = torch.tensor([[2.0], [3.5], [1.0]])

    loss = loss_fn(s_pos, s_neg)
    assert loss.item() == 0.0

    # Margin exceeded: S(pos) - S(neg) > gamma
    s_pos_safe = torch.tensor([[4.0], [7.0], [15.0]])
    loss_safe = loss_fn(s_pos_safe, s_neg)
    assert loss_safe.item() == 0.0


def test_positive_loss_when_ranking_violated() -> None:
    """When S(pos) < S(neg) + gamma, the loss must match gamma - S(pos) + S(neg)."""
    margin = 1.0
    loss_fn = MarginRankingLoss(margin=margin)

    # Violation 1: s_pos = 1.0, s_neg = 2.0 -> loss = 1.0 - 1.0 + 2.0 = 2.0
    s_pos = torch.tensor([[1.0]])
    s_neg = torch.tensor([[2.0]])
    loss = loss_fn(s_pos, s_neg)
    assert torch.isclose(loss, torch.tensor(2.0))

    # Violation 2: Batch calculation
    s_pos_b = torch.tensor([[2.0], [1.0]])
    s_neg_b = torch.tensor([[2.5], [2.0]])
    # event 0: 1.0 - 2.0 + 2.5 = 1.5
    # event 1: 1.0 - 1.0 + 2.0 = 2.0
    # mean: (1.5 + 2.0) / 2 = 1.75
    loss_b = loss_fn(s_pos_b, s_neg_b)
    assert torch.isclose(loss_b, torch.tensor(1.75))


# ==============================================================================
# Multiple Negatives & Weighting Semantics Tests
# ==============================================================================


def test_multiple_negatives_handling_and_weighting_semantics() -> None:
    """Multiple negatives per positive must preserve per-positive weighting semantics.

    With negative_reduction='mean', each positive event contributes equal weight (1/B)
    to the loss, regardless of K. Duplicating identical negative samples does not scale loss.
    """
    loss_fn = MarginRankingLoss(margin=1.0, negative_reduction="mean", reduction="mean")

    s_pos = torch.tensor([[1.0], [2.0], [3.0]])

    # Single negative per positive (K=1)
    s_neg_k1 = torch.tensor([[2.0], [2.0], [2.0]])
    loss_k1 = loss_fn(s_pos, s_neg_k1)
    # pair 0: max(0, 1 - 1 + 2) = 2.0
    # pair 1: max(0, 1 - 2 + 2) = 1.0
    # pair 2: max(0, 1 - 3 + 2) = 0.0
    # mean: (2.0 + 1.0 + 0.0) / 3 = 1.0
    assert torch.isclose(loss_k1, torch.tensor(1.0))

    # Replicate negatives 5 times (K=5 identical negatives)
    s_neg_k5 = s_neg_k1.repeat(1, 5)  # (3, 5)
    loss_k5 = loss_fn(s_pos, s_neg_k5)

    # Invariant: Loss must remain exactly 1.0 because negative_reduction='mean'
    assert torch.isclose(loss_k5, loss_k1)

    # Test negative_reduction='sum' (explicitly scales by K)
    loss_fn_sum = MarginRankingLoss(margin=1.0, negative_reduction="sum", reduction="mean")
    loss_sum = loss_fn_sum(s_pos, s_neg_k5)
    assert torch.isclose(loss_sum, loss_k1 * 5)


def test_multiple_negatives_flat_tensor_alignment() -> None:
    """Flat negative tensors (B * K, 1) or (B * K,) must align correctly with (B, 1) positives."""
    loss_fn = MarginRankingLoss(margin=1.0)

    b = 2
    k = 3
    s_pos = torch.tensor([[1.0], [2.0]])  # (2, 1)

    # Flat negatives: (6, 1)
    s_neg_flat_2d = torch.tensor([[1.5], [2.0], [2.5], [1.0], [1.5], [2.0]])
    # 2D negatives: (2, 3)
    s_neg_2d = s_neg_flat_2d.view(b, k)

    loss_flat = loss_fn(s_pos, s_neg_flat_2d)
    loss_2d = loss_fn(s_pos, s_neg_2d)

    assert torch.isclose(loss_flat, loss_2d)

    # Flat 1D tensor: (6,)
    s_neg_flat_1d = s_neg_flat_2d.squeeze(-1)
    loss_1d = loss_fn(s_pos, s_neg_flat_1d)
    assert torch.isclose(loss_flat, loss_1d)


def test_reduction_modes() -> None:
    """Verify 'mean', 'sum', and 'none' reduction modes."""
    s_pos = torch.tensor([[1.0], [1.0]])
    s_neg = torch.tensor([[2.0], [3.0]])
    # loss 0: 1.0 - 1.0 + 2.0 = 2.0
    # loss 1: 1.0 - 1.0 + 3.0 = 3.0

    loss_mean = MarginRankingLoss(margin=1.0, reduction="mean")(s_pos, s_neg)
    loss_sum = MarginRankingLoss(margin=1.0, reduction="sum")(s_pos, s_neg)
    loss_none = MarginRankingLoss(margin=1.0, reduction="none")(s_pos, s_neg)

    assert torch.isclose(loss_mean, torch.tensor(2.5))
    assert torch.isclose(loss_sum, torch.tensor(5.0))
    assert torch.allclose(loss_none, torch.tensor([2.0, 3.0]))


# ==============================================================================
# Empty Batch & Non-Finite Validation Tests
# ==============================================================================


def test_empty_batch_handling_margin_loss() -> None:
    """Empty inputs (B=0) return zero scalar or empty tensor without crash."""
    loss_fn_mean = MarginRankingLoss(margin=1.0, reduction="mean")
    loss_fn_none = MarginRankingLoss(margin=1.0, reduction="none")

    empty_pos = torch.empty((0, 1), requires_grad=True)
    empty_neg = torch.empty((0, 1), requires_grad=True)

    out_mean = loss_fn_mean(empty_pos, empty_neg)
    assert out_mean.item() == 0.0
    assert out_mean.requires_grad  # Preserves autograd graph

    out_none = loss_fn_none(empty_pos, empty_neg)
    assert out_none.shape == (0,)


def test_invalid_dimensions_and_non_finite_inputs() -> None:
    """Loss function rejects non-finite values, incompatible dimensions, and invalid types."""
    loss_fn = MarginRankingLoss(margin=1.0)

    # 1. Non-finite values
    nan_tensor = torch.tensor([[float("nan")]])
    inf_tensor = torch.tensor([[float("inf")]])
    valid_tensor = torch.tensor([[1.0]])

    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        loss_fn(nan_tensor, valid_tensor)

    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        loss_fn(valid_tensor, inf_tensor)

    # 2. Incompatible shapes (B=3 vs length=4 not divisible by 3)
    s_pos = torch.randn((3, 1))
    s_neg_bad = torch.randn((4, 1))
    with pytest.raises(ValueError, match="Cannot align|Mismatched"):
        loss_fn(s_pos, s_neg_bad)

    # 3. 3D tensor input
    with pytest.raises(ValueError, match="must be a 1D or 2D tensor"):
        loss_fn(torch.randn((2, 2, 2)), torch.randn((2, 2)))

    # 4. Non-tensor inputs
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        loss_fn([1.0], torch.tensor([1.0]))  # type: ignore[arg-type]


# ==============================================================================
# Gradient Propagation Tests
# ==============================================================================


def test_gradient_propagation_margin_loss() -> None:
    """When ranking is violated, dL/dS(pos) = -1/B and dL/dS(neg) = +1/B."""
    b = 4
    s_pos = torch.tensor([[0.5], [1.0], [0.0], [2.0]], requires_grad=True)
    s_neg = torch.tensor([[1.5], [2.0], [1.0], [3.0]], requires_grad=True)

    loss_fn = MarginRankingLoss(margin=1.0, reduction="mean")
    loss = loss_fn(s_pos, s_neg)

    # All 4 violate margin:
    # diffs = [1 - 0.5 + 1.5, 1 - 1.0 + 2.0, 1 - 0.0 + 1.0, 1 - 2.0 + 3.0] = [2.0, 2.0, 2.0, 2.0]
    loss.backward()

    assert s_pos.grad is not None
    assert s_neg.grad is not None
    expected_pos_grad = torch.full((b, 1), -1.0 / b)
    expected_neg_grad = torch.full((b, 1), 1.0 / b)

    assert torch.allclose(s_pos.grad, expected_pos_grad)
    assert torch.allclose(s_neg.grad, expected_neg_grad)


def test_zero_gradient_when_margin_satisfied() -> None:
    """When margin is satisfied, gradients with respect to inputs must be exactly 0."""
    s_pos = torch.tensor([[5.0], [5.0]], requires_grad=True)
    s_neg = torch.tensor([[1.0], [1.0]], requires_grad=True)

    loss_fn = MarginRankingLoss(margin=1.0)
    loss = loss_fn(s_pos, s_neg)
    loss.backward()

    assert s_pos.grad is not None
    assert s_neg.grad is not None
    assert torch.allclose(s_pos.grad, torch.zeros((2, 1)))
    assert torch.allclose(s_neg.grad, torch.zeros((2, 1)))


# ==============================================================================
# BCELogitsContrastiveLoss Tests
# ==============================================================================


def test_bce_logits_contrastive_loss() -> None:
    """BCELogitsContrastiveLoss computes valid binary cross entropy and handles K negatives."""
    bce_loss_fn = BCELogitsContrastiveLoss(reduction="mean")

    s_pos = torch.tensor([[3.0], [2.0], [1.0], [4.0]])
    s_neg = torch.tensor([[-2.0, -1.0], [-3.0, -2.0], [-1.0, -2.0], [-4.0, -3.0]])

    loss = bce_loss_fn(s_pos, s_neg)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss.item() > 0.0

    # Gradient flows cleanly
    s_pos_grad = s_pos.clone().requires_grad_(True)
    s_neg_grad = s_neg.clone().requires_grad_(True)
    loss_with_grad = bce_loss_fn(s_pos_grad, s_neg_grad)
    loss_with_grad.backward()

    assert s_pos_grad.grad is not None and not torch.isnan(s_pos_grad.grad).any()
    assert s_neg_grad.grad is not None and not torch.isnan(s_neg_grad.grad).any()

    # Empty batch handling
    empty_pos = torch.empty((0, 1))
    empty_neg = torch.empty((0, 1))
    empty_loss = bce_loss_fn(empty_pos, empty_neg)
    assert empty_loss.item() == 0.0
