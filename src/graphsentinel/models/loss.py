"""Contrastive ranking and classification loss objectives for GraphSentinel GNNs.

Implements Step 3.3.1:
- MarginRankingLoss: Primary contrastive objective contrasting observed authentication
  events against sampled-unobserved candidate events with gamma=1.0.
- Supports multiple negatives per positive without silently changing weighting semantics.
- BCELogitsContrastiveLoss: Optional binary cross-entropy wrapper kept clearly separate
  from the primary ranking objective.
- Strict input validation: dimension checking, non-finite rejection, and empty-input safety.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate that tensor contains only finite numbers (no NaN or Inf)."""
    if tensor.numel() > 0:
        if torch.isnan(tensor).any():
            raise ValueError(f"Non-finite values (NaN) detected in {name}")
        if torch.isinf(tensor).any():
            raise ValueError(f"Non-finite values (Inf) detected in {name}")


class MarginRankingLoss(nn.Module):
    """Contrastive Margin Ranking Loss for event link prediction.

    Objective:
        L = mean(max(0, gamma - S(pos) + S(neg)))

    Convention:
        S(pos): Score of observed authentication event (higher denotes stronger compatibility).
        S(neg): Score of sampled-unobserved candidate event.
        When S(pos) >= S(neg) + gamma, the margin is satisfied and the loss is 0.

    Multiple Negatives Support:
        When multiple negative candidate events (K > 1) are sampled per positive event:
        s_pos: Shape (B, 1) or (B,)
        s_neg: Shape (B, K) or flat (B * K, 1) or (B * K,)
        Weighting semantics are preserved by averaging over the K negatives per positive:
            L_i = (1 / K) * sum_{k=1}^K max(0, gamma - S(pos)_i + S(neg)_{i, k})
            L = mean_i(L_i)
        This ensures that each positive event contributes equal weight (1 / B) to the total
        loss regardless of the number of negative samples K.
    """

    def __init__(
        self,
        margin: float = 1.0,
        reduction: str = "mean",
        negative_reduction: str = "mean",
    ) -> None:
        super().__init__()
        if margin <= 0.0:
            raise ValueError(f"margin must be positive, got {margin}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Unsupported reduction '{reduction}'. Allowed: ['mean', 'sum', 'none']"
            )
        if negative_reduction not in ("mean", "sum"):
            raise ValueError(
                f"Unsupported negative_reduction '{negative_reduction}'. "
                "Allowed: ['mean', 'sum']"
            )

        self.margin = margin
        self.reduction = reduction
        self.negative_reduction = negative_reduction

    def forward(
        self,
        s_pos: torch.Tensor,
        s_neg: torch.Tensor,
    ) -> torch.Tensor:
        """Compute contrastive margin ranking loss.

        Args:
            s_pos: Compatibility scores for observed authentication events.
                   Shape (B, 1) or (B,).
            s_neg: Compatibility scores for sampled-unobserved candidate events.
                   Shape (B, 1), (B, K), or flat (B * K, 1) / (B * K,).

        Returns:
            Scalar loss tensor if reduction is 'mean' or 'sum', or (B,) if 'none'.
        """
        if not isinstance(s_pos, torch.Tensor):
            raise TypeError(f"s_pos must be a torch.Tensor, got {type(s_pos).__name__}")
        if not isinstance(s_neg, torch.Tensor):
            raise TypeError(f"s_neg must be a torch.Tensor, got {type(s_neg).__name__}")

        _validate_finite_tensor(s_pos, "s_pos")
        _validate_finite_tensor(s_neg, "s_neg")

        # Normalize s_pos shape to (B, 1)
        if s_pos.ndim == 1:
            s_pos_norm = s_pos.unsqueeze(-1)
        elif s_pos.ndim == 2:
            if s_pos.size(1) != 1:
                raise ValueError(
                    f"Expected s_pos to have shape (B, 1) or (B,), got {s_pos.shape}"
                )
            s_pos_norm = s_pos
        else:
            raise ValueError(
                f"s_pos must be a 1D or 2D tensor of shape (B, 1), got ndim={s_pos.ndim}"
            )

        batch_size = s_pos_norm.size(0)

        # Empty batch handling
        if batch_size == 0:
            if s_neg.numel() != 0:
                raise ValueError("s_pos is empty but s_neg contains elements")
            if self.reduction in ("mean", "sum"):
                device = s_pos.device
                requires_grad = s_pos.requires_grad or s_neg.requires_grad
                return torch.tensor(
                    0.0, dtype=torch.float32, device=device, requires_grad=requires_grad
                )
            return torch.empty((0,), dtype=torch.float32, device=s_pos.device)

        # Normalize s_neg shape to (B, K)
        if s_neg.ndim == 1:
            if s_neg.size(0) == batch_size:
                s_neg_norm = s_neg.unsqueeze(-1)
            elif s_neg.size(0) % batch_size == 0 and s_neg.size(0) > 0:
                k = s_neg.size(0) // batch_size
                s_neg_norm = s_neg.view(batch_size, k)
            else:
                raise ValueError(
                    f"Cannot align s_neg of length {s_neg.size(0)} "
                    f"with s_pos of length {batch_size}"
                )
        elif s_neg.ndim == 2:
            if s_neg.size(0) == batch_size:
                s_neg_norm = s_neg
            elif s_neg.size(1) == 1 and s_neg.size(0) % batch_size == 0 and s_neg.size(0) > 0:
                k = s_neg.size(0) // batch_size
                s_neg_norm = s_neg.view(batch_size, k)
            else:
                raise ValueError(
                    f"Mismatched dimensions: s_pos shape {s_pos_norm.shape}, "
                    f"s_neg shape {s_neg.shape}"
                )
        else:
            raise ValueError(
                f"s_neg must be a 1D or 2D tensor, got ndim={s_neg.ndim}"
            )

        # Broadcasted margin difference: (B, K)
        # Margin condition: s_pos >= s_neg + margin <=> margin - s_pos + s_neg <= 0
        diff = self.margin - s_pos_norm + s_neg_norm
        per_pair_loss = torch.clamp(diff, min=0.0)

        # Reduce across negative samples per positive event
        if self.negative_reduction == "mean":
            per_pos_loss = per_pair_loss.mean(dim=-1)  # (B,)
        else:
            per_pos_loss = per_pair_loss.sum(dim=-1)  # (B,)

        # Final reduction across batch
        if self.reduction == "mean":
            return per_pos_loss.mean()
        elif self.reduction == "sum":
            return per_pos_loss.sum()
        else:
            return per_pos_loss


class BCELogitsContrastiveLoss(nn.Module):
    """Optional Binary Cross-Entropy with Logits contrastive loss wrapper.

    Kept strictly separated from the primary MarginRankingLoss objective.
    Assigns target 1.0 to observed authentication events and 0.0 to sampled-unobserved candidates.
    """

    def __init__(
        self,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Unsupported reduction '{reduction}'. Allowed: ['mean', 'sum', 'none']"
            )
        self.reduction = reduction

    def forward(
        self,
        s_pos: torch.Tensor,
        s_neg: torch.Tensor,
    ) -> torch.Tensor:
        """Compute BCE with logits contrastive loss.

        Args:
            s_pos: Compatibility logits for observed authentication events.
                   Shape (B, 1) or (B,).
            s_neg: Compatibility logits for sampled-unobserved candidate events.
                   Shape (B, 1), (B, K), or flat (B * K, 1) / (B * K,).

        Returns:
            Scalar loss tensor if reduction is 'mean' or 'sum', or (B,) if 'none'.
        """
        if not isinstance(s_pos, torch.Tensor):
            raise TypeError(f"s_pos must be a torch.Tensor, got {type(s_pos).__name__}")
        if not isinstance(s_neg, torch.Tensor):
            raise TypeError(f"s_neg must be a torch.Tensor, got {type(s_neg).__name__}")

        _validate_finite_tensor(s_pos, "s_pos")
        _validate_finite_tensor(s_neg, "s_neg")

        # Normalize s_pos
        if s_pos.ndim == 1:
            s_pos_norm = s_pos.unsqueeze(-1)
        elif s_pos.ndim == 2:
            if s_pos.size(1) != 1:
                raise ValueError(f"Expected s_pos shape (B, 1), got {s_pos.shape}")
            s_pos_norm = s_pos
        else:
            raise ValueError(f"s_pos must be 1D or 2D, got ndim={s_pos.ndim}")

        batch_size = s_pos_norm.size(0)

        if batch_size == 0:
            if s_neg.numel() != 0:
                raise ValueError("s_pos is empty but s_neg contains elements")
            if self.reduction in ("mean", "sum"):
                device = s_pos.device
                requires_grad = s_pos.requires_grad or s_neg.requires_grad
                return torch.tensor(
                    0.0, dtype=torch.float32, device=device, requires_grad=requires_grad
                )
            return torch.empty((0,), dtype=torch.float32, device=s_pos.device)

        # Normalize s_neg
        if s_neg.ndim == 1:
            if s_neg.size(0) == batch_size:
                s_neg_norm = s_neg.unsqueeze(-1)
            elif s_neg.size(0) % batch_size == 0 and s_neg.size(0) > 0:
                k = s_neg.size(0) // batch_size
                s_neg_norm = s_neg.view(batch_size, k)
            else:
                raise ValueError("Cannot align s_neg with s_pos")
        elif s_neg.ndim == 2:
            if s_neg.size(0) == batch_size:
                s_neg_norm = s_neg
            elif s_neg.size(1) == 1 and s_neg.size(0) % batch_size == 0 and s_neg.size(0) > 0:
                k = s_neg.size(0) // batch_size
                s_neg_norm = s_neg.view(batch_size, k)
            else:
                raise ValueError("Mismatched dimensions between s_pos and s_neg")
        else:
            raise ValueError(f"s_neg must be 1D or 2D, got ndim={s_neg.ndim}")

        # Compute BCE loss components
        pos_targets = torch.ones_like(s_pos_norm)
        neg_targets = torch.zeros_like(s_neg_norm)

        loss_pos = F.binary_cross_entropy_with_logits(
            s_pos_norm, pos_targets, reduction="none"
        )  # (B, 1)
        loss_neg = F.binary_cross_entropy_with_logits(
            s_neg_norm, neg_targets, reduction="none"
        )  # (B, K)

        # Average over K negatives per positive
        loss_neg_mean = loss_neg.mean(dim=-1, keepdim=True)  # (B, 1)
        per_pos_loss = (0.5 * (loss_pos + loss_neg_mean)).squeeze(-1)  # (B,)

        if self.reduction == "mean":
            return per_pos_loss.mean()
        elif self.reduction == "sum":
            return per_pos_loss.sum()
        else:
            return per_pos_loss
