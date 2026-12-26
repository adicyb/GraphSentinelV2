"""Vectorized temporal seed construction for subgraph sampling.

Implements Phase 6.2.10 Rank 2 remediation (Phase 6.2.12):
- Replaces Python ``set()`` membership loops, ``sorted()``, and per-element scalar
  tensor extraction (``int(t[k, c])``) with vectorized NumPy (CPU) and PyTorch (CUDA)
  unique+sorted seed assembly.
- Preserves exact sorted unique USER and HOST global ID sets, strict USER/HOST
  namespace separation, cold-start entity inclusion, and deterministic ordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from graphsentinel.graph.schema import NODE_HOST, NODE_USER

_INT64_MAX = np.iinfo(np.int64).max


def _validate_int_ndarray(arr: np.ndarray, name: str) -> np.ndarray:
    """Validate integer NumPy array and return an int64 view/array without uint64 overflow."""
    if arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > _INT64_MAX:
        raise ValueError(f"{name} contains values exceeding signed int64 max ({_INT64_MAX})")
    return arr if arr.dtype == np.int64 else arr.astype(np.int64, copy=False)


def _validate_int_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Validate integer PyTorch tensor dtype (rejecting float, bool, and complex)."""
    if tensor.dtype in (
        torch.bool,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ) or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")
    return tensor if tensor.dtype == torch.long else tensor.to(dtype=torch.long)


def _unique_sorted_from_parts_np(parts: list[np.ndarray]) -> torch.Tensor:
    """Return contiguous sorted unique CPU ``torch.long`` tensor from 1D int64 parts."""
    if not parts:
        return torch.empty(0, dtype=torch.long)

    non_empty = parts if all(p.size > 0 for p in parts) else [p for p in parts if p.size > 0]
    if not non_empty:
        return torch.empty(0, dtype=torch.long)

    flat = non_empty[0] if len(non_empty) == 1 else np.concatenate(non_empty)
    n = flat.size
    if n == 0:
        return torch.empty(0, dtype=torch.long)
    if n == 1:
        return torch.from_numpy(np.array(flat, dtype=np.int64, copy=True))

    # Avoid sorting + deduplicating when strict ascending uniqueness already holds.
    if bool(np.all(flat[1:] > flat[:-1])):
        return torch.from_numpy(np.array(flat, dtype=np.int64, copy=True))

    if n <= 512:
        sorted_arr = np.sort(flat, kind="mergesort")
        mask = np.empty(n, dtype=bool)
        mask[0] = True
        np.not_equal(sorted_arr[1:], sorted_arr[:-1], out=mask[1:])
        return torch.from_numpy(sorted_arr[mask])

    t_flat = torch.from_numpy(np.ascontiguousarray(flat, dtype=np.int64))
    return torch.unique(t_flat, sorted=True).contiguous()


def _unique_sorted_from_parts_torch(
    parts: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Return contiguous sorted unique ``torch.long`` tensor on ``device`` from 1D parts."""
    non_empty = [p for p in parts if p.numel() > 0]
    if not non_empty:
        return torch.empty(0, dtype=torch.long, device=device)

    flat = non_empty[0] if len(non_empty) == 1 else torch.cat(non_empty, dim=0)
    if flat.device != device:
        flat = flat.to(device)
    flat = flat.to(dtype=torch.long)

    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if flat.numel() == 1:
        return flat.contiguous().clone()

    if device.type == "cpu" and bool((flat[1:] > flat[:-1]).all()):
        return flat.contiguous().clone()

    return torch.unique(flat, sorted=True).contiguous()


def build_seeds_from_triples_np(
    pos_triples: np.ndarray | None = None,
    neg_triples: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Build sorted unique USER and HOST CPU seed tensors from NumPy triple arrays.

    Args:
        pos_triples: Optional array of positive triples with shape ``(B, 3)`` or empty.
        neg_triples: Optional array of negative triples with shape ``(B, 3)``,
            ``(B, K, 3)``, or empty.

    Returns:
        Dictionary ``{"user": LongTensor, "host": LongTensor}`` containing contiguous,
        sorted, deduplicated global entity IDs preserving separate namespaces.
    """
    u_parts: list[np.ndarray] = []
    h_parts: list[np.ndarray] = []

    if pos_triples is not None:
        pos_arr = _validate_int_ndarray(np.asarray(pos_triples), "pos_triples")
        if pos_arr.size > 0:
            if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
                raise ValueError(
                    f"pos_triples must have shape (B, 3), got {tuple(pos_arr.shape)}"
                )
            u_parts.append(pos_arr[:, 0])
            h_parts.append(pos_arr[:, 1])
            h_parts.append(pos_arr[:, 2])
        elif pos_arr.ndim not in (1, 2) or (pos_arr.ndim == 2 and pos_arr.shape[1] != 3):
            raise ValueError(
                f"Empty pos_triples must have shape (0,) or (0, 3), got {tuple(pos_arr.shape)}"
            )

    if neg_triples is not None:
        neg_arr = _validate_int_ndarray(np.asarray(neg_triples), "neg_triples")
        if neg_arr.size > 0:
            if neg_arr.ndim not in (2, 3) or neg_arr.shape[-1] != 3:
                raise ValueError(
                    f"neg_triples must have shape (B, 3) or (B, K, 3), got {tuple(neg_arr.shape)}"
                )
            neg_2d = neg_arr.reshape(-1, 3) if neg_arr.ndim == 3 else neg_arr
            u_parts.append(neg_2d[:, 0])
            h_parts.append(neg_2d[:, 1])
            h_parts.append(neg_2d[:, 2])
        elif neg_arr.ndim not in (1, 2, 3) or (
            neg_arr.ndim >= 2 and neg_arr.shape[-1] != 3
        ):
            raise ValueError(
                "Empty neg_triples must have trailing dim 3 or 1D empty, "
                f"got {tuple(neg_arr.shape)}"
            )

    return {
        NODE_USER: _unique_sorted_from_parts_np(u_parts),
        NODE_HOST: _unique_sorted_from_parts_np(h_parts),
    }


def build_seeds_from_triples(
    pos_triples: torch.Tensor | np.ndarray | None = None,
    neg_triples: torch.Tensor | np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized seed builder supporting CPU NumPy/PyTorch and CUDA PyTorch tensors."""
    target_dev: torch.device | None = (
        torch.device(device) if isinstance(device, str) else device
    )

    tensor_devices: list[torch.device] = []
    if isinstance(pos_triples, torch.Tensor):
        _validate_int_tensor(pos_triples, "pos_triples")
        tensor_devices.append(pos_triples.device)
    if isinstance(neg_triples, torch.Tensor):
        _validate_int_tensor(neg_triples, "neg_triples")
        tensor_devices.append(neg_triples.device)

    if target_dev is None:
        if tensor_devices:
            first_dev = tensor_devices[0]
            if any(d != first_dev for d in tensor_devices[1:]):
                raise ValueError(
                    "pos_triples and neg_triples reside on different devices; "
                    "pass explicit `device` to unify."
                )
            target_dev = first_dev
        else:
            target_dev = torch.device("cpu")

    # Fast CPU NumPy path when outputs stay on CPU.
    if target_dev.type == "cpu" and all(d.type == "cpu" for d in tensor_devices):
        pos_np = (
            pos_triples.detach().numpy()
            if isinstance(pos_triples, torch.Tensor)
            else pos_triples
        )
        neg_np = (
            neg_triples.detach().numpy()
            if isinstance(neg_triples, torch.Tensor)
            else neg_triples
        )
        return build_seeds_from_triples_np(pos_np, neg_np)

    # CUDA or cross-device PyTorch vectorized path.
    u_parts: list[torch.Tensor] = []
    h_parts: list[torch.Tensor] = []

    if pos_triples is not None:
        pos_t = (
            pos_triples.detach()
            if isinstance(pos_triples, torch.Tensor)
            else torch.as_tensor(pos_triples, dtype=torch.long, device=target_dev)
        )
        pos_t = _validate_int_tensor(pos_t, "pos_triples")
        if pos_t.device != target_dev:
            pos_t = pos_t.to(target_dev)
        if pos_t.numel() > 0:
            if pos_t.ndim != 2 or pos_t.shape[1] != 3:
                raise ValueError(
                    f"pos_triples must have shape (B, 3), got {tuple(pos_t.shape)}"
                )
            u_parts.append(pos_t[:, 0])
            h_parts.append(pos_t[:, 1])
            h_parts.append(pos_t[:, 2])
        elif pos_t.ndim not in (1, 2) or (pos_t.ndim == 2 and pos_t.shape[1] != 3):
            raise ValueError(
                f"Empty pos_triples must have shape (0,) or (0, 3), got {tuple(pos_t.shape)}"
            )

    if neg_triples is not None:
        neg_t = (
            neg_triples.detach()
            if isinstance(neg_triples, torch.Tensor)
            else torch.as_tensor(neg_triples, dtype=torch.long, device=target_dev)
        )
        neg_t = _validate_int_tensor(neg_t, "neg_triples")
        if neg_t.device != target_dev:
            neg_t = neg_t.to(target_dev)
        if neg_t.numel() > 0:
            if neg_t.ndim not in (2, 3) or neg_t.shape[-1] != 3:
                raise ValueError(
                    f"neg_triples must have shape (B, 3) or (B, K, 3), got {tuple(neg_t.shape)}"
                )
            neg_2d = neg_t.reshape(-1, 3) if neg_t.ndim == 3 else neg_t
            u_parts.append(neg_2d[:, 0])
            h_parts.append(neg_2d[:, 1])
            h_parts.append(neg_2d[:, 2])
        elif neg_t.ndim not in (1, 2, 3) or (neg_t.ndim >= 2 and neg_t.shape[-1] != 3):
            raise ValueError(
                f"Empty neg_triples must have trailing dim 3 or 1D empty, got {tuple(neg_t.shape)}"
            )

    return {
        NODE_USER: _unique_sorted_from_parts_torch(u_parts, target_dev),
        NODE_HOST: _unique_sorted_from_parts_torch(h_parts, target_dev),
    }


def slice_triples_np(
    triples: np.ndarray,
    sub_indices: Sequence[int],
) -> np.ndarray:
    """Slice a contiguous range or explicit index sequence from an integer triple array."""
    if isinstance(sub_indices, range) and sub_indices.step == 1:
        return triples[sub_indices.start : sub_indices.stop]
    return triples[np.asarray(sub_indices, dtype=np.int64)]


def build_seeds_from_slice_np(
    sub_indices: Sequence[int],
    pos_triples: np.ndarray,
    neg_triples: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Slice pre-extracted NumPy triples cleanly and construct sorted unique seed tensors."""
    pos_slice = slice_triples_np(pos_triples, sub_indices)
    neg_slice = None if neg_triples is None else slice_triples_np(neg_triples, sub_indices)
    return build_seeds_from_triples_np(pos_slice, neg_slice)


def build_seeds_from_pairs(
    sub_pairs: Sequence[tuple[Any, ...]],
) -> dict[str, torch.Tensor]:
    """Vectorized replacement for legacy paired tuple seed building.

    Accepts tuples whose elements match pipeline ``(anchor, pos_row, neg_row, ...)``.
    """
    if not sub_pairs:
        return {
            NODE_USER: torch.empty(0, dtype=torch.long),
            NODE_HOST: torch.empty(0, dtype=torch.long),
        }

    pos_triples = torch.stack([p[1] for p in sub_pairs], dim=0)
    neg_triples = torch.stack([p[2] for p in sub_pairs], dim=0)
    return build_seeds_from_triples(pos_triples=pos_triples, neg_triples=neg_triples)
