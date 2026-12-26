"""Structured v1.4 sampler RNG state validation and deterministic chunk seed utilities.

Implements Phase 6.2.1 requirements:
- B1: Explicit structured schema v1.4 RNG state dictionaries with backend and
  RNG algorithm verification, rejecting incompatible combinations or silent casts.
- M1: Cryptographic deterministic chunk/slice seed derivation (BLAKE2b over canonical
  packed metadata, zero reliance on Python's randomized built-in hash()).
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Final

import torch

RNG_STATE_SCHEMA_VERSION: Final[str] = "1.4"
TORCH_LEGACY_BACKEND: Final[str] = "torch_legacy"
TORCH_GENERATOR_ALGORITHM: Final[str] = "torch_generator"
BATCHED_NEG_BACKEND: Final[str] = "batched_neg_v1"
TORCH_BATCHED_NEG_ALGORITHM: Final[str] = "torch_generator_batched_v1"
CPP_CSR_BACKEND: Final[str] = "cpp_csr"
SPLITMIX64_ALGORITHM: Final[str] = "splitmix64"

SUPPORTED_BACKEND_ALGORITHMS: Final[dict[str, set[str]]] = {
    TORCH_LEGACY_BACKEND: {TORCH_GENERATOR_ALGORITHM},
    BATCHED_NEG_BACKEND: {TORCH_BATCHED_NEG_ALGORITHM},
    "csr_v1": {"pcg64", "splitmix64"},
    "numpy_csr": {"pcg64"},
    CPP_CSR_BACKEND: {"pcg32", SPLITMIX64_ALGORITHM},
}

ACTIVE_IMPLEMENTED_BACKENDS: Final[dict[str, set[str]]] = {
    TORCH_LEGACY_BACKEND: {TORCH_GENERATOR_ALGORITHM},
    BATCHED_NEG_BACKEND: {TORCH_BATCHED_NEG_ALGORITHM},
    CPP_CSR_BACKEND: {SPLITMIX64_ALGORITHM},
}


def validate_backend_algorithm_pair(
    backend: str,
    rng_algorithm: str,
    *,
    require_implemented: bool = False,
) -> tuple[str, str]:
    """Validate sampler backend and RNG algorithm pairing."""
    if not isinstance(backend, str) or not backend:
        raise ValueError(f"Sampler backend must be a non-empty string, got {backend!r}.")
    if not isinstance(rng_algorithm, str) or not rng_algorithm:
        raise ValueError(
            f"Sampler rng_algorithm must be a non-empty string, got {rng_algorithm!r}."
        )

    allowed_algos = SUPPORTED_BACKEND_ALGORITHMS.get(backend)
    if allowed_algos is None:
        raise ValueError(
            f"Unknown sampler backend '{backend}'. "
            f"Supported backends: {sorted(SUPPORTED_BACKEND_ALGORITHMS)}."
        )
    if rng_algorithm not in allowed_algos:
        raise ValueError(
            f"Incompatible RNG algorithm '{rng_algorithm}' for sampler backend '{backend}'. "
            f"Expected one of {sorted(allowed_algos)}."
        )

    if require_implemented:
        active_algos = ACTIVE_IMPLEMENTED_BACKENDS.get(backend, set())
        if rng_algorithm not in active_algos:
            raise ValueError(
                f"Sampler backend '{backend}' with RNG algorithm '{rng_algorithm}' is not "
                f"implemented in this runtime. Active combinations: {ACTIVE_IMPLEMENTED_BACKENDS}."
            )

    return backend, rng_algorithm


def expected_torch_generator_state_bytes() -> int:
    """Return the exact ByteTensor length expected by torch.Generator.set_state()."""
    return int(torch.Generator(device="cpu").get_state().numel())


def _validate_uint8_generator_tensor(
    state: Any,
    *,
    expected_len: int | None = None,
    algorithm_label: str = TORCH_GENERATOR_ALGORITHM,
) -> torch.Tensor:
    """Validate raw 1D uint8 torch.Generator state tensor bytes."""
    if not isinstance(state, torch.Tensor):
        raise TypeError(
            f"Expected torch.Tensor RNG state for '{algorithm_label}', "
            f"got {type(state).__name__}."
        )
    if state.dtype != torch.uint8:
        raise ValueError(
            f"Invalid RNG state tensor dtype {state.dtype}: expected torch.uint8 "
            "(refusing silent numeric reinterpretation)."
        )
    if state.ndim != 1 or state.numel() == 0:
        raise ValueError(
            f"Invalid RNG state tensor shape {tuple(state.shape)}: "
            "expected non-empty 1D uint8 tensor."
        )
    req_len = expected_len if expected_len is not None else expected_torch_generator_state_bytes()
    if int(state.numel()) != req_len:
        raise ValueError(
            f"Invalid torch.Generator RNG state byte length {int(state.numel())}: "
            f"expected {req_len}."
        )
    return state.detach().cpu().clone()


def validate_torch_generator_tensor_state(
    state: Any,
    *,
    expected_len: int | None = None,
    active_backend: str = TORCH_LEGACY_BACKEND,
    active_algorithm: str = TORCH_GENERATOR_ALGORITHM,
) -> torch.Tensor:
    """Validate a raw torch.Generator state tensor without silent dtype reinterpretation."""
    if (
        active_backend != TORCH_LEGACY_BACKEND
        or active_algorithm != TORCH_GENERATOR_ALGORITHM
    ):
        raise ValueError(
            f"Cannot silently restore untagged torch.Tensor RNG state into sampler backend "
            f"'{active_backend}' with algorithm '{active_algorithm}'."
        )
    return _validate_uint8_generator_tensor(
        state,
        expected_len=expected_len,
        algorithm_label=TORCH_GENERATOR_ALGORITHM,
    )


def serialize_torch_generator_v14(
    generator: torch.Generator,
    *,
    seed: int,
    backend: str = TORCH_LEGACY_BACKEND,
    rng_algorithm: str = TORCH_GENERATOR_ALGORITHM,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a torch.Generator and sampler metadata into schema v1.4 RNG state dict."""
    validate_backend_algorithm_pair(backend, rng_algorithm, require_implemented=True)
    payload: dict[str, Any] = {
        "schema_version": RNG_STATE_SCHEMA_VERSION,
        "backend": backend,
        "rng_algorithm": rng_algorithm,
        "seed": int(seed),
        "state": generator.get_state().detach().cpu().clone(),
    }
    if extra:
        payload.update(extra)
    return payload


def validate_v14_sampler_rng_state(
    state: Any,
    *,
    expected_backend: str | None = None,
    expected_algorithm: str | None = None,
    expected_torch_state_len: int | None = None,
) -> dict[str, Any]:
    """Validate a schema v1.4 sampler RNG state dictionary strictly."""
    if not isinstance(state, dict):
        raise ValueError(
            f"Malformed v1.4 sampler RNG state: expected dict, got {type(state).__name__}."
        )

    if "schema_version" in state and state["schema_version"] != RNG_STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible v1.4 RNG state schema_version '{state['schema_version']}': "
            f"expected '{RNG_STATE_SCHEMA_VERSION}'."
        )

    for required_key in ("backend", "rng_algorithm", "state"):
        if required_key not in state or state[required_key] is None:
            raise ValueError(
                f"Malformed v1.4 sampler RNG state: missing or null '{required_key}'."
            )

    backend, rng_algorithm = validate_backend_algorithm_pair(
        state["backend"], state["rng_algorithm"], require_implemented=False
    )

    if expected_backend is not None and backend != expected_backend:
        raise ValueError(
            f"Incompatible sampler backend: checkpoint has '{backend}', "
            f"active sampler requires '{expected_backend}'."
        )
    if expected_algorithm is not None and rng_algorithm != expected_algorithm:
        raise ValueError(
            f"Incompatible sampler RNG algorithm: checkpoint has '{rng_algorithm}', "
            f"active sampler requires '{expected_algorithm}'."
        )

    if "seed" in state and state["seed"] is not None:
        if isinstance(state["seed"], bool) or not isinstance(state["seed"], int):
            raise ValueError(
                f"Malformed v1.4 sampler RNG state 'seed': expected int, got {state['seed']!r}."
            )

    for int_field in (
        "pass_counter",
        "active_chunk_index",
        "chunk_sequence_counter",
    ):
        if int_field in state and state[int_field] is not None:
            val = state[int_field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"Malformed v1.4 RNG state '{int_field}': "
                    f"expected non-negative int, got {val!r}."
                )

    if "stream_epoch" in state and state["stream_epoch"] is not None:
        val = state["stream_epoch"]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"Malformed v1.4 RNG state 'stream_epoch': expected int or None, got {val!r}."
            )

    if "active_chunk_timestamp" in state and state["active_chunk_timestamp"] is not None:
        ts = state["active_chunk_timestamp"]
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
            raise ValueError(
                f"Malformed v1.4 RNG state 'active_chunk_timestamp': "
                f"expected finite number, got {ts!r}."
            )

    raw_state = state["state"]
    if rng_algorithm == TORCH_GENERATOR_ALGORITHM:
        validated_tensor = validate_torch_generator_tensor_state(
            raw_state,
            expected_len=expected_torch_state_len,
            active_backend=backend,
            active_algorithm=rng_algorithm,
        )
        normalized = dict(state)
        normalized["state"] = validated_tensor
        return normalized

    if backend == BATCHED_NEG_BACKEND and rng_algorithm == TORCH_BATCHED_NEG_ALGORITHM:
        validated_tensor = _validate_uint8_generator_tensor(
            raw_state,
            expected_len=expected_torch_state_len,
            algorithm_label=TORCH_BATCHED_NEG_ALGORITHM,
        )
        normalized = dict(state)
        normalized["state"] = validated_tensor
        return normalized

    if backend == CPP_CSR_BACKEND and rng_algorithm == SPLITMIX64_ALGORITHM:
        if not isinstance(raw_state, dict):
            raise ValueError(
                f"Malformed v1.4 '{CPP_CSR_BACKEND}' RNG state: expected dict, "
                f"got {type(raw_state).__name__}."
            )
        sm_state = raw_state.get("splitmix_state")
        seq_cnt = raw_state.get("sequence_counter")
        if isinstance(sm_state, bool) or not isinstance(sm_state, int):
            raise ValueError(
                f"Malformed v1.4 '{CPP_CSR_BACKEND}' 'splitmix_state': "
                f"expected int, got {sm_state!r}."
            )
        if isinstance(seq_cnt, bool) or not isinstance(seq_cnt, int) or seq_cnt < 0:
            raise ValueError(
                f"Malformed v1.4 '{CPP_CSR_BACKEND}' 'sequence_counter': "
                f"expected non-negative int, got {seq_cnt!r}."
            )
        normalized = dict(state)
        normalized["state"] = {
            "splitmix_state": int(sm_state),
            "sequence_counter": int(seq_cnt),
        }
        return normalized

    return dict(state)


def derive_deterministic_chunk_seed(
    base_seed: int,
    stream_epoch: int,
    query_time: float | int,
    chunk_index: int,
    slice_lo: int = 0,
    slice_hi: int = 0,
) -> int:
    """Derive a collision-resistant deterministic 63-bit chunk/slice RNG seed.

    Uses BLAKE2b over packed binary fields rather than Python's process-salted hash().
    Every chunk at identical timestamp `t` (even with equal local bounds [lo, hi))
    receives an independent deterministic seed via `chunk_index`.
    """
    q_val = float(query_time)
    if not math.isfinite(q_val):
        raise ValueError(f"query_time must be finite for RNG derivation, got {query_time!r}.")
    if q_val == 0.0:
        q_val = 0.0  # Normalize IEEE -0.0

    base_bytes = str(int(base_seed)).encode("ascii")
    packed = base_bytes + b"\x00" + struct.pack(
        "<qdQQQ",
        int(stream_epoch),
        q_val,
        int(chunk_index),
        int(slice_lo),
        int(slice_hi),
    )
    digest = hashlib.blake2b(packed, digest_size=8, person=b"GS621RNG").digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)
