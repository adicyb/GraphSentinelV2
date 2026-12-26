"""Safe optional ctypes wrapper around the C++17/OpenMP Two-Tier CSR sampler kernel."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import threading
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

_DIR = Path(__file__).resolve().parent
_CPP_SOURCE = _DIR / "_native_csr.cpp"
_SO_PATH = _DIR / "_libnative_csr.so"
_LOAD_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None

_SEED_CALLBACK_TYPE = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)


class RelationCSRBuffersC(ctypes.Structure):
    _fields_ = [
        ("base_indptr", ctypes.POINTER(ctypes.c_int64)),
        ("base_num_nodes", ctypes.c_int64),
        ("base_nbr", ctypes.POINTER(ctypes.c_uint32)),
        ("base_slot", ctypes.POINTER(ctypes.c_int32)),
        ("sealed_indptr", ctypes.POINTER(ctypes.c_int64)),
        ("sealed_num_nodes", ctypes.c_int64),
        ("sealed_nbr", ctypes.POINTER(ctypes.c_uint32)),
        ("sealed_slot", ctypes.POINTER(ctypes.c_int32)),
        ("has_sealed", ctypes.c_int32),
        ("tail_head", ctypes.POINTER(ctypes.c_int32)),
        ("tail_deg", ctypes.POINTER(ctypes.c_int32)),
        ("tail_num_nodes", ctypes.c_int64),
        ("tail_nbr", ctypes.POINTER(ctypes.c_uint32)),
        ("tail_slot", ctypes.POINTER(ctypes.c_int32)),
        ("tail_next", ctypes.POINTER(ctypes.c_int32)),
        ("tail_committed_len", ctypes.c_int64),
        ("has_tail", ctypes.c_int32),
    ]


class StoreLastSeenBufferC(ctypes.Structure):
    _fields_ = [
        ("last_seen", ctypes.POINTER(ctypes.c_double)),
        ("size", ctypes.c_int64),
    ]


class SampleTopologyStatsC(ctypes.Structure):
    _fields_ = [
        ("num_sampled_users", ctypes.c_int64),
        ("num_sampled_hosts", ctypes.c_int64),
        ("edge_counts", ctypes.c_int64 * 3),
        ("total_edges", ctypes.c_int64),
        ("total_nodes", ctypes.c_int64),
        ("neighbors_examined", ctypes.c_int64),
        ("neighbors_selected", ctypes.c_int64),
        ("rejection_fallback_count", ctypes.c_int64),
        ("hop1_sampled_edges", ctypes.c_int64),
        ("hop2_sampled_edges", ctypes.c_int64),
        ("aborted_early", ctypes.c_int32),
        ("error_code", ctypes.c_int32),
    ]


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.gs_csr_ws_create.argtypes = []
    lib.gs_csr_ws_create.restype = ctypes.c_void_p

    lib.gs_csr_ws_destroy.argtypes = [ctypes.c_void_p]
    lib.gs_csr_ws_destroy.restype = None

    lib.gs_csr_sample_topology.argtypes = [
        ctypes.c_void_p,  # ws
        ctypes.POINTER(RelationCSRBuffersC),  # rels_6
        ctypes.POINTER(StoreLastSeenBufferC),  # stores_3
        ctypes.POINTER(ctypes.c_uint32),  # seed_users
        ctypes.c_int64,  # num_seed_users
        ctypes.POINTER(ctypes.c_uint32),  # seed_hosts
        ctypes.c_int64,  # num_seed_hosts
        ctypes.POINTER(ctypes.c_int64),  # fanout
        ctypes.c_int32,  # num_hops
        ctypes.c_double,  # eff_query_time
        ctypes.c_int64,  # early_abort_edges
        ctypes.c_int32,  # mode
        ctypes.c_uint64,  # fixed_seed
        _SEED_CALLBACK_TYPE,  # seed_cb
        ctypes.c_void_p,  # seed_cb_data
        ctypes.c_int32,  # omp_min_frontier
        ctypes.POINTER(SampleTopologyStatsC),  # out_stats
    ]
    lib.gs_csr_sample_topology.restype = ctypes.c_int

    lib.gs_csr_copy_results.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.gs_csr_copy_results.restype = ctypes.c_int


def _needs_rebuild(cpp_path: Path, so_path: Path) -> bool:
    if not so_path.exists():
        return True
    try:
        return cpp_path.stat().st_mtime > so_path.stat().st_mtime
    except OSError:
        return True


def _try_compile_native_csr() -> bool:
    if not _CPP_SOURCE.exists():
        return False
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        return False
    tmp_so = _DIR / f"_libnative_csr.{os.getpid()}.tmp.so"
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-fopenmp",
        "-shared",
        "-fPIC",
        str(_CPP_SOURCE),
        "-o",
        str(tmp_so),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if res.returncode != 0:
            # Retry cleanly without -fopenmp if OpenMP flags are unavailable on host compiler
            cmd_no_omp = [c for c in cmd if c != "-fopenmp"]
            res = subprocess.run(
                cmd_no_omp, capture_output=True, text=True, timeout=60, check=False
            )
            if res.returncode != 0:
                logger.warning("Native CSR compilation failed: %s", res.stderr.strip())
                return False
        tmp_so.replace(_SO_PATH)
        return True
    except Exception as exc:
        logger.warning("Native CSR compilation error: %s", exc)
        return False
    finally:
        if tmp_so.exists():
            try:
                tmp_so.unlink()
            except OSError:
                pass


def get_native_csr_lib() -> ctypes.CDLL | None:
    """Load (and lazily compile if needed) the optional C++17 CSR shared library."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LOAD_ERROR
    if _LOAD_ATTEMPTED:
        return _CACHED_LIB
    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _CACHED_LIB
        _LOAD_ATTEMPTED = True
        try:
            if _needs_rebuild(_CPP_SOURCE, _SO_PATH):
                _try_compile_native_csr()
            if not _SO_PATH.exists():
                _LOAD_ERROR = "Compiled _native_csr.so not present."
                return None
            lib = ctypes.CDLL(str(_SO_PATH))
            _configure_signatures(lib)
            _CACHED_LIB = lib
            return lib
        except Exception as exc:
            _LOAD_ERROR = str(exc)
            logger.warning("Falling back to pure-Python CSR sampler (%s).", exc)
            return None


def is_native_csr_available() -> bool:
    """Return True if the optional native C++17/OpenMP CSR backend is usable."""
    return get_native_csr_lib() is not None


def _as_ptr(arr: np.ndarray, ctype_ptr: Any) -> Any:
    if arr.size == 0:
        return ctypes.cast(0, ctype_ptr)
    return arr.ctypes.data_as(ctype_ptr)


def _destroy_ws(lib: ctypes.CDLL, ws_ptr: int) -> None:
    if ws_ptr:
        lib.gs_csr_ws_destroy(ctypes.c_void_p(ws_ptr))


class NativeCSRWorkspaceHandle:
    """Lifetime-safe wrapper around a reusable C++ NativeCSRWorkspace."""

    def __init__(self) -> None:
        lib = get_native_csr_lib()
        if lib is None:
            raise RuntimeError(
                f"Native CSR backend unavailable: {_LOAD_ERROR or 'compilation failed'}"
            )
        self._lib = lib
        ws_ptr = int(lib.gs_csr_ws_create())
        if not ws_ptr:
            raise MemoryError("Failed to allocate NativeCSRWorkspace.")
        self._ws_ptr = ctypes.c_void_p(ws_ptr)
        self._finalizer = weakref.finalize(self, _destroy_ws, lib, ws_ptr)

    def sample_topology(
        self,
        csr_buffers: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]
        ],
        store_buffers: list[tuple[np.ndarray, int]],
        seed_users_u32: np.ndarray,
        seed_hosts_u32: np.ndarray,
        fanout_arr: np.ndarray,
        eff_query_time: float,
        early_abort_edges: int = -1,
        mode: int = 0,
        fixed_seed: int = 0,
        seed_callback: Callable[[], int] | None = None,
        omp_min_frontier: int = 64,
    ) -> tuple[
        SampleTopologyStatsC,
        np.ndarray,
        np.ndarray,
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        """Validate buffer widths/contiguity and invoke native CSR sampler safely."""
        if len(csr_buffers) != 6 or len(store_buffers) != 3:
            raise ValueError("Expected 6 relation buffers and 3 forward stores.")

        keep_alive: list[np.ndarray] = []
        c_rels = (RelationCSRBuffersC * 6)()
        for idx, rel_tuple in enumerate(csr_buffers):
            (
                b_ind,
                b_nbr,
                b_slot,
                s_ind,
                s_nbr,
                s_slot,
                has_s,
                t_head,
                t_deg,
                t_nbr,
                t_slot,
                t_next,
                t_committed_len,
                has_t,
            ) = rel_tuple
            if (
                b_ind.dtype != np.int64
                or b_nbr.dtype != np.uint32
                or b_slot.dtype != np.int32
                or s_ind.dtype != np.int64
                or s_nbr.dtype != np.uint32
                or s_slot.dtype != np.int32
                or t_head.dtype != np.int32
                or t_deg.dtype != np.int32
                or t_nbr.dtype != np.uint32
                or t_slot.dtype != np.int32
                or t_next.dtype != np.int32
            ):
                raise TypeError(f"Unexpected CSR/tail buffer dtypes at relation {idx}.")
            if not (
                b_ind.flags["C_CONTIGUOUS"]
                and b_nbr.flags["C_CONTIGUOUS"]
                and b_slot.flags["C_CONTIGUOUS"]
                and s_ind.flags["C_CONTIGUOUS"]
                and s_nbr.flags["C_CONTIGUOUS"]
                and s_slot.flags["C_CONTIGUOUS"]
                and t_head.flags["C_CONTIGUOUS"]
                and t_deg.flags["C_CONTIGUOUS"]
                and t_nbr.flags["C_CONTIGUOUS"]
                and t_slot.flags["C_CONTIGUOUS"]
                and t_next.flags["C_CONTIGUOUS"]
            ):
                raise ValueError(f"CSR/tail buffers must be C-contiguous at relation {idx}.")
            if (
                t_head.size != t_deg.size
                or t_committed_len < 0
                or t_committed_len > t_nbr.size
                or t_slot.size != t_nbr.size
                or t_next.size != t_nbr.size
            ):
                raise ValueError(f"Invalid Tier 2B tail buffer sizes at relation {idx}.")
            keep_alive.extend(
                (b_ind, b_nbr, b_slot, s_ind, s_nbr, s_slot, t_head, t_deg, t_nbr, t_slot, t_next)
            )
            c_rels[idx] = RelationCSRBuffersC(
                base_indptr=_as_ptr(b_ind, ctypes.POINTER(ctypes.c_int64)),
                base_num_nodes=max(0, int(b_ind.size) - 1),
                base_nbr=_as_ptr(b_nbr, ctypes.POINTER(ctypes.c_uint32)),
                base_slot=_as_ptr(b_slot, ctypes.POINTER(ctypes.c_int32)),
                sealed_indptr=_as_ptr(s_ind, ctypes.POINTER(ctypes.c_int64)),
                sealed_num_nodes=max(0, int(s_ind.size) - 1),
                sealed_nbr=_as_ptr(s_nbr, ctypes.POINTER(ctypes.c_uint32)),
                sealed_slot=_as_ptr(s_slot, ctypes.POINTER(ctypes.c_int32)),
                has_sealed=int(has_s),
                tail_head=_as_ptr(t_head, ctypes.POINTER(ctypes.c_int32)),
                tail_deg=_as_ptr(t_deg, ctypes.POINTER(ctypes.c_int32)),
                tail_num_nodes=int(t_head.size),
                tail_nbr=_as_ptr(t_nbr, ctypes.POINTER(ctypes.c_uint32)),
                tail_slot=_as_ptr(t_slot, ctypes.POINTER(ctypes.c_int32)),
                tail_next=_as_ptr(t_next, ctypes.POINTER(ctypes.c_int32)),
                tail_committed_len=int(t_committed_len),
                has_tail=int(has_t),
            )

        c_stores = (StoreLastSeenBufferC * 3)()
        for idx, (ls_arr, sz) in enumerate(store_buffers):
            if ls_arr.dtype != np.float64 or not ls_arr.flags["C_CONTIGUOUS"]:
                raise TypeError(f"Expected contiguous float64 last_seen buffer at store {idx}.")
            if sz < 0 or sz > int(ls_arr.size):
                raise ValueError(f"Invalid store size {sz} > array len {ls_arr.size}.")
            keep_alive.append(ls_arr)
            c_stores[idx] = StoreLastSeenBufferC(
                last_seen=_as_ptr(ls_arr, ctypes.POINTER(ctypes.c_double)),
                size=int(sz),
            )

        su = np.ascontiguousarray(seed_users_u32, dtype=np.uint32)
        sh = np.ascontiguousarray(seed_hosts_u32, dtype=np.uint32)
        fa = np.ascontiguousarray(fanout_arr, dtype=np.int64)
        keep_alive.extend((su, sh, fa))

        if seed_callback is not None:
            def _cb(_unused: ctypes.c_void_p) -> int:
                return int(seed_callback())

            c_cb = _SEED_CALLBACK_TYPE(_cb)
        else:
            c_cb = _SEED_CALLBACK_TYPE(0)

        out_stats = SampleTopologyStatsC()
        rc = self._lib.gs_csr_sample_topology(
            self._ws_ptr,
            c_rels,
            c_stores,
            _as_ptr(su, ctypes.POINTER(ctypes.c_uint32)),
            int(su.size),
            _as_ptr(sh, ctypes.POINTER(ctypes.c_uint32)),
            int(sh.size),
            _as_ptr(fa, ctypes.POINTER(ctypes.c_int64)),
            int(fa.size),
            float(eff_query_time),
            int(early_abort_edges),
            int(mode),
            int(fixed_seed),
            c_cb,
            ctypes.c_void_p(0),
            int(omp_min_frontier),
            ctypes.byref(out_stats),
        )
        if rc != 0 or out_stats.error_code != 0:
            raise RuntimeError(
                f"Native CSR sampler failed: rc={rc}, error_code={out_stats.error_code}"
            )

        if out_stats.aborted_early:
            empty_i64 = np.empty(0, dtype=np.int64)
            return (
                out_stats,
                empty_i64,
                empty_i64,
                (empty_i64, empty_i64, empty_i64),
                (empty_i64, empty_i64, empty_i64),
                (empty_i64, empty_i64, empty_i64),
            )

        out_u = np.empty(int(out_stats.num_sampled_users), dtype=np.int64)
        out_h = np.empty(int(out_stats.num_sampled_hosts), dtype=np.int64)
        e0, e1, e2 = (int(out_stats.edge_counts[i]) for i in range(3))
        s0, d0, sl0 = (np.empty(e0, dtype=np.int64) for _ in range(3))
        s1, d1, sl1 = (np.empty(e1, dtype=np.int64) for _ in range(3))
        s2, d2, sl2 = (np.empty(e2, dtype=np.int64) for _ in range(3))

        rc_copy = self._lib.gs_csr_copy_results(
            self._ws_ptr,
            _as_ptr(out_u, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(out_h, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(s0, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(d0, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(sl0, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(s1, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(d1, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(sl1, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(s2, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(d2, ctypes.POINTER(ctypes.c_int64)),
            _as_ptr(sl2, ctypes.POINTER(ctypes.c_int64)),
        )
        if rc_copy != 0:
            raise RuntimeError(f"Native CSR result copy failed: rc={rc_copy}")

        return out_stats, out_u, out_h, (s0, s1, s2), (d0, d1, d2), (sl0, sl1, sl2)
