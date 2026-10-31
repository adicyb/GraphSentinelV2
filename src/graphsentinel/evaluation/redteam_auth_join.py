"""Join engine between Red Team compromise labels and LANL authentication telemetry.

CRITICAL ARCHITECTURAL CONSTRAINT:
This module belongs strictly on the EVALUATION side of GraphSentinel.
It must NEVER be imported by features, graph, detection, models, or fusion modules.
Red Team labels represent ground truth annotations for offline evaluation and auditing.
They must not enter the feature engineering, graph construction, or model inference
pipelines under any circumstances.
"""

from __future__ import annotations

import gzip
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphsentinel.evaluation.redteam_inspection import (
    RedTeamRow,
    dedupe_rows,
    read_redteam,
)
from graphsentinel.ingestion.base import ParseFailure
from graphsentinel.ingestion.lanl.auth import parse_line as parse_auth_line


@dataclass
class RedteamAuthJoinResult:
    """Factual results of matching Red Team keys to authentication events."""

    total_unique_red_keys: int
    rows_scanned: int
    last_time_scanned: int | None
    max_red_time: int
    max_tolerance: int
    early_stop_threshold: int
    variants: list[str]
    tolerances: list[int]
    match_matrix: dict[str, dict[int, dict[str, int]]]
    main_variant: str
    main_matches_per_key_distribution: dict[str, int]
    main_matched_orientations: dict[str, int]
    main_matched_logon_types: dict[str, int]
    main_matched_auth_types: dict[str, int]
    main_matched_results: dict[str, int]
    main_zero_match_keys: list[dict[str, Any]]
    ambiguity_count: int
    elapsed_seconds: float = 0.0
    throughput_lines_per_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert result to JSON-serializable dictionary."""
        return {
            "total_unique_red_keys": self.total_unique_red_keys,
            "rows_scanned": self.rows_scanned,
            "last_time_scanned": self.last_time_scanned,
            "max_red_time": self.max_red_time,
            "max_tolerance": self.max_tolerance,
            "early_stop_threshold": self.early_stop_threshold,
            "variants": self.variants,
            "tolerances": self.tolerances,
            "match_matrix": {
                v: {str(tol): data for tol, data in tol_dict.items()}
                for v, tol_dict in self.match_matrix.items()
            },
            "main_variant": self.main_variant,
            "main_matches_per_key_distribution": self.main_matches_per_key_distribution,
            "main_matched_orientations": self.main_matched_orientations,
            "main_matched_logon_types": self.main_matched_logon_types,
            "main_matched_auth_types": self.main_matched_auth_types,
            "main_matched_results": self.main_matched_results,
            "main_zero_match_keys": self.main_zero_match_keys,
            "ambiguity_count": self.ambiguity_count,
            "elapsed_seconds": self.elapsed_seconds,
            "throughput_lines_per_sec": self.throughput_lines_per_sec,
        }


def run_join(
    auth_path: str | Path,
    redteam_path: str | Path,
    tolerances: tuple[int, ...] | list[int] = (0, 1, 2, 5, 10, 60),
    max_lines: int | None = None,
) -> RedteamAuthJoinResult:
    """Stream auth telemetry and match against unique Red Team ground truth keys.

    Args:
        auth_path: Path to auth.txt.gz or plain text authentication file.
        redteam_path: Path to redteam.txt.gz or plain text ground truth file.
        tolerances: Tuple or list of allowed time deviations in seconds.
        max_lines: Optional bound on the number of auth lines scanned.

    Returns:
        RedteamAuthJoinResult containing comprehensive matching statistics.
    """
    start_time = time.perf_counter()

    # 1. Ingest and deduplicate Red Team keys
    raw_red_rows, _ = read_redteam(redteam_path)
    unique_red_rows, _ = dedupe_rows(raw_red_rows)
    num_red = len(unique_red_rows)

    variants = ["U_SRC", "U_DST", "U_NONE"]
    tolerances_list = sorted(tolerances)

    if num_red == 0:
        elapsed = time.perf_counter() - start_time
        return RedteamAuthJoinResult(
            total_unique_red_keys=0,
            rows_scanned=0,
            last_time_scanned=None,
            max_red_time=0,
            max_tolerance=max(tolerances_list) if tolerances_list else 0,
            early_stop_threshold=0,
            variants=variants,
            match_matrix={
                v: {t: {"matched_keys": 0, "matched_auth_rows": 0} for t in tolerances_list}
                for v in variants
            },
            main_matches_per_key_distribution={"0": 0, "1": 0, "2-5": 0, "6-20": 0, "21+": 0},
            main_matched_orientations={},
            main_matched_logon_types={},
            main_matched_auth_types={},
            main_matched_results={},
            main_zero_match_keys=[],
            ambiguity_count=0,
            elapsed_seconds=elapsed,
            throughput_lines_per_sec=0.0,
        )

    eval_tolerances = sorted(set(tolerances_list) | {0})

    max_t = max(r.time for r in unique_red_rows)
    max_tol = max(tolerances_list) if tolerances_list else 0
    early_stop_threshold = max_t + max_tol

    # 2. Build index of Red Team rows by (src_computer, dst_computer)
    red_by_pair: dict[tuple[str, str], list[tuple[int, RedTeamRow]]] = {}
    for idx, r in enumerate(unique_red_rows):
        pair = (r.src, r.dst)
        if pair not in red_by_pair:
            red_by_pair[pair] = []
        red_by_pair[pair].append((idx, r))

    # Match state
    matched_keys: dict[tuple[str, int], set[int]] = {
        (v, tol): set() for v in variants for tol in eval_tolerances
    }
    matched_auth_counts: dict[tuple[str, int], int] = {
        (v, tol): 0 for v in variants for tol in eval_tolerances
    }

    # Tracking for tolerance 0 across all variants
    matches_per_key: dict[str, list[int]] = {v: [0] * num_red for v in variants}
    matched_categoricals: dict[str, dict[str, Counter[str]]] = {
        v: {
            "orientation": Counter(),
            "logon_type": Counter(),
            "auth_type": Counter(),
            "result": Counter(),
        }
        for v in variants
    }

    auth_path_obj = Path(auth_path)
    opener = gzip.open if str(auth_path_obj).endswith(".gz") else open

    rows_scanned = 0
    last_time_scanned: int | None = None
    prev_auth_time: int | None = None

    with opener(auth_path_obj, "rb") as f:
        for line_no, raw_bytes in enumerate(f, start=1):
            if max_lines is not None and rows_scanned >= max_lines:
                break

            try:
                raw_str = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue

            line = raw_str.rstrip("\r\n")
            if not line:
                continue

            res = parse_auth_line(line)
            if isinstance(res, ParseFailure):
                continue

            auth = res

            # Sort guard: verify monotonic non-decreasing timestamp ordering
            if prev_auth_time is not None and auth.time < prev_auth_time:
                raise ValueError(
                    f"Out-of-order auth record encountered: {auth.time} < {prev_auth_time} "
                    f"at line {line_no}"
                )
            prev_auth_time = auth.time

            # Early stop check: first row exceeding max_t + max_tol is not scanned
            if auth.time > early_stop_threshold:
                break

            rows_scanned += 1
            last_time_scanned = auth.time

            # Rapid spatial filter
            candidates = red_by_pair.get((auth.src_computer, auth.dst_computer))
            if candidates is None:
                continue

            auth_row_matched: set[tuple[str, int]] = set()
            auth_row_matched_tol0_variants: set[str] = set()

            for red_idx, red_row in candidates:
                dt = abs(auth.time - red_row.time)

                for v in variants:
                    if v == "U_SRC":
                        user_ok = red_row.user == auth.src_user
                    elif v == "U_DST":
                        user_ok = red_row.user == auth.dst_user
                    else:  # U_NONE
                        user_ok = True

                    if not user_ok:
                        continue

                    for tol in eval_tolerances:
                        if dt <= tol:
                            matched_keys[(v, tol)].add(red_idx)
                            auth_row_matched.add((v, tol))
                            if tol == 0:
                                matches_per_key[v][red_idx] += 1
                                auth_row_matched_tol0_variants.add(v)

            for v_tol in auth_row_matched:
                matched_auth_counts[v_tol] += 1

            for v in auth_row_matched_tol0_variants:
                cats = matched_categoricals[v]
                cats["orientation"][auth.orientation] += 1
                cats["logon_type"][auth.logon_type] += 1
                cats["auth_type"][auth.auth_type] += 1
                cats["result"][auth.result] += 1

    elapsed = time.perf_counter() - start_time
    throughput = (rows_scanned / elapsed) if elapsed > 0 else 0.0

    # Build match matrix: variant -> tol -> {matched_keys, matched_auth_rows}
    match_matrix: dict[str, dict[int, dict[str, int]]] = {v: {} for v in variants}
    for v in variants:
        for tol in tolerances_list:
            match_matrix[v][tol] = {
                "matched_keys": len(matched_keys[(v, tol)]),
                "matched_auth_rows": matched_auth_counts[(v, tol)],
            }

    # Select main variant: highest matched-key count at tol 0, tie-break alphabetical
    # Main variant evaluates user identity mapping (U_SRC vs U_DST);
    # U_NONE is the unconstrained baseline.
    user_variants = [v for v in variants if v != "U_NONE"]
    candidates = user_variants if user_variants else variants
    sorted_candidates = sorted(candidates)
    best_v = sorted_candidates[0]
    best_count = len(matched_keys[(best_v, 0)])
    for v in sorted_candidates[1:]:
        cnt = len(matched_keys[(v, 0)])
        if cnt > best_count:
            best_v = v
            best_count = cnt
    main_variant = best_v

    # Matches-per-key distribution for main variant at tol 0
    b_0 = 0
    b_1 = 0
    b_2_5 = 0
    b_6_20 = 0
    b_21_plus = 0
    zero_match_keys: list[dict[str, Any]] = []

    for idx, red in enumerate(unique_red_rows):
        cnt = matches_per_key[main_variant][idx]
        if cnt == 0:
            b_0 += 1
            if len(zero_match_keys) < 30:
                zero_match_keys.append({
                    "time": red.time,
                    "user": red.user,
                    "src": red.src,
                    "dst": red.dst,
                    "line_no": red.line_no,
                })
        elif cnt == 1:
            b_1 += 1
        elif 2 <= cnt <= 5:
            b_2_5 += 1
        elif 6 <= cnt <= 20:
            b_6_20 += 1
        else:
            b_21_plus += 1

    distribution = {
        "0": b_0,
        "1": b_1,
        "2-5": b_2_5,
        "6-20": b_6_20,
        "21+": b_21_plus,
    }

    # Label ambiguity count: ignore-user auth rows minus main_variant auth rows at tol 0
    ambiguity_count = (
        matched_auth_counts[("U_NONE", 0)] - matched_auth_counts[(main_variant, 0)]
    )

    main_cats = matched_categoricals[main_variant]

    return RedteamAuthJoinResult(
        total_unique_red_keys=num_red,
        rows_scanned=rows_scanned,
        last_time_scanned=last_time_scanned,
        max_red_time=max_t,
        max_tolerance=max_tol,
        early_stop_threshold=early_stop_threshold,
        variants=variants,
        tolerances=tolerances_list,
        match_matrix=match_matrix,
        main_variant=main_variant,
        main_matches_per_key_distribution=distribution,
        main_matched_orientations=dict(main_cats["orientation"]),
        main_matched_logon_types=dict(main_cats["logon_type"]),
        main_matched_auth_types=dict(main_cats["auth_type"]),
        main_matched_results=dict(main_cats["result"]),
        main_zero_match_keys=zero_match_keys,
        ambiguity_count=ambiguity_count,
        elapsed_seconds=elapsed,
        throughput_lines_per_sec=throughput,
    )
