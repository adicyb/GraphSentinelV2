"""Read-only artifact loading, validation, and pagination for the GraphSentinel dashboard.

Consumes Phase 7.1/7.2 alert JSONL (``alerts_top<K>.jsonl``), Phase 7.2
operational metrics (``inference_metrics.json``), and Phase 7.3 explanation
outputs (``explanations.json``, ``explanations.jsonl``) without modifying source
artifacts, invoking model inference, or exposing Test-partition records
``[1036800, 1296000)``.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from graphsentinel.detection.inference import DEFAULT_ALERT_BUDGETS_PER_DAY
from graphsentinel.explainability.explainer import EXPLANATION_SCHEMA_VERSION
from graphsentinel.explainability.mitre_mapping import UNSUPPORTED_TECHNIQUES
from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME, time_to_day
from graphsentinel.utils.provenance import compute_file_sha256

ALLOWED_BUDGETS: Final[tuple[int, ...]] = tuple(int(k) for k in DEFAULT_ALERT_BUDGETS_PER_DAY)
DEFAULT_PAGE_SIZE: Final[int] = 25
MAX_PAGE_SIZE: Final[int] = 200
ALLOWED_CHAIN_SORTS: Final[tuple[str, ...]] = (
    "length_desc",
    "length_asc",
    "time_asc",
    "time_desc",
    "span_desc",
    "chain_id_asc",
)
_ALERTS_TOP_K_RE = re.compile(r"^alerts_top(\d+)\.jsonl$")
COVERAGE_STATES: Final[tuple[str, ...]] = (
    "coverage_verified",
    "coverage_assumed",
    "coverage_incomplete",
)


class DashboardError(Exception):
    """Base error raised by read-only dashboard loading and configuration."""


class DashboardUsageError(DashboardError):
    """Invalid user configuration or unsafe host binding request."""


class DashboardMissingError(DashboardError):
    """Requested input file or run directory does not exist."""


class DashboardIntegrityError(DashboardError):
    """Malformed, schema-invalid, or invariant-violating dashboard artifact."""


class DashboardTestBoundaryError(DashboardError):
    """Artifact contains data overlapping the protected D4 Test interval."""


@dataclass(frozen=True)
class ArtifactProvenance:
    """Checksum and read-only file metadata for one loaded dashboard artifact."""

    artifact_type: str
    path: str
    sha256: str
    size_bytes: int
    record_count: int


@dataclass(frozen=True)
class SyntheticDemoNotice:
    """Validated metadata identifying synthetic pre-Test demonstration run directories."""

    is_synthetic_demo: bool = True
    manifest_path: str = ""
    sha256: str = ""
    notice: str = "SYNTHETIC DEMONSTRATION"
    disclaimer: str = ""
    generated_at_utc: str | None = None


@dataclass(frozen=True)
class DashboardAlert:
    """Immutable normalized alert record displayed in Overview and Alert Explorer."""

    event_id: str
    time: int
    day_index: int
    split: str
    src_user: str
    dst_user: str
    src_computer: str
    dst_computer: str
    auth_type: str
    logon_type: str
    orientation: str
    result: str
    compatibility_score: float
    anomaly_score: float
    score_direction: str
    rank: int
    in_budgets: tuple[int, ...]
    stream_seq: int
    line_no: int | None
    model_architecture: str
    model_name: str
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    checkpoint_schema_version: str | None
    checkpoint_epoch: int | None
    is_cold_start_user: bool
    is_cold_start_src_host: bool
    is_cold_start_dst_host: bool
    has_explanation: bool
    coverage_verification_state: str | None
    history_completeness_status: str | None
    attack_chain_id: str | None

    @property
    def any_cold_start(self) -> bool:
        """Return True if any tripartite entity was unseen prior to scoring."""
        return self.is_cold_start_user or self.is_cold_start_src_host or self.is_cold_start_dst_host


@dataclass(frozen=True)
class DayAlertSummary:
    """Daily alert aggregation for Overview chart and daily distribution table."""

    day_index: int
    count: int
    top50_count: int
    top100_count: int
    top500_count: int
    top1000_count: int
    max_anomaly_score: float


@dataclass(frozen=True)
class ModelBreakdownItem:
    """Alert count grouped by checkpoint identity and model architecture."""

    model_architecture: str
    model_name: str
    checkpoint_epoch: int | None
    checkpoint_sha256: str | None
    count: int


@dataclass(frozen=True)
class CrossArtifactWarning:
    """Non-blocking cross-artifact consistency finding across loaded JSON/JSONL inputs."""

    code: str
    severity: str
    title: str
    message: str


@dataclass(frozen=True)
class CoverageProvenanceSummary:
    """Provenance, coverage verification state, and non-label safeguards summary."""

    mode: str
    is_empty: bool
    coverage_badge: str
    coverage_states_present: tuple[str, ...]
    history_completeness_statuses: tuple[str, ...]
    replay_modes: tuple[str, ...]
    checkpoint_sha256s: tuple[str, ...]
    recomputed_score_parity_statuses: tuple[str, ...]
    recomputed_score_parity_note: str
    labels_used: bool
    test_partition_protected: bool
    run_metrics_summary: dict[str, Any] | None
    artifacts: tuple[ArtifactProvenance, ...]
    notices: tuple[str, ...]
    consistency_status: str = "single_or_empty"
    consistency_warnings: tuple[CrossArtifactWarning, ...] = ()
    synthetic_demo: SyntheticDemoNotice | None = None


@dataclass(frozen=True)
class AlertFilterQuery:
    """Validated query parameters for server-side Alert Explorer filtering & pagination."""

    search: str = ""
    day: int | None = None
    k: int | None = None
    min_score: float | None = None
    cold_start: str = "any"
    sort: str = "rank"
    page: int = 1
    page_size: int = DEFAULT_PAGE_SIZE


@dataclass(frozen=True)
class PaginatedAlertsResult:
    """Bounded server-side page slice plus pagination metadata."""

    query: AlertFilterQuery
    total_matching: int
    page: int
    page_size: int
    total_pages: int
    start_item: int
    end_item: int
    has_prev: bool
    has_next: bool
    alerts: tuple[DashboardAlert, ...]


@dataclass(frozen=True)
class DashboardOverview:
    """Top-level view model for Security Overview (`GET /`)."""

    is_empty: bool
    mode: str
    total_alerts: int
    day_count: int
    min_time: int | None
    max_time: int | None
    max_anomaly_score: float | None
    cold_start_alert_count: int
    unique_users: int
    unique_src_hosts: int
    unique_dst_hosts: int
    daily_summaries: tuple[DayAlertSummary, ...]
    model_breakdown: tuple[ModelBreakdownItem, ...]
    top_alerts_preview: tuple[DashboardAlert, ...]
    provenance: CoverageProvenanceSummary


@dataclass(frozen=True)
class BundleProvenance:
    """Top-level provenance retained from a Phase 7.3 explanations bundle."""

    has_bundle: bool
    generated_at: str | None = None
    alerts_jsonl: str | None = None
    checkpoint_provenance: dict[str, Any] | None = None
    initial_state_provenance: dict[str, Any] | None = None
    replay_provenance: dict[str, Any] | None = None
    bundle_explanation_count: int = 0
    bundle_chain_count: int = 0


@dataclass(frozen=True)
class ChainEventRef:
    """Chronological event member inside an ``AttackChain`` with safe link resolution."""

    event_id: str
    time: int
    day_index: int
    src_user: str
    src_computer: str
    dst_computer: str
    anomaly_score: float
    rank: int
    r1_relationship_status: str
    resolved_stream_seq: int | None
    is_ambiguous_id: bool


@dataclass(frozen=True)
class ChainDetailView:
    """Immutable detail view model for one correlative candidate attack chain."""

    chain_id: str
    confirmation_status: str
    is_confirmed_lateral_movement: bool
    start_time: int
    end_time: int
    duration_seconds: int
    event_count: int
    events: tuple[ChainEventRef, ...]
    links: tuple[dict[str, Any], ...]
    unique_users: tuple[str, ...]
    unique_hosts: tuple[str, ...]
    min_anomaly_score: float
    max_anomaly_score: float
    relationship_novelty_summary: dict[str, int]

    @property
    def link_types(self) -> tuple[str, ...]:
        """Return sorted unique correlation link types present in this chain."""
        types: set[str] = set()
        for lnk in self.links:
            for lt in lnk.get("link_types") or ():
                if lt:
                    types.add(str(lt))
        return tuple(sorted(types))


@dataclass(frozen=True)
class ChainListView:
    """Attack-chain list view distinguishing unavailable states from zero findings."""

    availability_status: str
    reason: str
    chains: tuple[ChainDetailView, ...]


@dataclass(frozen=True)
class ChainFilterQuery:
    """Validated query parameters for server-side Attack Chain Explorer filtering & pagination."""

    search: str = ""
    link_type: str = "any"
    min_events: int | None = None
    sort: str = "length_desc"
    page: int = 1
    page_size: int = DEFAULT_PAGE_SIZE


@dataclass(frozen=True)
class PaginatedChainsResult:
    """Bounded server-side Attack Chain Explorer page slice with availability state."""

    availability_status: str
    reason: str
    query: ChainFilterQuery
    total_loaded: int
    total_matching: int
    page: int
    page_size: int
    total_pages: int
    start_item: int
    end_item: int
    has_prev: bool
    has_next: bool
    available_link_types: tuple[str, ...]
    chains: tuple[ChainDetailView, ...]


@dataclass(frozen=True)
class AlertDetailView:
    """Full investigation view model for one resolved alert."""

    alert: DashboardAlert
    explanation: dict[str, Any] | None
    causal_status: str
    causal_reason: str | None
    attention_status: str
    attention_reason: str | None
    mitre_status: str
    mitre_reason: str | None
    chain_summary: ChainDetailView | None


@dataclass(frozen=True)
class AlertLookupResult:
    """Result of resolving ``(event_id, stream_seq)`` without arbitrary tie guesses."""

    found: bool
    ambiguous: bool
    matching_alerts: tuple[DashboardAlert, ...]
    detail: AlertDetailView | None


@dataclass(frozen=True)
class MitreAlertOccurrence:
    """Single alert citation supporting a candidate MITRE technique hypothesis."""

    event_id: str
    stream_seq: int | None
    is_ambiguous_id: bool
    time: int
    day_index: int
    src_user: str
    src_computer: str
    dst_computer: str
    rank: int
    anomaly_score: float
    observed_evidence: tuple[str, ...]
    rationale: str
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class MitreTechniqueGroup:
    """Aggregated conservative candidate technique across explained alerts."""

    technique_id: str
    name: str
    tactic: str
    status: str
    confidence: str
    limitations: tuple[str, ...]
    occurrences: tuple[MitreAlertOccurrence, ...]


@dataclass(frozen=True)
class MitreAggregateView:
    """Module 5 view model distinguishing unavailable telemetry from no findings."""

    availability_status: str
    reason: str
    explained_alert_count: int
    candidate_groups: tuple[MitreTechniqueGroup, ...]
    insufficient_entries: tuple[dict[str, Any], ...]
    unsupported_techniques: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class ProvenanceOverview:
    """Module 6 grounded provenance summary separating invariance vs original parity."""

    provenance: CoverageProvenanceSummary
    bundle_provenance: BundleProvenance
    model_breakdown: tuple[ModelBreakdownItem, ...]
    explained_alert_count: int
    invariance_verified_count: int
    invariance_not_applicable_count: int
    recomputed_score_parity_status: str
    recomputed_score_parity_reason: str
    hash_trust_disclaimer: str


def _check_not_in_test(timestamp: Any, context: str) -> None:
    """Reject any timestamp falling inside the protected D4 Test interval [1036800, 1296000)."""
    if timestamp is None:
        return
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise DashboardIntegrityError(f"Malformed numeric timestamp in {context}: {timestamp!r}")
    val = float(timestamp)
    if not math.isfinite(val):
        raise DashboardIntegrityError(f"Non-finite timestamp in {context}: {timestamp!r}")
    if TEST_START_TIME <= val < TEST_END_TIME:
        raise DashboardTestBoundaryError(
            f"Test partition protection triggered in {context}: timestamp {timestamp} falls "
            f"inside protected D4 Test interval [{TEST_START_TIME}, {TEST_END_TIME})."
        )


def _require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise DashboardMissingError(f"{label} not found: '{path}'.")
    if path.is_dir():
        raise DashboardUsageError(f"{label} must be a file, got directory: '{path}'.")
    return path


def _require_dir(path: Path, label: str) -> Path:
    if not path.exists():
        raise DashboardMissingError(f"{label} not found: '{path}'.")
    if not path.is_dir():
        raise DashboardUsageError(f"{label} must be a directory, got file: '{path}'.")
    return path


def _parse_int_field(rec: Mapping[str, Any], key: str, context: str) -> int:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise DashboardIntegrityError(f"Malformed {context}: '{key}' must be an integer.")
    return int(val)


def _parse_optional_nonneg_int(raw: Any, field_name: str, context: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise DashboardIntegrityError(
            f"Malformed {context}: '{field_name}' must be a non-negative integer, got {raw!r}."
        )
    if raw < 0:
        raise DashboardIntegrityError(
            f"Malformed {context}: '{field_name}' must be non-negative, got {raw}."
        )
    return int(raw)


def _parse_float_field(rec: Mapping[str, Any], key: str, context: str) -> float:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DashboardIntegrityError(f"Malformed {context}: '{key}' must be numeric.")
    fval = float(val)
    if not math.isfinite(fval):
        raise DashboardIntegrityError(f"Malformed {context}: '{key}' must be finite.")
    return fval


def _parse_str_field(
    rec: Mapping[str, Any],
    key: str,
    context: str,
    *,
    default: str | None = None,
) -> str:
    if key not in rec or rec[key] is None:
        if default is not None:
            return default
        raise DashboardIntegrityError(f"Malformed {context}: missing required '{key}'.")
    val = rec[key]
    if not isinstance(val, str) or (default is None and not val):
        raise DashboardIntegrityError(f"Malformed {context}: '{key}' must be a non-empty string.")
    return val


def _validate_budgets_field(raw: Any, rank: int) -> tuple[int, ...]:
    if raw is None:
        return tuple(k for k in ALLOWED_BUDGETS if rank <= k)
    if not isinstance(raw, list):
        raise DashboardIntegrityError("'in_budgets' must be a JSON array.")
    parsed: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise DashboardIntegrityError(f"Invalid budget entry in 'in_budgets': {item!r}.")
        parsed.append(int(item))
    return tuple(sorted(set(parsed)))


def _read_alerts_via_cli_validator(path: Path) -> list[dict[str, Any]]:
    """Reuse Phase 7.2 strict alert JSONL validator without duplicating ordering/ranking checks."""
    from graphsentinel.cli import (
        _CLIIntegrityError,
        _CLITestBoundaryError,
        _read_and_validate_alert_jsonl,
    )

    try:
        return _read_and_validate_alert_jsonl(path)
    except _CLITestBoundaryError as exc:
        raise DashboardTestBoundaryError(str(exc)) from exc
    except _CLIIntegrityError as exc:
        raise DashboardIntegrityError(str(exc)) from exc
    except ValueError as exc:
        raise DashboardIntegrityError(str(exc)) from exc


def _normalize_alert_from_jsonl_record(
    rec: Mapping[str, Any],
    *,
    explanation: Mapping[str, Any] | None = None,
) -> DashboardAlert:
    t_val = int(rec["time"])
    _check_not_in_test(t_val, "alert record")
    rank = int(rec["rank"])
    budgets = _validate_budgets_field(rec.get("in_budgets"), rank)

    replay_prov = (
        explanation.get("replay_provenance", {}) if isinstance(explanation, Mapping) else {}
    )
    cov_state = (
        replay_prov.get("coverage_verification_state") if isinstance(replay_prov, Mapping) else None
    )
    hist_status = (
        replay_prov.get("history_completeness_status") if isinstance(replay_prov, Mapping) else None
    )
    chain_id = explanation.get("attack_chain_id") if isinstance(explanation, Mapping) else None

    ckpt_epoch = _parse_optional_nonneg_int(
        rec.get("checkpoint_epoch"),
        "checkpoint_epoch",
        f"alert {rec.get('event_id', '<unknown>')!r}",
    )

    return DashboardAlert(
        event_id=str(rec["event_id"]),
        time=t_val,
        day_index=int(rec["day_index"]),
        split=str(rec.get("split", "unknown")),
        src_user=str(rec["src_user"]),
        dst_user=str(rec.get("dst_user", rec["src_user"])),
        src_computer=str(rec["src_computer"]),
        dst_computer=str(rec["dst_computer"]),
        auth_type=str(rec.get("auth_type", "?")),
        logon_type=str(rec.get("logon_type", "?")),
        orientation=str(rec.get("orientation", "LogOn")),
        result=str(rec.get("result", "Success")),
        compatibility_score=float(rec["compatibility_score"]),
        anomaly_score=float(rec["anomaly_score"]),
        score_direction=str(rec.get("score_direction", "higher_is_more_anomalous")),
        rank=rank,
        in_budgets=budgets,
        stream_seq=int(rec.get("stream_seq", 0)),
        line_no=rec.get("line_no") if isinstance(rec.get("line_no"), int) else None,
        model_architecture=str(rec.get("model_architecture", "unknown")),
        model_name=str(rec.get("model_name", "unknown")),
        checkpoint_path=(
            str(rec["checkpoint_path"]) if rec.get("checkpoint_path") is not None else None
        ),
        checkpoint_sha256=(
            str(rec["checkpoint_sha256"]) if rec.get("checkpoint_sha256") is not None else None
        ),
        checkpoint_schema_version=(
            str(rec["checkpoint_schema_version"])
            if rec.get("checkpoint_schema_version") is not None
            else None
        ),
        checkpoint_epoch=ckpt_epoch,
        is_cold_start_user=bool(rec.get("is_cold_start_user", False)),
        is_cold_start_src_host=bool(rec.get("is_cold_start_src_host", False)),
        is_cold_start_dst_host=bool(rec.get("is_cold_start_dst_host", False)),
        has_explanation=explanation is not None,
        coverage_verification_state=str(cov_state) if cov_state is not None else None,
        history_completeness_status=str(hist_status) if hist_status is not None else None,
        attack_chain_id=str(chain_id) if chain_id is not None else None,
    )


def _validate_finite_nonneg(value: Any, context: str, *, allow_minus_one: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DashboardIntegrityError(f"Malformed numeric timestamp in {context}: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise DashboardIntegrityError(f"Non-finite timestamp in {context}: {value!r}")
    if allow_minus_one and fval == -1.0:
        return fval
    if fval < 0.0:
        raise DashboardIntegrityError(f"Negative timestamp in {context}: {value!r}")
    _check_not_in_test(fval, context)
    return fval


def _validate_historical_interval(
    first_seen: Any,
    last_seen: Any,
    *,
    upper_bound: float,
    context: str,
) -> None:
    """Enforce causal history invariants: finite >= 0, non-Test, first <= last < upper_bound."""
    fs = _validate_finite_nonneg(first_seen, f"{context}.first_seen")
    ls = _validate_finite_nonneg(last_seen, f"{context}.last_seen")
    if fs > ls:
        raise DashboardIntegrityError(
            f"Malformed historical interval in {context}: first_seen={fs} > last_seen={ls}."
        )
    if ls >= upper_bound:
        raise DashboardIntegrityError(
            f"Causal violation in {context}: historical last_seen={ls} >= "
            f"as_of_strict_upper_bound={upper_bound}."
        )


def _validate_tripartite_history(
    tri_hist: Any,
    *,
    upper_bound: float,
    context: str,
) -> None:
    if not isinstance(tri_hist, dict):
        raise DashboardIntegrityError(f"Malformed {context}.tripartite_edge_history.")
    for rel_key in ("R1_user_to_dst", "R2_user_to_src", "R3_src_to_dst"):
        entry = tri_hist.get(rel_key)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise DashboardIntegrityError(
                f"Malformed {context}.tripartite_edge_history.{rel_key}."
            )
        rel_ctx = f"{context}.tripartite_edge_history.{rel_key}"
        hist_flag = bool(entry.get("historical", False))
        cnt_raw = entry.get("count", 0)
        if isinstance(cnt_raw, bool) or not isinstance(cnt_raw, (int, float)):
            raise DashboardIntegrityError(f"Malformed {rel_ctx}.count: {cnt_raw!r}.")
        cnt = int(cnt_raw)
        if cnt < 0:
            raise DashboardIntegrityError(f"Negative count in {rel_ctx}: {cnt}.")

        fs_raw = entry.get("first_seen")
        ls_raw = entry.get("last_seen")
        if hist_flag or cnt > 0:
            _validate_historical_interval(
                fs_raw,
                ls_raw,
                upper_bound=upper_bound,
                context=rel_ctx,
            )
        else:
            for ts_name, ts_val in (("first_seen", fs_raw), ("last_seen", ls_raw)):
                if ts_val is not None:
                    fval = _validate_finite_nonneg(
                        ts_val, f"{rel_ctx}.{ts_name}", allow_minus_one=True
                    )
                    if fval >= 0.0:
                        raise DashboardIntegrityError(
                            f"Non-historical {rel_ctx} has non-negative {ts_name}={fval}."
                        )


def _validate_attention_evidence(
    att: Mapping[str, Any],
    *,
    upper_bound: float,
    context: str,
) -> None:
    if "is_causal_proof" in att and att.get("is_causal_proof") is not False:
        raise DashboardIntegrityError(
            f"Attention integrity violation in {context}: is_causal_proof must be false."
        )
    grouped = att.get("per_target_relation_edges")
    if grouped is None:
        return
    if not isinstance(grouped, dict):
        raise DashboardIntegrityError(f"Malformed {context}.per_target_relation_edges.")
    for role, rel_map in grouped.items():
        if not isinstance(rel_map, dict):
            raise DashboardIntegrityError(
                f"Malformed {context}.per_target_relation_edges[{role!r}]."
            )
        for rel_name, items in rel_map.items():
            if not isinstance(items, list):
                raise DashboardIntegrityError(
                    f"Malformed {context}.per_target_relation_edges[{role!r}][{rel_name!r}]."
                )
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    raise DashboardIntegrityError(
                        f"Malformed attention edge in {context}[{role!r}][{rel_name!r}][{idx}]."
                    )
                edge_ctx = f"{context}.{role}.{rel_name}[{idx}]"
                _parse_float_field(item, "mean_alpha", edge_ctx)
                heads = item.get("head_alphas", [])
                if not isinstance(heads, list):
                    raise DashboardIntegrityError(f"Malformed {edge_ctx}.head_alphas.")
                for h_idx, h_val in enumerate(heads):
                    if (
                        isinstance(h_val, bool)
                        or not isinstance(h_val, (int, float))
                        or not math.isfinite(float(h_val))
                    ):
                        raise DashboardIntegrityError(
                            f"Non-finite attention weight in {edge_ctx}.head_alphas[{h_idx}]."
                        )
                if "edge_last_seen" in item and item["edge_last_seen"] is not None:
                    ls = _validate_finite_nonneg(
                        item["edge_last_seen"], f"{edge_ctx}.edge_last_seen"
                    )
                    if ls >= upper_bound:
                        raise DashboardIntegrityError(
                            f"Causal violation in {edge_ctx}: edge_last_seen={ls} >= "
                            f"as_of_strict_upper_bound={upper_bound}."
                        )


def _validate_and_normalize_explanation(raw: Any, context: str) -> dict[str, Any]:
    """Validate one Phase 7.3 EventExplanation JSON dict including full causal bounds."""
    if not isinstance(raw, dict):
        raise DashboardIntegrityError(f"Malformed {context}: expected JSON object.")

    schema_ver = raw.get("schema_version")
    if schema_ver != EXPLANATION_SCHEMA_VERSION:
        raise DashboardIntegrityError(
            f"Unsupported explanation schema_version in {context}: {schema_ver!r} "
            f"(expected {EXPLANATION_SCHEMA_VERSION!r})."
        )

    for required_key in (
        "event",
        "model_prediction",
        "causal_graph_context",
        "attention_evidence",
        "mitre_attack_candidates",
        "replay_provenance",
    ):
        if not isinstance(raw.get(required_key), dict):
            raise DashboardIntegrityError(
                f"Malformed {context}: missing or invalid '{required_key}' object."
            )

    ev = raw["event"]
    t_val = _parse_int_field(ev, "time", f"{context}.event")
    if t_val < 0:
        raise DashboardIntegrityError(f"Malformed {context}.event: negative time={t_val}.")
    day_idx = _parse_int_field(ev, "day_index", f"{context}.event")
    if day_idx != time_to_day(t_val):
        raise DashboardIntegrityError(
            f"Malformed {context}.event: day_index={day_idx} inconsistent with time={t_val}."
        )
    _check_not_in_test(t_val, f"{context}.event")
    _parse_str_field(ev, "event_id", f"{context}.event")
    _parse_str_field(ev, "src_user", f"{context}.event")
    _parse_str_field(ev, "src_computer", f"{context}.event")
    _parse_str_field(ev, "dst_computer", f"{context}.event")

    mp = raw["model_prediction"]
    compat = _parse_float_field(mp, "compatibility_score", f"{context}.model_prediction")
    anom = _parse_float_field(mp, "anomaly_score", f"{context}.model_prediction")
    if abs(anom + compat) > 1e-4:
        raise DashboardIntegrityError(
            f"Malformed {context}.model_prediction: anomaly_score != -compatibility_score."
        )

    cg = raw["causal_graph_context"]
    cg_avail = bool(cg.get("available", False))
    as_of_raw = cg.get("as_of_strict_upper_bound")
    if cg_avail and as_of_raw is None:
        raise DashboardIntegrityError(
            f"Missing required causal_graph_context.as_of_strict_upper_bound in {context} "
            "when causal_graph_context.available=true."
        )
    if as_of_raw is not None:
        as_of_val = _validate_finite_nonneg(
            as_of_raw, f"{context}.causal_graph_context.as_of_strict_upper_bound"
        )
        if int(as_of_val) != t_val or as_of_val != float(t_val):
            raise DashboardIntegrityError(
                f"Causal boundary mismatch in {context}: "
                f"as_of_strict_upper_bound={as_of_raw} != event.time={t_val}."
            )
    upper_bound = float(t_val)

    tracker_lct = cg.get("tracker_last_committed_time")
    if tracker_lct is not None:
        _validate_finite_nonneg(
            tracker_lct,
            f"{context}.causal_graph_context.tracker_last_committed_time",
            allow_minus_one=True,
        )

    if "tripartite_edge_history" in cg and cg["tripartite_edge_history"] is not None:
        _validate_tripartite_history(
            cg["tripartite_edge_history"],
            upper_bound=upper_bound,
            context=f"{context}.causal_graph_context",
        )

    subgraph = cg.get("subgraph")
    if subgraph is not None:
        if not isinstance(subgraph, dict):
            raise DashboardIntegrityError(f"Malformed {context}.causal_graph_context.subgraph.")
        edges = subgraph.get("edges", [])
        if not isinstance(edges, list):
            raise DashboardIntegrityError(
                f"Malformed {context}.causal_graph_context.subgraph.edges."
            )
        for idx, edge in enumerate(edges):
            if not isinstance(edge, dict):
                raise DashboardIntegrityError(
                    f"Malformed {context}.causal_graph_context.subgraph.edges[{idx}]."
                )
            _validate_historical_interval(
                edge.get("first_seen"),
                edge.get("last_seen"),
                upper_bound=upper_bound,
                context=f"{context}.subgraph.edges[{idx}]",
            )

    _validate_attention_evidence(
        raw["attention_evidence"],
        upper_bound=upper_bound,
        context=f"{context}.attention_evidence",
    )

    rp = raw["replay_provenance"]
    for rp_field in (
        "replay_start_time",
        "replay_end_time",
        "last_committed_timestamp",
        "initial_state_last_committed_time",
        "required_coverage_start",
        "effective_replay_coverage_start",
    ):
        val = rp.get(rp_field)
        if val is not None:
            _validate_finite_nonneg(
                val,
                f"{context}.replay_provenance.{rp_field}",
                allow_minus_one=(
                    rp_field in ("last_committed_timestamp", "initial_state_last_committed_time")
                ),
            )

    cov_state = rp.get("coverage_verification_state")
    if cov_state is not None and cov_state not in COVERAGE_STATES:
        raise DashboardIntegrityError(
            f"Invalid coverage_verification_state in {context}: {cov_state!r}."
        )

    mitre = raw["mitre_attack_candidates"]
    if mitre.get("is_confirmed_attack_technique") is not False:
        raise DashboardIntegrityError(
            f"Explanation integrity violation in {context}: "
            "mitre_attack_candidates.is_confirmed_attack_technique must be false."
        )
    cands = mitre.get("candidate_techniques", [])
    if not isinstance(cands, list):
        raise DashboardIntegrityError(
            f"Malformed {context}.mitre_attack_candidates.candidate_techniques."
        )
    for idx, cand in enumerate(cands):
        if not isinstance(cand, dict):
            raise DashboardIntegrityError(
                f"Malformed MITRE candidate #{idx} in {context}."
            )
        if cand.get("status") != "candidate":
            raise DashboardIntegrityError(
                f"MITRE integrity violation in {context} candidate #{idx}: "
                f"status must be 'candidate', found {cand.get('status')!r}."
            )
    return raw


def _validate_attack_chain_record(chain: Any, idx: int, context: str) -> dict[str, Any]:
    if not isinstance(chain, dict):
        raise DashboardIntegrityError(f"Malformed attack chain #{idx} in {context}.")
    chain_ctx = f"{context}.chain[{idx}]"
    _parse_str_field(chain, "chain_id", chain_ctx)
    if chain.get("confirmation_status") != "correlative_candidate_only":
        raise DashboardIntegrityError(
            f"Attack-chain invariant violation in {chain_ctx}: "
            "confirmation_status must be 'correlative_candidate_only'."
        )
    if chain.get("is_confirmed_lateral_movement") is not False:
        raise DashboardIntegrityError(
            f"Attack-chain invariant violation in {chain_ctx}: "
            "is_confirmed_lateral_movement must be false."
        )
    st = _validate_finite_nonneg(chain.get("start_time"), f"{chain_ctx}.start_time")
    et = _validate_finite_nonneg(chain.get("end_time"), f"{chain_ctx}.end_time")
    if st > et:
        raise DashboardIntegrityError(
            f"Malformed attack chain #{idx} in {context}: start_time={st} > end_time={et}."
        )

    raw_events = chain.get("events")
    if not isinstance(raw_events, list):
        raise DashboardIntegrityError(
            f"Malformed attack chain #{idx} in {context}: 'events' must be a list."
        )
    for ev_idx, ev_item in enumerate(raw_events):
        ev_ctx = f"{chain_ctx}.events[{ev_idx}]"
        if not isinstance(ev_item, dict):
            raise DashboardIntegrityError(
                f"Malformed {ev_ctx}: expected JSON object, got {type(ev_item).__name__}."
            )
        _parse_str_field(ev_item, "event_id", ev_ctx)
        ev_time = _parse_int_field(ev_item, "time", ev_ctx)
        _validate_finite_nonneg(ev_time, f"{ev_ctx}.time")
        _parse_str_field(ev_item, "src_user", ev_ctx)
        _parse_str_field(ev_item, "src_computer", ev_ctx)
        _parse_str_field(ev_item, "dst_computer", ev_ctx)
        if "day_index" in ev_item and ev_item["day_index"] is not None:
            day_v = _parse_int_field(ev_item, "day_index", ev_ctx)
            if day_v != time_to_day(ev_time):
                raise DashboardIntegrityError(
                    f"Malformed {ev_ctx}: day_index={day_v} inconsistent with time={ev_time}."
                )
        if "rank" in ev_item and ev_item["rank"] is not None:
            rk = _parse_int_field(ev_item, "rank", ev_ctx)
            if rk <= 0:
                raise DashboardIntegrityError(f"Malformed {ev_ctx}: rank must be >= 1.")
        if "anomaly_score" in ev_item and ev_item["anomaly_score"] is not None:
            _parse_float_field(ev_item, "anomaly_score", ev_ctx)
        if "stream_seq" in ev_item and ev_item["stream_seq"] is not None:
            seq_v = _parse_int_field(ev_item, "stream_seq", ev_ctx)
            if seq_v < 0:
                raise DashboardIntegrityError(f"Malformed {ev_ctx}: stream_seq must be >= 0.")

    raw_links = chain.get("links")
    if not isinstance(raw_links, list):
        raise DashboardIntegrityError(
            f"Malformed attack chain #{idx} in {context}: 'links' must be a list."
        )
    for l_idx, link in enumerate(raw_links):
        l_ctx = f"{chain_ctx}.links[{l_idx}]"
        if not isinstance(link, dict):
            raise DashboardIntegrityError(
                f"Malformed {l_ctx}: expected JSON object, got {type(link).__name__}."
            )
        _parse_str_field(link, "from_event_id", l_ctx)
        _parse_str_field(link, "to_event_id", l_ctx)
        ft = _parse_int_field(link, "from_time", l_ctx)
        tt = _parse_int_field(link, "to_time", l_ctx)
        _validate_finite_nonneg(ft, f"{l_ctx}.from_time")
        _validate_finite_nonneg(tt, f"{l_ctx}.to_time")
        if ft > tt:
            raise DashboardIntegrityError(
                f"Malformed attack chain link in {l_ctx}: from_time={ft} > to_time={tt}."
            )
        ltypes = link.get("link_types")
        if not isinstance(ltypes, list):
            raise DashboardIntegrityError(f"Malformed {l_ctx}: 'link_types' must be a list.")
        if "delta_t_seconds" in link and link["delta_t_seconds"] is not None:
            dt = _validate_finite_nonneg(link["delta_t_seconds"], f"{l_ctx}.delta_t_seconds")
            if dt < 0.0:
                raise DashboardIntegrityError(f"Malformed {l_ctx}: negative delta_t_seconds.")
        for seq_key in ("from_stream_seq", "to_stream_seq"):
            if seq_key in link and link[seq_key] is not None:
                sval = _parse_int_field(link, seq_key, l_ctx)
                if sval < 0:
                    raise DashboardIntegrityError(
                        f"Malformed {l_ctx}: '{seq_key}' must be >= 0."
                    )
        for rank_key in ("from_rank", "to_rank"):
            if rank_key in link and link[rank_key] is not None:
                rval = _parse_int_field(link, rank_key, l_ctx)
                if rval < 1:
                    raise DashboardIntegrityError(
                        f"Malformed {l_ctx}: '{rank_key}' must be >= 1."
                    )
    return chain


def _normalize_alert_from_explanation(exp: Mapping[str, Any]) -> DashboardAlert:
    ev = exp["event"]
    mp = exp["model_prediction"]
    rp = exp["replay_provenance"]
    cold = ev.get("cold_start_flags") if isinstance(ev.get("cold_start_flags"), Mapping) else {}
    rank = int(ev.get("rank", 1))
    if rank <= 0:
        raise DashboardIntegrityError(f"Invalid rank={rank} in explanation for {ev['event_id']}.")
    budgets = _validate_budgets_field(ev.get("in_budgets"), rank)
    ckpt_epoch = _parse_optional_nonneg_int(
        mp.get("checkpoint_epoch"),
        "checkpoint_epoch",
        f"explanation {ev['event_id']!r}",
    )
    return DashboardAlert(
        event_id=str(ev["event_id"]),
        time=int(ev["time"]),
        day_index=int(ev["day_index"]),
        split=str(ev.get("split", "unknown")),
        src_user=str(ev["src_user"]),
        dst_user=str(ev.get("dst_user", ev["src_user"])),
        src_computer=str(ev["src_computer"]),
        dst_computer=str(ev["dst_computer"]),
        auth_type=str(ev.get("auth_type", "?")),
        logon_type=str(ev.get("logon_type", "?")),
        orientation=str(ev.get("orientation", "LogOn")),
        result=str(ev.get("result", "Success")),
        compatibility_score=float(mp["compatibility_score"]),
        anomaly_score=float(mp["anomaly_score"]),
        score_direction=str(mp.get("score_direction", "higher_is_more_anomalous")),
        rank=rank,
        in_budgets=budgets,
        stream_seq=int(ev.get("stream_seq", 0)),
        line_no=ev.get("line_no") if isinstance(ev.get("line_no"), int) else None,
        model_architecture=str(mp.get("model_architecture", "unknown")),
        model_name=str(mp.get("model_name", "unknown")),
        checkpoint_path=(
            str(mp["checkpoint_path"]) if mp.get("checkpoint_path") is not None else None
        ),
        checkpoint_sha256=(
            str(mp["checkpoint_sha256"]) if mp.get("checkpoint_sha256") is not None else None
        ),
        checkpoint_schema_version=(
            str(mp["checkpoint_schema_version"])
            if mp.get("checkpoint_schema_version") is not None
            else None
        ),
        checkpoint_epoch=ckpt_epoch,
        is_cold_start_user=bool(cold.get("is_cold_start_user", False)),
        is_cold_start_src_host=bool(cold.get("is_cold_start_src_host", False)),
        is_cold_start_dst_host=bool(cold.get("is_cold_start_dst_host", False)),
        has_explanation=True,
        coverage_verification_state=str(
            rp.get("coverage_verification_state", "coverage_incomplete")
        ),
        history_completeness_status=str(rp.get("history_completeness_status", "unknown")),
        attack_chain_id=(
            str(exp["attack_chain_id"]) if exp.get("attack_chain_id") is not None else None
        ),
    )


def _derive_coverage_badge(
    *,
    is_empty: bool,
    has_explanations: bool,
    coverage_states: Sequence[str],
) -> str:
    if is_empty:
        return "empty"
    if not has_explanations or not coverage_states:
        return "alerts_only"
    if "coverage_incomplete" in coverage_states:
        return "coverage_incomplete"
    if "coverage_assumed" in coverage_states:
        return "coverage_assumed"
    return "coverage_verified"


def _compute_daily_summaries(alerts: Sequence[DashboardAlert]) -> tuple[DayAlertSummary, ...]:
    grouped: dict[int, list[DashboardAlert]] = defaultdict(list)
    for alert in alerts:
        grouped[alert.day_index].append(alert)
    summaries: list[DayAlertSummary] = []
    for day_idx in sorted(grouped):
        items = grouped[day_idx]
        summaries.append(
            DayAlertSummary(
                day_index=day_idx,
                count=len(items),
                top50_count=sum(1 for a in items if 50 in a.in_budgets or a.rank <= 50),
                top100_count=sum(1 for a in items if 100 in a.in_budgets or a.rank <= 100),
                top500_count=sum(1 for a in items if 500 in a.in_budgets or a.rank <= 500),
                top1000_count=sum(1 for a in items if 1000 in a.in_budgets or a.rank <= 1000),
                max_anomaly_score=max(a.anomaly_score for a in items),
            )
        )
    return tuple(summaries)


def _compute_model_breakdown(alerts: Sequence[DashboardAlert]) -> tuple[ModelBreakdownItem, ...]:
    grouped: dict[tuple[str, str, int | None, str | None], int] = defaultdict(int)
    for alert in alerts:
        key = (
            alert.model_architecture,
            alert.model_name,
            alert.checkpoint_epoch,
            alert.checkpoint_sha256,
        )
        grouped[key] += 1
    items = [
        ModelBreakdownItem(
            model_architecture=k[0],
            model_name=k[1],
            checkpoint_epoch=k[2],
            checkpoint_sha256=k[3],
            count=cnt,
        )
        for k, cnt in sorted(grouped.items(), key=lambda pair: (-pair[1], pair[0][0], pair[0][1]))
    ]
    return tuple(items)


def _alert_sort_key(alert: DashboardAlert, sort_mode: str) -> tuple[Any, ...]:
    if sort_mode == "anomaly_desc":
        return (
            -alert.anomaly_score,
            alert.time,
            alert.src_user,
            alert.src_computer,
            alert.dst_computer,
            alert.event_id,
            alert.stream_seq,
        )
    if sort_mode == "time_asc":
        return (alert.time, alert.rank, alert.stream_seq, alert.event_id)
    if sort_mode == "time_desc":
        return (-alert.time, alert.rank, alert.stream_seq, alert.event_id)
    return (
        alert.day_index,
        alert.rank,
        -alert.anomaly_score,
        alert.time,
        alert.src_user,
        alert.src_computer,
        alert.dst_computer,
        alert.event_id,
    )


class DashboardDataStore:
    """Immutable read-only in-memory store backing the GraphSentinel dashboard."""

    def __init__(
        self,
        *,
        alerts: Sequence[DashboardAlert],
        provenance: CoverageProvenanceSummary,
        explanations_by_id: Mapping[str, dict[str, Any]] | None = None,
        attack_chains: Sequence[dict[str, Any]] = (),
        bundle_provenance: BundleProvenance | None = None,
        explanations_by_composite: Mapping[tuple[str, int], dict[str, Any]] | None = None,
    ) -> None:
        self.alerts: tuple[DashboardAlert, ...] = tuple(alerts)
        self.provenance: CoverageProvenanceSummary = provenance
        self.explanations_by_id: dict[str, dict[str, Any]] = dict(explanations_by_id or {})
        self.attack_chains: tuple[dict[str, Any], ...] = tuple(attack_chains)
        self.bundle_provenance: BundleProvenance = (
            bundle_provenance
            if bundle_provenance is not None
            else BundleProvenance(
                has_bundle=bool(self.attack_chains),
                bundle_explanation_count=len(self.explanations_by_id),
                bundle_chain_count=len(self.attack_chains),
            )
        )
        self.daily_summaries: tuple[DayAlertSummary, ...] = _compute_daily_summaries(self.alerts)
        self.model_breakdown: tuple[ModelBreakdownItem, ...] = _compute_model_breakdown(self.alerts)
        self._available_days: tuple[int, ...] = tuple(d.day_index for d in self.daily_summaries)

        by_id: dict[str, list[DashboardAlert]] = defaultdict(list)
        by_comp: dict[tuple[str, int], DashboardAlert] = {}
        for alert in self.alerts:
            by_id[alert.event_id].append(alert)
            by_comp[(alert.event_id, alert.stream_seq)] = alert
        self._alerts_by_id: dict[str, tuple[DashboardAlert, ...]] = {
            k: tuple(v) for k, v in by_id.items()
        }
        self._alerts_by_composite: dict[tuple[str, int], DashboardAlert] = by_comp

        exp_comp: dict[tuple[str, int], dict[str, Any]] = {}
        if explanations_by_composite is not None:
            exp_comp.update(explanations_by_composite)
        else:
            for ev_id, exp in self.explanations_by_id.items():
                seq = int(exp.get("event", {}).get("stream_seq", 0))
                exp_comp[(ev_id, seq)] = exp
        self._explanations_by_composite: dict[tuple[str, int], dict[str, Any]] = exp_comp

        exp_id_list: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (ev_id, _seq), exp in exp_comp.items():
            exp_id_list[ev_id].append(exp)
        self._explanations_by_id_list: dict[str, tuple[dict[str, Any], ...]] = {
            k: tuple(v) for k, v in exp_id_list.items()
        }

        self._chain_views: tuple[ChainDetailView, ...] = tuple(
            self._build_chain_detail_view(ch) for ch in self.attack_chains
        )
        self._chains_by_id: dict[str, ChainDetailView] = {
            cv.chain_id: cv for cv in self._chain_views
        }

    def _resolve_alert_link(
        self,
        *,
        event_id: str,
        time: int,
        day_index: int,
        rank: int,
        anomaly_score: float,
        stream_seq: int | None = None,
    ) -> tuple[int | None, bool]:
        """Resolve unambiguous stream_seq for an alert link without arbitrary tie picks."""
        if stream_seq is not None and (event_id, int(stream_seq)) in self._alerts_by_composite:
            return int(stream_seq), False
        matches = self._alerts_by_id.get(event_id, ())
        if len(matches) == 1:
            return matches[0].stream_seq, False
        if len(matches) > 1:
            narrowed = [
                m
                for m in matches
                if m.time == time
                and m.day_index == day_index
                and m.rank == rank
                and abs(m.anomaly_score - anomaly_score) <= 1e-6
            ]
            if len(narrowed) == 1:
                return narrowed[0].stream_seq, False
            return None, True
        return stream_seq, False

    def _build_chain_detail_view(self, chain: Mapping[str, Any]) -> ChainDetailView:
        event_refs: list[ChainEventRef] = []
        for ev_item in chain.get("events", []) or []:
            eid = str(ev_item["event_id"])
            t_val = int(ev_item["time"])
            day_val = int(ev_item.get("day_index", time_to_day(t_val)))
            rank_val = int(ev_item.get("rank", 1))
            anom_val = float(ev_item.get("anomaly_score", 0.0))
            raw_seq = ev_item.get("stream_seq")
            seq_hint = (
                int(raw_seq)
                if isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
                else None
            )
            resolved_seq, is_ambig = self._resolve_alert_link(
                event_id=eid,
                time=t_val,
                day_index=day_val,
                rank=rank_val,
                anomaly_score=anom_val,
                stream_seq=seq_hint,
            )
            event_refs.append(
                ChainEventRef(
                    event_id=eid,
                    time=t_val,
                    day_index=day_val,
                    src_user=str(ev_item["src_user"]),
                    src_computer=str(ev_item["src_computer"]),
                    dst_computer=str(ev_item["dst_computer"]),
                    anomaly_score=anom_val,
                    rank=rank_val,
                    r1_relationship_status=str(
                        ev_item.get("r1_relationship_status", "unknown_without_state")
                    ),
                    resolved_stream_seq=resolved_seq,
                    is_ambiguous_id=is_ambig,
                )
            )
        nov = chain.get("relationship_novelty_summary") or {}
        return ChainDetailView(
            chain_id=str(chain["chain_id"]),
            confirmation_status=str(chain["confirmation_status"]),
            is_confirmed_lateral_movement=bool(chain["is_confirmed_lateral_movement"]),
            start_time=int(chain["start_time"]),
            end_time=int(chain["end_time"]),
            duration_seconds=int(chain.get("duration_seconds", 0)),
            event_count=int(chain.get("event_count", len(event_refs))),
            events=tuple(event_refs),
            links=tuple(dict(lnk) for lnk in (chain.get("links") or [])),
            unique_users=tuple(str(u) for u in (chain.get("unique_users") or [])),
            unique_hosts=tuple(str(h) for h in (chain.get("unique_hosts") or [])),
            min_anomaly_score=float(chain.get("min_anomaly_score", 0.0)),
            max_anomaly_score=float(chain.get("max_anomaly_score", 0.0)),
            relationship_novelty_summary={str(k): int(v) for k, v in nov.items()},
        )

    def _explanation_for_alert(self, alert: DashboardAlert) -> dict[str, Any] | None:
        exp = self._explanations_by_composite.get((alert.event_id, alert.stream_seq))
        if exp is not None:
            return exp
        if len(self._alerts_by_id.get(alert.event_id, ())) == 1:
            id_matches = self._explanations_by_id_list.get(alert.event_id, ())
            if len(id_matches) == 1:
                return id_matches[0]
        return None

    def _build_alert_detail_view(self, alert: DashboardAlert) -> AlertDetailView:
        exp = self._explanation_for_alert(alert)
        if exp is None:
            att_status = (
                "not_applicable_graphsage"
                if alert.model_architecture == "graphsage"
                else "unavailable_no_explanation"
            )
            att_reason = (
                "GATv2 attention attribution is not applicable to HeteroGraphSAGE."
                if alert.model_architecture == "graphsage"
                else "No Phase 7.3 explanation record was generated or loaded for this alert."
            )
            return AlertDetailView(
                alert=alert,
                explanation=None,
                causal_status="unavailable_no_explanation",
                causal_reason=(
                    "No Phase 7.3 explanation record was generated or loaded for this alert."
                ),
                attention_status=att_status,
                attention_reason=att_reason,
                mitre_status="unavailable_no_explanation",
                mitre_reason=(
                    "No Phase 7.3 explanation record was generated or loaded for this alert."
                ),
                chain_summary=(
                    self._chains_by_id.get(alert.attack_chain_id)
                    if alert.attack_chain_id is not None
                    else None
                ),
            )

        cg = exp["causal_graph_context"]
        if bool(cg.get("available", False)):
            causal_status = "available"
            causal_reason = None
        else:
            causal_status = str(cg.get("status", "unavailable"))
            causal_reason = str(cg.get("reason") or "Causal graph context is unavailable.")

        att = exp["attention_evidence"]
        if bool(att.get("available", False)):
            att_status = "available"
            att_reason = None
        else:
            att_status = str(att.get("status", "unavailable"))
            att_reason = str(
                att.get("reason") or f"Attention evidence is unavailable ({att_status})."
            )

        mitre = exp["mitre_attack_candidates"]
        cands = mitre.get("candidate_techniques") or []
        if cands:
            mitre_status = "available"
            mitre_reason = None
        else:
            mitre_status = "no_findings"
            mitre_reason = (
                "Explained telemetry did not satisfy conservative criteria for candidate "
                "T1078 or T1021 hypotheses."
            )

        chain_id = exp.get("attack_chain_id") or alert.attack_chain_id
        return AlertDetailView(
            alert=alert,
            explanation=exp,
            causal_status=causal_status,
            causal_reason=causal_reason,
            attention_status=att_status,
            attention_reason=att_reason,
            mitre_status=mitre_status,
            mitre_reason=mitre_reason,
            chain_summary=(
                self._chains_by_id.get(str(chain_id)) if chain_id is not None else None
            ),
        )

    def lookup_alert(
        self,
        event_id: str,
        *,
        stream_seq: int | None = None,
    ) -> AlertLookupResult:
        """Resolve an alert by ``(event_id, stream_seq)``, requiring disambiguation on ties."""
        matches = self._alerts_by_id.get(event_id, ())
        if not matches:
            return AlertLookupResult(
                found=False, ambiguous=False, matching_alerts=(), detail=None
            )
        if stream_seq is not None:
            exact = self._alerts_by_composite.get((event_id, int(stream_seq)))
            if exact is None:
                return AlertLookupResult(
                    found=False, ambiguous=False, matching_alerts=(), detail=None
                )
            return AlertLookupResult(
                found=True,
                ambiguous=False,
                matching_alerts=(exact,),
                detail=self._build_alert_detail_view(exact),
            )
        if len(matches) > 1:
            return AlertLookupResult(
                found=True,
                ambiguous=True,
                matching_alerts=matches,
                detail=None,
            )
        return AlertLookupResult(
            found=True,
            ambiguous=False,
            matching_alerts=matches,
            detail=self._build_alert_detail_view(matches[0]),
        )

    def list_chains(self) -> ChainListView:
        """Return candidate attack-chain listing with explicit unavailable/no-findings state."""
        if not self.bundle_provenance.has_bundle:
            if self.is_empty and not self._explanations_by_composite:
                return ChainListView(
                    availability_status="unavailable_no_artifacts",
                    reason="No artifacts loaded in standby state.",
                    chains=(),
                )
            if self.provenance.mode == "alerts_only":
                return ChainListView(
                    availability_status="unavailable_alerts_only",
                    reason=(
                        "Loaded ranked alerts JSONL without a Phase 7.3 explanations.json "
                        "bundle; correlative attack chains are unavailable in alerts-only mode."
                    ),
                    chains=(),
                )
            return ChainListView(
                availability_status="unavailable_jsonl_no_chains",
                reason=(
                    "Loaded per-alert explanations.jsonl without an explanations.json bundle; "
                    "bundle-level attack_chains[] require explanations.json."
                ),
                chains=(),
            )
        if not self._chain_views:
            return ChainListView(
                availability_status="no_findings",
                reason=(
                    "Complete explanations.json bundle loaded cleanly; 0 correlative chains "
                    "met window and minimum-length criteria."
                ),
                chains=(),
            )
        return ChainListView(
            availability_status="available",
            reason="",
            chains=self._chain_views,
        )

    def query_chains(
        self,
        query: ChainFilterQuery | None = None,
    ) -> PaginatedChainsResult:
        """Filter, deterministically sort (with chain_id tie-breaker), and paginate chains."""
        q = query or ChainFilterQuery()
        base = self.list_chains()
        available_link_types = tuple(
            sorted({lt for c in base.chains for lt in c.link_types})
        )
        page_size = max(1, min(int(q.page_size), MAX_PAGE_SIZE))
        min_events = (
            int(q.min_events) if q.min_events is not None and int(q.min_events) >= 1 else None
        )
        sort_key = q.sort if q.sort in ALLOWED_CHAIN_SORTS else "length_desc"
        link_type = q.link_type.strip() if q.link_type else "any"
        if not link_type:
            link_type = "any"
        normalized_q = ChainFilterQuery(
            search=q.search,
            link_type=link_type,
            min_events=min_events,
            sort=sort_key,
            page=max(1, int(q.page)),
            page_size=page_size,
        )

        if base.availability_status != "available":
            return PaginatedChainsResult(
                availability_status=base.availability_status,
                reason=base.reason,
                query=normalized_q,
                total_loaded=0,
                total_matching=0,
                page=1,
                page_size=page_size,
                total_pages=1,
                start_item=0,
                end_item=0,
                has_prev=False,
                has_next=False,
                available_link_types=(),
                chains=(),
            )

        filtered = list(base.chains)
        search_term = normalized_q.search.strip().lower()
        if search_term:
            filtered = [
                c
                for c in filtered
                if (
                    search_term in c.chain_id.lower()
                    or any(search_term in u.lower() for u in c.unique_users)
                    or any(search_term in h.lower() for h in c.unique_hosts)
                    or any(search_term in ev.event_id.lower() for ev in c.events)
                    or any(search_term in lt.lower() for lt in c.link_types)
                )
            ]
        if link_type.lower() != "any":
            lt_norm = link_type.lower()
            filtered = [
                c for c in filtered if any(lt.lower() == lt_norm for lt in c.link_types)
            ]
        if min_events is not None:
            filtered = [c for c in filtered if c.event_count >= min_events]

        if sort_key == "length_asc":
            filtered.sort(key=lambda c: (c.event_count, c.start_time, c.chain_id))
        elif sort_key == "time_asc":
            filtered.sort(key=lambda c: (c.start_time, c.end_time, c.chain_id))
        elif sort_key == "time_desc":
            filtered.sort(key=lambda c: (-c.start_time, -c.end_time, c.chain_id))
        elif sort_key == "span_desc":
            filtered.sort(key=lambda c: (-c.duration_seconds, -c.event_count, c.chain_id))
        elif sort_key == "chain_id_asc":
            filtered.sort(key=lambda c: (c.chain_id,))
        else:  # length_desc default
            filtered.sort(key=lambda c: (-c.event_count, c.start_time, c.chain_id))

        total_matching = len(filtered)
        total_pages = max(1, math.ceil(total_matching / page_size))
        page = max(1, min(normalized_q.page, total_pages))
        final_q = ChainFilterQuery(
            search=normalized_q.search,
            link_type=normalized_q.link_type,
            min_events=normalized_q.min_events,
            sort=sort_key,
            page=page,
            page_size=page_size,
        )
        offset = (page - 1) * page_size
        page_items = tuple(filtered[offset : offset + page_size])
        start_item = offset + 1 if page_items else 0
        end_item = offset + len(page_items)
        return PaginatedChainsResult(
            availability_status="available",
            reason="",
            query=final_q,
            total_loaded=len(base.chains),
            total_matching=total_matching,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            start_item=start_item,
            end_item=end_item,
            has_prev=page > 1,
            has_next=page < total_pages,
            available_link_types=available_link_types,
            chains=page_items,
        )

    def get_chain_detail(self, chain_id: str) -> ChainDetailView | None:
        """Look up one validated ``ChainDetailView`` strictly in memory."""
        return self._chains_by_id.get(chain_id)

    def get_mitre_overview(self) -> MitreAggregateView:
        """Aggregate conservative ATT&CK candidates without fabricating telemetry."""
        explained_items = sorted(
            self._explanations_by_composite.items(),
            key=lambda pair: (
                int(pair[1]["event"]["time"]),
                int(pair[1]["event"].get("rank", 1)),
                pair[0][0],
                pair[0][1],
            ),
        )
        if not explained_items:
            if self.is_empty:
                return MitreAggregateView(
                    availability_status="unavailable_no_artifacts",
                    reason="No artifacts loaded in standby state.",
                    explained_alert_count=0,
                    candidate_groups=(),
                    insufficient_entries=(),
                    unsupported_techniques=UNSUPPORTED_TECHNIQUES,
                )
            return MitreAggregateView(
                availability_status="unavailable_alerts_only",
                reason=(
                    "Alerts-only mode: Phase 7.3 explanations JSON/JSONL were not supplied, "
                    "so conservative ATT&CK candidate mappings are unavailable."
                ),
                explained_alert_count=0,
                candidate_groups=(),
                insufficient_entries=(),
                unsupported_techniques=UNSUPPORTED_TECHNIQUES,
            )

        grouped_occ: dict[str, list[MitreAlertOccurrence]] = defaultdict(list)
        tech_meta: dict[str, dict[str, Any]] = {}
        insufficient: list[dict[str, Any]] = []

        for (_eid, seq), exp in explained_items:
            ev = exp["event"]
            mp = exp["model_prediction"]
            mitre = exp["mitre_attack_candidates"]
            eid = str(ev["event_id"])
            t_val = int(ev["time"])
            day_val = int(ev["day_index"])
            rank_val = int(ev.get("rank", 1))
            anom_val = float(mp["anomaly_score"])
            resolved_seq, is_ambig = self._resolve_alert_link(
                event_id=eid,
                time=t_val,
                day_index=day_val,
                rank=rank_val,
                anomaly_score=anom_val,
                stream_seq=seq,
            )

            for cand in mitre.get("candidate_techniques", []) or []:
                tid = str(cand["technique_id"])
                tech_meta.setdefault(
                    tid,
                    {
                        "name": str(cand["name"]),
                        "tactic": str(cand.get("tactic", "")),
                        "status": str(cand["status"]),
                        "confidence": str(cand.get("confidence", "low")),
                        "limitations": tuple(str(x) for x in (cand.get("limitations") or [])),
                    },
                )
                grouped_occ[tid].append(
                    MitreAlertOccurrence(
                        event_id=eid,
                        stream_seq=resolved_seq,
                        is_ambiguous_id=is_ambig,
                        time=t_val,
                        day_index=day_val,
                        src_user=str(ev["src_user"]),
                        src_computer=str(ev["src_computer"]),
                        dst_computer=str(ev["dst_computer"]),
                        rank=rank_val,
                        anomaly_score=anom_val,
                        observed_evidence=tuple(
                            str(x) for x in (cand.get("observed_evidence") or [])
                        ),
                        rationale=str(cand.get("rationale", "")),
                        limitations=tuple(str(x) for x in (cand.get("limitations") or [])),
                    )
                )

            for ins in mitre.get("insufficient_telemetry", []) or []:
                if isinstance(ins, dict):
                    insufficient.append(
                        {
                            "event_id": eid,
                            "stream_seq": resolved_seq,
                            "is_ambiguous_id": is_ambig,
                            "technique_id": str(ins.get("technique_id", "")),
                            "name": str(ins.get("name", "")),
                            "reason": str(ins.get("reason", "")),
                        }
                    )

        groups = tuple(
            MitreTechniqueGroup(
                technique_id=tid,
                name=tech_meta[tid]["name"],
                tactic=tech_meta[tid]["tactic"],
                status=tech_meta[tid]["status"],
                confidence=tech_meta[tid]["confidence"],
                limitations=tech_meta[tid]["limitations"],
                occurrences=tuple(grouped_occ[tid]),
            )
            for tid in sorted(grouped_occ)
        )
        status = "available" if groups else "no_findings"
        reason = (
            ""
            if groups
            else (
                f"Evaluated {len(explained_items)} explained alert(s); none met conservative "
                "criteria for T1078 or T1021 candidate mapping."
            )
        )
        return MitreAggregateView(
            availability_status=status,
            reason=reason,
            explained_alert_count=len(explained_items),
            candidate_groups=groups,
            insufficient_entries=tuple(insufficient),
            unsupported_techniques=UNSUPPORTED_TECHNIQUES,
        )

    def get_provenance_overview(self) -> ProvenanceOverview:
        """Return Module 6 provenance view separating file hashes, invariance, and parity."""
        exps = list(self._explanations_by_composite.values())
        inv_true = sum(
            1
            for e in exps
            if e.get("attention_evidence", {}).get("score_invariance_verified") is True
        )
        inv_na = sum(
            1
            for e in exps
            if e.get("attention_evidence", {}).get("status") == "not_applicable_graphsage"
        )
        parity_statuses = self.provenance.recomputed_score_parity_statuses
        parity_status = parity_statuses[0] if parity_statuses else "not_verified"
        if parity_statuses and parity_statuses != ("not_verified",):
            parity_status = ", ".join(parity_statuses)

        return ProvenanceOverview(
            provenance=self.provenance,
            bundle_provenance=self.bundle_provenance,
            model_breakdown=self.model_breakdown,
            explained_alert_count=len(exps),
            invariance_verified_count=inv_true,
            invariance_not_applicable_count=inv_na,
            recomputed_score_parity_status=parity_status,
            recomputed_score_parity_reason=self.provenance.recomputed_score_parity_note,
            hash_trust_disclaimer=(
                "SHA-256 checksums reflect the bytes of loaded files on local disk at dashboard "
                "startup; displayed hashes are integrity fingerprints only and do not serve as "
                "independent cryptographic verification of training lineage or batch parity."
            ),
        )

    @property
    def is_empty(self) -> bool:
        """Return True when zero alerts are loaded (standby / empty state)."""
        return len(self.alerts) == 0

    @property
    def is_synthetic_demo(self) -> bool:
        """Return True when run_dir contains a validated synthetic demo manifest."""
        return self.provenance.synthetic_demo is not None

    def available_days(self) -> tuple[int, ...]:
        """Return sorted distinct day indices present in loaded alerts."""
        return self._available_days

    def get_overview(self, *, preview_limit: int = 10) -> DashboardOverview:
        """Build the immutable Security Overview view model."""
        top_sorted = sorted(self.alerts, key=lambda a: _alert_sort_key(a, "anomaly_desc"))
        return DashboardOverview(
            is_empty=self.is_empty,
            mode=self.provenance.mode,
            total_alerts=len(self.alerts),
            day_count=len(self.daily_summaries),
            min_time=min((a.time for a in self.alerts), default=None),
            max_time=max((a.time for a in self.alerts), default=None),
            max_anomaly_score=max((a.anomaly_score for a in self.alerts), default=None),
            cold_start_alert_count=sum(1 for a in self.alerts if a.any_cold_start),
            unique_users=len({a.src_user for a in self.alerts}),
            unique_src_hosts=len({a.src_computer for a in self.alerts}),
            unique_dst_hosts=len({a.dst_computer for a in self.alerts}),
            daily_summaries=self.daily_summaries,
            model_breakdown=self.model_breakdown,
            top_alerts_preview=tuple(top_sorted[: max(0, preview_limit)]),
            provenance=self.provenance,
        )

    def query_alerts(self, query: AlertFilterQuery) -> PaginatedAlertsResult:
        """Apply search, filters, sorting, and server-side pagination."""
        search_norm = query.search.strip().lower()
        sort_mode = (
            query.sort
            if query.sort in ("rank", "anomaly_desc", "time_asc", "time_desc")
            else "rank"
        )
        cold_mode = (
            query.cold_start
            if query.cold_start in ("any", "yes", "user", "src_host", "dst_host")
            else "any"
        )
        page_size = max(1, min(int(query.page_size), MAX_PAGE_SIZE))

        filtered: list[DashboardAlert] = []
        for alert in self.alerts:
            if query.day is not None and alert.day_index != query.day:
                continue
            if query.k is not None:
                if query.k not in alert.in_budgets and alert.rank > query.k:
                    continue
            if query.min_score is not None and alert.anomaly_score < query.min_score:
                continue
            if cold_mode == "yes" and not alert.any_cold_start:
                continue
            if cold_mode == "user" and not alert.is_cold_start_user:
                continue
            if cold_mode == "src_host" and not alert.is_cold_start_src_host:
                continue
            if cold_mode == "dst_host" and not alert.is_cold_start_dst_host:
                continue
            if search_norm:
                haystack = " ".join(
                    (
                        alert.event_id,
                        alert.src_user,
                        alert.dst_user,
                        alert.src_computer,
                        alert.dst_computer,
                        alert.auth_type,
                        alert.logon_type,
                        alert.model_architecture,
                        alert.model_name,
                    )
                ).lower()
                if search_norm not in haystack:
                    continue
            filtered.append(alert)

        filtered.sort(key=lambda a: _alert_sort_key(a, sort_mode))
        total_matching = len(filtered)
        total_pages = max(1, math.ceil(total_matching / page_size)) if total_matching > 0 else 1
        page = max(1, min(int(query.page), total_pages))

        offset = (page - 1) * page_size
        slice_alerts = tuple(filtered[offset : offset + page_size])
        start_item = offset + 1 if slice_alerts else 0
        end_item = offset + len(slice_alerts)

        normalized_query = AlertFilterQuery(
            search=query.search.strip(),
            day=query.day,
            k=query.k,
            min_score=query.min_score,
            cold_start=cold_mode,
            sort=sort_mode,
            page=page,
            page_size=page_size,
        )
        return PaginatedAlertsResult(
            query=normalized_query,
            total_matching=total_matching,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            start_item=start_item,
            end_item=end_item,
            has_prev=page > 1 and total_matching > 0,
            has_next=page < total_pages and total_matching > 0,
            alerts=slice_alerts,
        )

    def health_payload(self) -> dict[str, Any]:
        """Return machine-readable read-only health and provenance summary for /healthz."""
        return {
            "status": "ok",
            "read_only": True,
            "labels_used": False,
            "test_partition_protected": True,
            "test_interval": [TEST_START_TIME, TEST_END_TIME],
            "is_empty": self.is_empty,
            "mode": self.provenance.mode,
            "total_alerts": len(self.alerts),
            "explanation_count": len(self.explanations_by_id),
            "attack_chain_count": len(self.attack_chains),
            "coverage_badge": self.provenance.coverage_badge,
            "artifacts": [
                {
                    "artifact_type": a.artifact_type,
                    "path": a.path,
                    "sha256": a.sha256,
                    "size_bytes": a.size_bytes,
                    "record_count": a.record_count,
                }
                for a in self.provenance.artifacts
            ],
        }


def _alerts_top_k_sort_key(path: Path) -> tuple[int, int, str]:
    m = _ALERTS_TOP_K_RE.match(path.name)
    if m is not None:
        return (1, int(m.group(1)), path.name)
    return (0, 0, path.name)


def _discover_run_dir_artifacts(
    run_dir: Path,
    *,
    alerts_jsonl: Path | None,
    explanations_json: Path | None,
    explanations_jsonl: Path | None,
    metrics_json: Path | None,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    _require_dir(run_dir, "--run-dir")
    if explanations_json is None:
        cand = run_dir / "explanations.json"
        if cand.exists():
            explanations_json = cand
    if explanations_jsonl is None:
        cand = run_dir / "explanations.jsonl"
        if cand.exists():
            explanations_jsonl = cand
    if alerts_jsonl is None:
        cands = sorted(run_dir.glob("alerts_top*.jsonl"), key=_alerts_top_k_sort_key)
        if cands:
            alerts_jsonl = cands[-1]
    if metrics_json is None:
        cand = run_dir / "inference_metrics.json"
        if cand.exists():
            metrics_json = cand
    return alerts_jsonl, explanations_json, explanations_jsonl, metrics_json


def _load_metrics_json(path: Path) -> tuple[dict[str, Any], ArtifactProvenance]:
    _require_file(path, "--metrics-json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DashboardIntegrityError(
            f"Malformed JSON in metrics file '{path}': {exc.msg}"
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("metrics"), dict):
        raise DashboardIntegrityError(
            f"Malformed inference metrics JSON at '{path}': missing 'metrics' object."
        )
    metrics_block = raw["metrics"]
    for t_key in ("min_time", "max_time", "last_committed_time"):
        _check_not_in_test(metrics_block.get(t_key), f"{path}.metrics.{t_key}")
    summary = {
        "phase": raw.get("phase"),
        "finished_at_utc": raw.get("finished_at_utc"),
        "labels_used": bool(raw.get("labels_used", False)),
        "test_partition_protected": bool(raw.get("test_partition_protected", False)),
        "budgets_per_day": raw.get("budgets_per_day"),
        "output_k": raw.get("output_k"),
        "metrics": dict(metrics_block),
    }
    prov = ArtifactProvenance(
        artifact_type="inference_metrics_json",
        path=str(path),
        sha256=compute_file_sha256(path),
        size_bytes=path.stat().st_size,
        record_count=1,
    )
    return summary, prov


def _load_explanations_json_bundle(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], ArtifactProvenance]:
    _require_file(path, "--explanations-json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DashboardIntegrityError(
            f"Malformed JSON in explanations bundle '{path}': {exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise DashboardIntegrityError(f"Malformed explanations JSON '{path}': expected object.")
    if raw.get("schema_version") != EXPLANATION_SCHEMA_VERSION:
        raise DashboardIntegrityError(
            f"Unsupported explanations bundle schema_version in '{path}': "
            f"{raw.get('schema_version')!r} (expected {EXPLANATION_SCHEMA_VERSION!r})."
        )
    raw_exps = raw.get("explanations")
    if not isinstance(raw_exps, list):
        raise DashboardIntegrityError(
            f"Malformed explanations JSON '{path}': missing explanations[]."
        )
    raw_chains = raw.get("attack_chains", [])
    if not isinstance(raw_chains, list):
        raise DashboardIntegrityError(
            f"Malformed explanations JSON '{path}': invalid attack_chains[]."
        )

    rp = raw.get("replay_provenance")
    if isinstance(rp, dict):
        for rp_field in (
            "replay_start_time",
            "replay_end_time",
            "last_committed_timestamp",
            "initial_state_last_committed_time",
            "required_coverage_start",
            "effective_replay_coverage_start",
        ):
            val = rp.get(rp_field)
            if val is not None:
                _validate_finite_nonneg(
                    val,
                    f"{path}.replay_provenance.{rp_field}",
                    allow_minus_one=(
                        rp_field
                        in ("last_committed_timestamp", "initial_state_last_committed_time")
                    ),
                )

    init_prov = raw.get("initial_state_provenance")
    if isinstance(init_prov, dict) and init_prov.get("last_committed_time") is not None:
        _validate_finite_nonneg(
            init_prov.get("last_committed_time"),
            f"{path}.initial_state_provenance.last_committed_time",
            allow_minus_one=True,
        )

    exps = [
        _validate_and_normalize_explanation(item, f"{path}.explanations[{idx}]")
        for idx, item in enumerate(raw_exps)
    ]
    chains = [
        _validate_attack_chain_record(item, idx, str(path))
        for idx, item in enumerate(raw_chains)
    ]
    prov = ArtifactProvenance(
        artifact_type="explanations_json",
        path=str(path),
        sha256=compute_file_sha256(path),
        size_bytes=path.stat().st_size,
        record_count=len(exps),
    )
    return exps, chains, raw, prov


def _load_explanations_jsonl(path: Path) -> tuple[list[dict[str, Any]], ArtifactProvenance]:
    _require_file(path, "--explanations-jsonl")
    exps: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DashboardIntegrityError(
                    f"Malformed JSON in explanations JSONL '{path}' at line {line_no}: {exc.msg}"
                ) from exc
            exps.append(_validate_and_normalize_explanation(parsed, f"{path}:{line_no}"))
    prov = ArtifactProvenance(
        artifact_type="explanations_jsonl",
        path=str(path),
        sha256=compute_file_sha256(path),
        size_bytes=path.stat().st_size,
        record_count=len(exps),
    )
    return exps, prov


def _collect_notices(
    *,
    is_empty: bool,
    has_explanations: bool,
    coverage_badge: str,
    run_dir: Path | None,
) -> tuple[str, ...]:
    notices: list[str] = [
        "Read-only analyst view: zero model inference, zero training, zero Red Team labels.",
        f"Test partition [{TEST_START_TIME}, {TEST_END_TIME}) is blocked across all inputs.",
    ]
    if is_empty:
        if run_dir is not None:
            notices.append(
                f"No supported artifacts found in run directory '{run_dir}'; "
                "displaying empty standby state."
            )
        else:
            notices.append(
                "No alert or explanation artifacts supplied; displaying empty standby state."
            )
    elif not has_explanations:
        notices.append(
            "Alerts-only mode: replay coverage and Phase 7.3 explanations "
            "JSON/JSONL were not supplied."
        )
    elif coverage_badge == "coverage_incomplete":
        notices.append(
            "Replay coverage is INCOMPLETE; historical graph context may omit prior events."
        )
    elif coverage_badge == "coverage_assumed":
        notices.append(
            "Replay coverage is ASSUMED (observed start matches without trusted prefix manifest)."
        )
    return tuple(notices)


def _load_synthetic_demo_manifest(path: Path) -> SyntheticDemoNotice:
    """Validate SYNTHETIC_DEMO_MANIFEST.json strictly inside the selected run directory."""
    _require_file(path, "SYNTHETIC_DEMO_MANIFEST.json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DashboardIntegrityError(
            f"Malformed JSON in synthetic demo manifest '{path}': {exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise DashboardIntegrityError(
            f"Malformed synthetic demo manifest '{path}': expected JSON object."
        )
    if raw.get("notice") != "SYNTHETIC DEMONSTRATION":
        raise DashboardIntegrityError(
            f"Invalid synthetic demo manifest '{path}': "
            "'notice' must equal 'SYNTHETIC DEMONSTRATION'."
        )
    if raw.get("labels_used") is not False:
        raise DashboardIntegrityError(
            f"Invalid synthetic demo manifest '{path}': 'labels_used' must be false."
        )
    if raw.get("evaluation_metrics_computed") is not False:
        raise DashboardIntegrityError(
            f"Invalid synthetic demo manifest '{path}': "
            "'evaluation_metrics_computed' must be false."
        )
    disclaimer = raw.get("disclaimer", "")
    if disclaimer is not None and not isinstance(disclaimer, str):
        raise DashboardIntegrityError(
            f"Malformed synthetic demo manifest '{path}': 'disclaimer' must be a string."
        )
    generated_at = raw.get("generated_at_utc")
    if generated_at is not None and not isinstance(generated_at, str):
        raise DashboardIntegrityError(
            f"Malformed synthetic demo manifest '{path}': 'generated_at_utc' must be a string."
        )
    return SyntheticDemoNotice(
        is_synthetic_demo=True,
        manifest_path=str(path),
        sha256=compute_file_sha256(path),
        notice="SYNTHETIC DEMONSTRATION",
        disclaimer=str(disclaimer or ""),
        generated_at_utc=generated_at,
    )


def _extract_source_meta_fields(
    source_records: list[dict[str, Any]],
    *,
    is_explanation: bool = False,
    bundle_ckpt: Mapping[str, Any] | None = None,
    source_name: str = "artifact",
) -> dict[str, set[str]]:
    fields: dict[str, set[str]] = {
        "checkpoint_sha256": set(),
        "checkpoint_epoch": set(),
        "model_architecture": set(),
    }
    for idx, rec in enumerate(source_records):
        container = rec.get("model_prediction", {}) if is_explanation else rec
        if not isinstance(container, Mapping):
            continue
        sha = container.get("checkpoint_sha256")
        if sha is not None and str(sha).strip():
            fields["checkpoint_sha256"].add(str(sha).strip())
        ep = _parse_optional_nonneg_int(
            container.get("checkpoint_epoch"),
            "checkpoint_epoch",
            f"{source_name}[{idx}]",
        )
        if ep is not None:
            fields["checkpoint_epoch"].add(str(ep))
        arch = container.get("model_architecture")
        if arch is not None and str(arch).strip():
            fields["model_architecture"].add(str(arch).strip().lower())

    if is_explanation and isinstance(bundle_ckpt, Mapping):
        sha = bundle_ckpt.get("checkpoint_sha256")
        if sha is not None and str(sha).strip():
            fields["checkpoint_sha256"].add(str(sha).strip())
        ep = _parse_optional_nonneg_int(
            bundle_ckpt.get("checkpoint_epoch"),
            "checkpoint_epoch",
            f"{source_name}.checkpoint_provenance",
        )
        if ep is not None:
            fields["checkpoint_epoch"].add(str(ep))
        arch = bundle_ckpt.get("model_architecture")
        if arch is not None and str(arch).strip():
            fields["model_architecture"].add(str(arch).strip().lower())

    return fields


def _analyze_cross_artifact_consistency(
    *,
    alerts_loaded: bool,
    raw_alerts: list[dict[str, Any]],
    explanations_loaded: bool,
    explanations_by_composite: Mapping[tuple[str, int], dict[str, Any]],
    matched_exp_composites: set[tuple[str, int]],
    bundle_prov: BundleProvenance,
    run_metrics_summary: Mapping[str, Any] | None,
) -> tuple[str, tuple[CrossArtifactWarning, ...]]:
    """Compare loaded artifacts without dropping records or confusing missing metadata."""
    sources: list[tuple[str, dict[str, set[str]]]] = []
    if alerts_loaded:
        sources.append(
            (
                "alerts_jsonl",
                _extract_source_meta_fields(
                    raw_alerts,
                    is_explanation=False,
                    source_name="alerts_jsonl",
                ),
            )
        )
    if explanations_loaded:
        sources.append(
            (
                "explanations",
                _extract_source_meta_fields(
                    list(explanations_by_composite.values()),
                    is_explanation=True,
                    bundle_ckpt=bundle_prov.checkpoint_provenance,
                    source_name="explanations",
                ),
            )
        )
    if run_metrics_summary is not None:
        m_block = run_metrics_summary.get("metrics")
        m_recs = [dict(m_block)] if isinstance(m_block, Mapping) else []
        sources.append(
            (
                "inference_metrics_json",
                _extract_source_meta_fields(
                    m_recs,
                    is_explanation=False,
                    source_name="inference_metrics_json",
                ),
            )
        )

    warnings: list[CrossArtifactWarning] = []
    unavailable_fields: list[str] = []

    if len(sources) >= 2:
        for field_name in ("checkpoint_sha256", "checkpoint_epoch", "model_architecture"):
            populated: list[tuple[str, set[str]]] = []
            missing: list[str] = []
            for src_name, meta in sources:
                vals = meta[field_name]
                if vals:
                    populated.append((src_name, vals))
                else:
                    missing.append(src_name)

            if len(populated) >= 2:
                first_vals = populated[0][1]
                if any(vals != first_vals for _, vals in populated[1:]) or any(
                    len(vals) > 1 for _, vals in populated
                ):
                    detail_parts = [
                        f"{src_name}={','.join(sorted(vals))}" for src_name, vals in populated
                    ]
                    warnings.append(
                        CrossArtifactWarning(
                            code="metadata_mismatch",
                            severity="warning",
                            title=f"Cross-Artifact Metadata Mismatch ({field_name})",
                            message=(
                                f"Loaded artifacts disagree on {field_name} "
                                f"({'; '.join(detail_parts)}). Valid records from all loaded "
                                f"artifacts remain preserved."
                            ),
                        )
                    )
            if missing:
                unavailable_fields.append(f"{field_name} missing in {', '.join(missing)}")

        if unavailable_fields:
            warnings.append(
                CrossArtifactWarning(
                    code="metadata_unavailable",
                    severity="info",
                    title="Partial Metadata Availability Across Artifacts",
                    message=(
                        "Comparable checkpoint metadata was unavailable in one or more artifacts "
                        f"({'; '.join(unavailable_fields)}); missing metadata is not treated as "
                        "a mismatch."
                    ),
                )
            )

    if alerts_loaded and raw_alerts and explanations_loaded and explanations_by_composite:
        total_alerts = len(raw_alerts)
        total_exps = len(explanations_by_composite)
        overlap = len(matched_exp_composites)
        if overlap == 0:
            warnings.append(
                CrossArtifactWarning(
                    code="zero_overlap",
                    severity="warning",
                    title="Zero Alert-ID Overlap Between Loaded Artifacts",
                    message=(
                        f"Loaded {total_alerts} alert record(s) from alerts JSONL and "
                        f"{total_exps} explanation(s), with 0 matching alert identities. "
                        "All valid records from both files remain loaded for inspection."
                    ),
                )
            )
        elif overlap == total_exps and total_exps < total_alerts:
            warnings.append(
                CrossArtifactWarning(
                    code="expected_subset",
                    severity="info",
                    title="Expected Explanation Subset Coverage",
                    message=(
                        f"Loaded explanations cover {overlap} of {total_alerts} alert record(s) "
                        "(expected subset relationship for selected explanations; not a mismatch)."
                    ),
                )
            )
        elif overlap < total_exps:
            unmatched = total_exps - overlap
            warnings.append(
                CrossArtifactWarning(
                    code="partial_overlap",
                    severity="warning",
                    title="Unmatched Explanation Records Outside Alerts JSONL",
                    message=(
                        f"{overlap} of {total_exps} explanation(s) matched alerts JSONL; "
                        f"{unmatched} extra explanation record(s) retained without dropping data."
                    ),
                )
            )

    warn_codes = {w.code for w in warnings if w.severity == "warning"}
    info_codes = {w.code for w in warnings if w.severity == "info"}
    if len(warn_codes) >= 2:
        status = "mixed_warnings"
    elif "metadata_mismatch" in warn_codes:
        status = "metadata_mismatch"
    elif "zero_overlap" in warn_codes:
        status = "zero_overlap"
    elif "partial_overlap" in warn_codes:
        status = "partial_overlap"
    elif len(sources) <= 1:
        status = "single_or_empty"
    elif "metadata_unavailable" in info_codes:
        status = "metadata_unavailable"
    elif "expected_subset" in info_codes:
        status = "expected_subset"
    else:
        status = "consistent"

    return status, tuple(warnings)


def load_dashboard_store(
    *,
    alerts_jsonl: Path | str | None = None,
    explanations_json: Path | str | None = None,
    explanations_jsonl: Path | str | None = None,
    metrics_json: Path | str | None = None,
    run_dir: Path | str | None = None,
) -> DashboardDataStore:
    """Load and validate read-only artifacts into an indexed ``DashboardDataStore``.

    When zero artifact paths are given (or an existing ``run_dir`` contains no
    supported files yet), returns a valid empty standby store rather than failing.
    Explicit file paths that do not exist, fail validation, or touch the protected
    Test interval ``[1036800, 1296000)`` always fail closed.
    """
    alerts_path = Path(alerts_jsonl) if alerts_jsonl is not None else None
    exp_json_path = Path(explanations_json) if explanations_json is not None else None
    exp_jsonl_path = Path(explanations_jsonl) if explanations_jsonl is not None else None
    metrics_path = Path(metrics_json) if metrics_json is not None else None
    run_dir_path = Path(run_dir) if run_dir is not None else None

    synthetic_demo: SyntheticDemoNotice | None = None
    if run_dir_path is not None:
        alerts_path, exp_json_path, exp_jsonl_path, metrics_path = _discover_run_dir_artifacts(
            run_dir_path,
            alerts_jsonl=alerts_path,
            explanations_json=exp_json_path,
            explanations_jsonl=exp_jsonl_path,
            metrics_json=metrics_path,
        )
        demo_manifest_path = run_dir_path / "SYNTHETIC_DEMO_MANIFEST.json"
        if demo_manifest_path.exists():
            synthetic_demo = _load_synthetic_demo_manifest(demo_manifest_path)

    artifacts: list[ArtifactProvenance] = []
    explanations_by_id: dict[str, dict[str, Any]] = {}
    explanations_by_composite: dict[tuple[str, int], dict[str, Any]] = {}
    exp_counts_by_id: dict[str, int] = defaultdict(int)
    attack_chains: list[dict[str, Any]] = []
    bundle_replay_modes: set[str] = set()
    coverage_states: set[str] = set()
    completeness_statuses: set[str] = set()
    parity_statuses: set[str] = set()
    run_metrics_summary: dict[str, Any] | None = None
    bundle_prov = BundleProvenance(has_bundle=False)

    if metrics_path is not None:
        run_metrics_summary, m_prov = _load_metrics_json(metrics_path)
        artifacts.append(m_prov)

    if exp_json_path is not None:
        exps, chains, bundle_raw, e_prov = _load_explanations_json_bundle(exp_json_path)
        artifacts.append(e_prov)
        attack_chains.extend(chains)
        bundle_rp = bundle_raw.get("replay_provenance")
        if isinstance(bundle_rp, dict):
            if bundle_rp.get("replay_mode"):
                bundle_replay_modes.add(str(bundle_rp["replay_mode"]))
            if bundle_rp.get("coverage_verification_state"):
                coverage_states.add(str(bundle_rp["coverage_verification_state"]))
            if bundle_rp.get("history_completeness_status"):
                completeness_statuses.add(str(bundle_rp["history_completeness_status"]))
        bundle_prov = BundleProvenance(
            has_bundle=True,
            generated_at=(
                str(bundle_raw["generated_at"])
                if bundle_raw.get("generated_at") is not None
                else None
            ),
            alerts_jsonl=(
                str(bundle_raw["alerts_jsonl"])
                if bundle_raw.get("alerts_jsonl") is not None
                else None
            ),
            checkpoint_provenance=(
                dict(bundle_raw["checkpoint_provenance"])
                if isinstance(bundle_raw.get("checkpoint_provenance"), dict)
                else None
            ),
            initial_state_provenance=(
                dict(bundle_raw["initial_state_provenance"])
                if isinstance(bundle_raw.get("initial_state_provenance"), dict)
                else None
            ),
            replay_provenance=dict(bundle_rp) if isinstance(bundle_rp, dict) else None,
            bundle_explanation_count=len(exps),
            bundle_chain_count=len(chains),
        )
        for exp in exps:
            ev_id = str(exp["event"]["event_id"])
            seq = int(exp["event"].get("stream_seq", 0))
            explanations_by_composite[(ev_id, seq)] = exp
            explanations_by_id.setdefault(ev_id, exp)

    if exp_jsonl_path is not None:
        exps_l, el_prov = _load_explanations_jsonl(exp_jsonl_path)
        artifacts.append(el_prov)
        for exp in exps_l:
            ev_id = str(exp["event"]["event_id"])
            seq = int(exp["event"].get("stream_seq", 0))
            explanations_by_composite.setdefault((ev_id, seq), exp)
            explanations_by_id.setdefault(ev_id, exp)

    for (ev_id, _seq), exp in explanations_by_composite.items():
        exp_counts_by_id[ev_id] += 1
        rp = exp["replay_provenance"]
        if rp.get("replay_mode"):
            bundle_replay_modes.add(str(rp["replay_mode"]))
        if rp.get("coverage_verification_state"):
            coverage_states.add(str(rp["coverage_verification_state"]))
        if rp.get("history_completeness_status"):
            completeness_statuses.add(str(rp["history_completeness_status"]))
        mp = exp["model_prediction"]
        if mp.get("recomputed_score_parity_status"):
            parity_statuses.add(str(mp["recomputed_score_parity_status"]))

    normalized_alerts: list[DashboardAlert] = []
    raw_alerts: list[dict[str, Any]] = []
    seen_composites: set[tuple[str, int]] = set()
    matched_exp_composites: set[tuple[str, int]] = set()
    if alerts_path is not None:
        _require_file(alerts_path, "--alerts-jsonl")
        raw_alerts = _read_alerts_via_cli_validator(alerts_path)
        artifacts.append(
            ArtifactProvenance(
                artifact_type="alerts_jsonl",
                path=str(alerts_path),
                sha256=compute_file_sha256(alerts_path),
                size_bytes=alerts_path.stat().st_size,
                record_count=len(raw_alerts),
            )
        )
        raw_counts_by_id: dict[str, int] = defaultdict(int)
        for rec in raw_alerts:
            raw_counts_by_id[str(rec["event_id"])] += 1

        for rec in raw_alerts:
            ev_id = str(rec["event_id"])
            seq = int(rec.get("stream_seq", 0))
            seen_composites.add((ev_id, seq))
            exp_match = explanations_by_composite.get((ev_id, seq))
            if exp_match is not None:
                matched_exp_composites.add((ev_id, seq))
            elif (
                raw_counts_by_id[ev_id] == 1
                and exp_counts_by_id.get(ev_id, 0) == 1
            ):
                exp_match = explanations_by_id.get(ev_id)
                if exp_match is not None:
                    matched_key = (ev_id, int(exp_match["event"].get("stream_seq", 0)))
                    seen_composites.add(matched_key)
                    matched_exp_composites.add(matched_key)
            normalized_alerts.append(
                _normalize_alert_from_jsonl_record(rec, explanation=exp_match)
            )

    for (ev_id, seq), exp in explanations_by_composite.items():
        if (ev_id, seq) not in seen_composites:
            normalized_alerts.append(_normalize_alert_from_explanation(exp))

    is_empty = len(normalized_alerts) == 0
    has_explanations = len(explanations_by_composite) > 0
    if is_empty:
        mode = "empty_state"
    elif alerts_path is not None and has_explanations:
        mode = "hybrid"
    elif has_explanations:
        mode = "explanations"
    else:
        mode = "alerts_only"

    consistency_status, consistency_warnings = _analyze_cross_artifact_consistency(
        alerts_loaded=(alerts_path is not None),
        raw_alerts=raw_alerts,
        explanations_loaded=(exp_json_path is not None or exp_jsonl_path is not None),
        explanations_by_composite=explanations_by_composite,
        matched_exp_composites=matched_exp_composites,
        bundle_prov=bundle_prov,
        run_metrics_summary=run_metrics_summary,
    )

    ordered_cov_states = tuple(s for s in COVERAGE_STATES if s in coverage_states) + tuple(
        sorted(s for s in coverage_states if s not in COVERAGE_STATES)
    )
    coverage_badge = _derive_coverage_badge(
        is_empty=is_empty,
        has_explanations=has_explanations,
        coverage_states=ordered_cov_states,
    )
    ckpt_hashes = tuple(
        sorted({a.checkpoint_sha256 for a in normalized_alerts if a.checkpoint_sha256})
    )
    parity_note = (
        "Phase 7.1 InferenceAlert JSONL omits original batch sampling context; "
        "original inference-score parity remains 'not_verified'."
    )

    provenance = CoverageProvenanceSummary(
        mode=mode,
        is_empty=is_empty,
        coverage_badge=coverage_badge,
        coverage_states_present=ordered_cov_states,
        history_completeness_statuses=tuple(sorted(completeness_statuses)),
        replay_modes=tuple(sorted(bundle_replay_modes)),
        checkpoint_sha256s=ckpt_hashes,
        recomputed_score_parity_statuses=tuple(sorted(parity_statuses)),
        recomputed_score_parity_note=parity_note,
        labels_used=False,
        test_partition_protected=True,
        run_metrics_summary=run_metrics_summary,
        artifacts=tuple(artifacts),
        notices=_collect_notices(
            is_empty=is_empty,
            has_explanations=has_explanations,
            coverage_badge=coverage_badge,
            run_dir=run_dir_path,
        ),
        consistency_status=consistency_status,
        consistency_warnings=consistency_warnings,
        synthetic_demo=synthetic_demo,
    )

    return DashboardDataStore(
        alerts=normalized_alerts,
        provenance=provenance,
        explanations_by_id=explanations_by_id,
        attack_chains=attack_chains,
        bundle_provenance=bundle_prov,
        explanations_by_composite=explanations_by_composite,
    )


def iter_unique_values(items: Iterable[str]) -> tuple[str, ...]:
    """Return sorted deduplicated strings."""
    return tuple(sorted(set(items)))
