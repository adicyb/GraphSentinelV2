"""End-to-end causal alert explanation coordinator for Phase 7.3.

Coordinates:
1. Validation and deterministic selection of alerts (including strict Test-partition exclusion).
2. Timestamp-atomic single-pass graph state replay up to strictly ``< t_alert`` for each alert
   (flushing all selected alerts sharing timestamp ``t`` against the identical pre-update ``G_<t``
   before any telemetry at ``t`` is staged or committed).
3. ``CausalSubgraphExtractor`` (read-only pre-alert context + bounded 1/2-hop neighborhood).
4. ``GATAttentionExtractor`` (score-invariant GATv2 attention + explicit original parity status).
5. Conservative MITRE ATT&CK candidate mapping (low-confidence T1078/T1021 + unsupported list).
6. ``AttackChainReconstructor`` (correlative-only chronological chains).
7. Atomic JSON, JSONL, and analyst-readable text export.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.attack_chain.reconstructor import AttackChain, AttackChainReconstructor
from graphsentinel.detection.inference import (
    DEFAULT_ALERT_BUDGETS_PER_DAY,
    CheckpointPredictor,
    InferenceAlert,
    TemporalInferenceEngine,
)
from graphsentinel.explainability.attention import (
    AttentionEvidence,
    GATAttentionExtractor,
    ModelPredictionVerification,
)
from graphsentinel.explainability.mitre_mapping import MitreMappingResult, map_alert_to_mitre
from graphsentinel.explainability.subgraph_extractor import (
    CausalSubgraphEvidence,
    CausalSubgraphExtractor,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.ingestion.base import ValidationReport
from graphsentinel.ingestion.lanl.auth import iter_auth
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    _validate_manifest_and_split,
    resolve_vectorized_slice_entities,
)
from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME, TRAIN_END_TIME
from graphsentinel.utils.provenance import compute_file_sha256, utc_now_iso, write_json_atomic

EXPLANATION_SCHEMA_VERSION = "7.3.0"


def _normalize_alert_dict(alert: Mapping[str, Any] | InferenceAlert) -> dict[str, Any]:
    """Normalize an alert record or ``InferenceAlert`` dataclass into a validated dict."""
    if is_dataclass(alert) and not isinstance(alert, type):
        rec = asdict(alert)
        if hasattr(rec.get("split"), "value"):
            rec["split"] = rec["split"].value
    elif isinstance(alert, Mapping):
        rec = dict(alert)
    else:
        raise TypeError(f"Expected Mapping or InferenceAlert, got {type(alert).__name__}.")

    required = (
        "time",
        "day_index",
        "src_user",
        "src_computer",
        "dst_computer",
        "event_id",
        "compatibility_score",
        "anomaly_score",
    )
    missing = [field for field in required if field not in rec]
    if missing:
        raise ValueError(f"Alert record missing required fields: {missing}.")

    t_val = int(rec["time"])
    if TEST_START_TIME <= t_val < TEST_END_TIME:
        raise ValueError(
            f"Test partition protection triggered: alert time={t_val} falls inside "
            f"[{TEST_START_TIME}, {TEST_END_TIME})."
        )
    rec["time"] = t_val
    rec["day_index"] = int(rec["day_index"])
    rec["compatibility_score"] = float(rec["compatibility_score"])
    rec["anomaly_score"] = float(rec["anomaly_score"])
    rec.setdefault("dst_user", rec["src_user"])
    rec.setdefault("auth_type", "?")
    rec.setdefault("logon_type", "?")
    rec.setdefault("orientation", "LogOn")
    rec.setdefault("result", "Success")
    rec.setdefault("modality_mask", [1, 1, 1])
    rec.setdefault("stream_seq", 0)
    rec.setdefault("rank", 1)
    rec.setdefault("in_budgets", [])
    return rec


def _deterministic_alert_order_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        int(rec["time"]),
        str(rec["src_user"]),
        str(rec["src_computer"]),
        str(rec["dst_computer"]),
        str(rec["event_id"]),
        int(rec.get("stream_seq", 0)),
    )


def _rank_selection_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(rec["anomaly_score"]),
        int(rec["time"]),
        str(rec["src_user"]),
        str(rec["src_computer"]),
        str(rec["dst_computer"]),
        str(rec["event_id"]),
        int(rec.get("stream_seq", 0)),
    )


def _validate_non_test_window(min_time: int | None, max_time: int | None, context: str) -> None:
    lo = 0 if min_time is None else int(min_time)
    hi = TEST_START_TIME if max_time is None else int(max_time)
    if lo < 0:
        raise ValueError(f"{context}: min_time must be non-negative, got {lo}.")
    if hi < lo:
        raise ValueError(f"{context}: max_time={hi} < min_time={lo}.")
    if (lo < TEST_END_TIME and hi > TEST_START_TIME) or (TEST_START_TIME <= lo < TEST_END_TIME):
        raise ValueError(
            f"Test partition protection triggered in {context}: interval [{lo}, {hi}) "
            f"overlaps protected D4 Test interval [{TEST_START_TIME}, {TEST_END_TIME})."
        )


def _guard_replay_raw_records(
    source: Iterable[Any],
    *,
    upper_bound: int | None,
) -> Iterator[Any]:
    """Enforce chronological order and Test-interval exclusion on raw replay telemetry."""
    prev_t: int | None = None
    for rec in source:
        t_rec = int(rec.time)
        if prev_t is not None and t_rec < prev_t:
            raise ValueError(
                f"Chronological replay input violated at t={t_rec} < prev_t={prev_t}."
            )
        if upper_bound is not None and t_rec >= upper_bound:
            return
        if TEST_START_TIME <= t_rec < TEST_END_TIME:
            raise ValueError(
                f"Test partition protection triggered: replay stream reached record at "
                f"t={t_rec} inside [{TEST_START_TIME}, {TEST_END_TIME})."
            )
        prev_t = t_rec
        yield rec


def _atomic_write_text(output_path: Path, lines: Iterable[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class InitialStateProvenance:
    """Provenance record for optional starting ``TemporalGraphTracker`` state."""

    provided: bool
    source_path: str | None = None
    sha256: str | None = None
    schema_version: str | None = None
    last_committed_time: float | None = None
    compact_mode: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provided": self.provided,
            "source_path": self.source_path,
            "sha256": self.sha256,
            "schema_version": self.schema_version,
            "last_committed_time": self.last_committed_time,
            "compact_mode": self.compact_mode,
        }


@dataclass(frozen=True)
class ReplayProvenance:
    """Provenance and historical coverage summary for graph state reconstruction."""

    replay_mode: str
    source_path: str | None
    selected_partition: str | None
    replay_start_time: int | None
    replay_end_time: int | None
    last_committed_timestamp: float | None
    events_committed: int
    history_completeness_status: str
    coverage_verification_state: str = "coverage_incomplete"
    initial_state_last_committed_time: float | None = None
    required_coverage_start: int | None = None
    effective_replay_coverage_start: int | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "replay_mode": self.replay_mode,
            "source_path": self.source_path,
            "selected_partition": self.selected_partition,
            "replay_start_time": self.replay_start_time,
            "replay_end_time": self.replay_end_time,
            "last_committed_timestamp": self.last_committed_timestamp,
            "events_committed": self.events_committed,
            "history_completeness_status": self.history_completeness_status,
            "coverage_verification_state": self.coverage_verification_state,
            "initial_state_last_committed_time": self.initial_state_last_committed_time,
            "required_coverage_start": self.required_coverage_start,
            "effective_replay_coverage_start": self.effective_replay_coverage_start,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class EventExplanation:
    """Complete structured explanation payload for one scored authentication alert."""

    schema_version: str
    event: dict[str, Any]
    model_prediction: ModelPredictionVerification
    causal_graph_context: CausalSubgraphEvidence
    attention_evidence: AttentionEvidence
    mitre_attack_candidates: MitreMappingResult
    replay_provenance: ReplayProvenance
    attack_chain_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event": dict(self.event),
            "model_prediction": self.model_prediction.to_dict(),
            "causal_graph_context": self.causal_graph_context.to_dict(),
            "attention_evidence": self.attention_evidence.to_dict(),
            "mitre_attack_candidates": self.mitre_attack_candidates.to_dict(),
            "replay_provenance": self.replay_provenance.to_dict(),
            "attack_chain_id": self.attack_chain_id,
        }


@dataclass(frozen=True)
class ExplanationBundle:
    """Structured explanation bundle containing event explanations and correlative chains."""

    schema_version: str
    generated_at: str
    alerts_jsonl: str | None
    checkpoint_provenance: dict[str, Any] | None
    initial_state_provenance: InitialStateProvenance
    replay_provenance: ReplayProvenance
    explanations: tuple[EventExplanation, ...]
    attack_chains: tuple[AttackChain, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "alerts_jsonl": self.alerts_jsonl,
            "checkpoint_provenance": (
                dict(self.checkpoint_provenance)
                if self.checkpoint_provenance is not None
                else None
            ),
            "initial_state_provenance": self.initial_state_provenance.to_dict(),
            "replay_provenance": self.replay_provenance.to_dict(),
            "explanation_count": len(self.explanations),
            "attack_chain_count": len(self.attack_chains),
            "explanations": [exp.to_dict() for exp in self.explanations],
            "attack_chains": [ch.to_dict() for ch in self.attack_chains],
        }

    def export_json(self, output_path: str | Path) -> Path:
        """Atomically export full explanation bundle as deterministic formatted JSON."""
        target = Path(output_path)
        write_json_atomic(target, self.to_dict())
        return target

    def export_jsonl(self, output_path: str | Path) -> Path:
        """Atomically export one JSON object per explained alert as JSONL."""
        target = Path(output_path)
        _atomic_write_text(
            target,
            (
                json.dumps(exp.to_dict(), sort_keys=False) + "\n"
                for exp in self.explanations
            ),
        )
        return target

    def format_text(self) -> str:
        """Render a concise analyst-readable text summary distinguishing facts vs hypotheses."""
        lines: list[str] = [
            f"GraphSentinel Explanations (schema v{self.schema_version})",
            f"Generated at: {self.generated_at}",
            f"Explained alerts: {len(self.explanations)} | "
            f"Correlative chains: {len(self.attack_chains)}",
            f"Replay completeness: {self.replay_provenance.history_completeness_status} "
            f"[{self.replay_provenance.coverage_verification_state}] "
            f"(mode={self.replay_provenance.replay_mode}, "
            f"committed={self.replay_provenance.events_committed})",
            "",
        ]
        for exp in self.explanations:
            ev = exp.event
            mp = exp.model_prediction
            ctx = exp.causal_graph_context
            att = exp.attention_evidence
            lines.append(
                f"=== Alert {ev['event_id']} | t={ev['time']} (day {ev['day_index']}) ==="
            )
            lines.append(
                f"  Route: {ev['src_user']} @ {ev['src_computer']} -> {ev['dst_computer']} "
                f"({ev['orientation']}, {ev['logon_type']}, {ev['auth_type']}, {ev['result']})"
            )
            lines.append(
                f"  Score: anomaly={mp.original_anomaly_score:.6f}, "
                f"compat={mp.original_compatibility_score:.6f}, "
                f"rank={ev['rank']}, arch={mp.model_architecture}"
            )
            lines.append(
                f"  Score parity: {mp.recomputed_score_parity_status} "
                f"(verified={mp.recomputed_score_verified})"
            )
            lines.append(
                f"  Causal graph G_<{ev['time']}: available={ctx.available}, "
                f"status={ctx.status}, edges={len(ctx.edges)} "
                f"(total_candidates={ctx.total_candidate_edges}, truncated={ctx.truncated})"
            )
            if ctx.available:
                r1 = ctx.tripartite_edge_history.get("R1_user_to_dst", {})
                r2 = ctx.tripartite_edge_history.get("R2_user_to_src", {})
                r3 = ctx.tripartite_edge_history.get("R3_src_to_dst", {})
                lines.append(
                    f"  Tripartite history (<t): R1_cnt={r1.get('count', 0)}, "
                    f"R2_cnt={r2.get('count', 0)}, R3_cnt={r3.get('count', 0)}"
                )
            lines.append(
                f"  Attention: available={att.available}, status={att.status}, "
                f"score_invariance_verified={att.score_invariance_verified}"
            )
            cands = exp.mitre_attack_candidates.candidate_techniques
            if cands:
                cand_summary = ", ".join(
                    f"{c.technique_id} ({c.status}, {c.confidence})" for c in cands
                )
                lines.append(f"  ATT&CK hypotheses (unconfirmed): {cand_summary}")
            else:
                lines.append("  ATT&CK hypotheses: none supported by observed telemetry")
            if exp.attack_chain_id is not None:
                lines.append(
                    f"  Attack chain membership: {exp.attack_chain_id} "
                    "(correlative_candidate_only, NOT confirmed lateral movement)"
                )
            lines.append("")

        if self.attack_chains:
            lines.append("=== Correlative Attack-Chain Candidates (Unconfirmed) ===")
            for ch in self.attack_chains:
                lines.append(
                    f"  {ch.chain_id}: events={len(ch.event_ids)} "
                    f"[{ch.start_time}, {ch.end_time}] "
                    f"status={ch.confirmation_status} "
                    f"confirmed_lm={ch.is_confirmed_lateral_movement} "
                    f"users={list(ch.unique_users)} hosts={list(ch.unique_hosts)}"
                )
        return "\n".join(lines).rstrip() + "\n"


class AlertExplainer:
    """Coordinate strictly causal, label-free explanations for InferenceAlert records."""

    def __init__(
        self,
        *,
        predictor: CheckpointPredictor | None = None,
        seed: int | None = None,
    ) -> None:
        self.predictor = predictor
        self.seed = seed

    @staticmethod
    def select_alerts(
        alerts: Sequence[Mapping[str, Any] | InferenceAlert],
        *,
        event_id: str | None = None,
        day: int | None = None,
        k: int | None = None,
        top: int | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize and deterministically filter alerts while preserving Test isolation."""
        normalized = [_normalize_alert_dict(a) for a in alerts]
        if k is not None and int(k) not in DEFAULT_ALERT_BUDGETS_PER_DAY:
            raise ValueError(
                f"k must be one of {DEFAULT_ALERT_BUDGETS_PER_DAY}, got {k}."
            )
        if top is not None and int(top) < 1:
            raise ValueError(f"top must be >= 1, got {top}.")

        selected = normalized
        if event_id is not None:
            selected = [rec for rec in selected if str(rec["event_id"]) == str(event_id)]
            if not selected:
                raise ValueError(f"Requested event_id={event_id!r} not found in alerts input.")
        if day is not None:
            day_i = int(day)
            selected = [rec for rec in selected if int(rec["day_index"]) == day_i]
        if k is not None:
            k_i = int(k)
            selected = [rec for rec in selected if int(rec["rank"]) <= k_i]
        if top is not None:
            selected = sorted(selected, key=_rank_selection_key)[: int(top)]

        return sorted(selected, key=_deterministic_alert_order_key)

    @staticmethod
    def _inspect_initial_state(
        initial_graph_state: str | Path | dict[str, Any] | TemporalGraphTracker | None,
    ) -> tuple[TemporalGraphTracker | None, InitialStateProvenance]:
        if initial_graph_state is None:
            return None, InitialStateProvenance(provided=False)

        source_path: str | None = None
        sha256: str | None = None
        schema_version: str | None = None

        if isinstance(initial_graph_state, (str, Path)):
            p = Path(initial_graph_state)
            source_path = str(p)
            if p.exists():
                sha256 = compute_file_sha256(p)
        elif isinstance(initial_graph_state, dict):
            schema_version = (
                str(initial_graph_state["schema_version"])
                if "schema_version" in initial_graph_state
                else None
            )

        tracker = TemporalInferenceEngine.restore_tracker(initial_graph_state=initial_graph_state)
        return tracker, InitialStateProvenance(
            provided=True,
            source_path=source_path,
            sha256=sha256,
            schema_version=schema_version,
            last_committed_time=(
                float(tracker.last_committed_time)
                if tracker.last_committed_time >= 0.0
                else None
            ),
            compact_mode=bool(tracker.compact_mode),
        )

    @staticmethod
    def _has_verified_binary_manifest(replay_source: Any) -> bool:
        """Verify complete, checksum-validated D4 partition manifest coverage."""
        if not isinstance(replay_source, BinaryEventBatchIterator):
            return False
        if (
            replay_source.start_row != 0
            or replay_source.end_row != replay_source.num_events
            or replay_source.max_events is not None
        ):
            return False
        split_meta, _ = _validate_manifest_and_split(
            replay_source.manifest,
            replay_source.split,
            replay_source.shard_path,
            verify_checksum=True,
        )
        return (
            replay_source.min_time == split_meta.get("min_time")
            and replay_source.max_time == split_meta.get("max_time")
        )

    @staticmethod
    def _replay_completeness_for_alert(
        *,
        t_alert: int,
        tracker: TemporalGraphTracker | None,
        initial_prov: InitialStateProvenance,
        has_replay_stream: bool,
        selected_partition: str | None,
        replay_start_time: int | None,
        min_time_arg: int | None,
        max_time_arg: int | None,
        source_coverage_start: int | None,
        source_coverage_end: int | None,
        source_has_verified_manifest: bool,
        events_committed: int,
        stream_yielded_any: bool,
    ) -> tuple[str, str, str, list[str], int | None, int | None]:
        notes: list[str] = []
        init_last = initial_prov.last_committed_time
        if tracker is None:
            return (
                "alerts_only",
                "coverage_incomplete",
                "unavailable_alerts_only",
                ["Alert JSONL-only mode: no initial graph state or replay stream provided."],
                None,
                None,
            )

        required_start: int = (
            int(init_last) + 1
            if (initial_prov.provided and init_last is not None and init_last >= 0.0)
            else 0
        )

        if (
            tracker.compact_mode
            and init_last is not None
            and init_last >= float(t_alert)
        ):
            notes.append(
                f"Initial compact tracker last_committed_time={init_last} >= alert_time={t_alert}; "
                "retroactive G_<t cannot be isolated safely without pre-alert replay."
            )
            return (
                "initial_state_only",
                "coverage_incomplete",
                "unavailable_post_alert_compact_state",
                notes,
                required_start,
                None,
            )

        if not has_replay_stream:
            if init_last is None or init_last < 0.0:
                notes.append("Supplied initial tracker has zero committed history.")
                return (
                    "initial_state_only",
                    "coverage_incomplete",
                    "incomplete_empty_initial_state",
                    notes,
                    required_start,
                    None,
                )
            notes.append(
                "Snapshot mode without replay: events strictly between "
                f"last_committed_time={init_last} and t_alert={t_alert} (if any) are unobserved."
            )
            return (
                "initial_state_only",
                "coverage_incomplete",
                "partial_snapshot_without_replay",
                notes,
                required_start,
                None,
            )

        mode = "initial_state_plus_replay" if initial_prov.provided else "bounded_stream_replay"
        user_min = int(min_time_arg) if min_time_arg is not None else 0

        if source_coverage_start is not None:
            eff_cov_start: int | None = max(int(source_coverage_start), user_min)
        elif replay_start_time is not None:
            eff_cov_start = max(int(replay_start_time), user_min)
        else:
            eff_cov_start = None

        if max_time_arg is not None and int(max_time_arg) < t_alert:
            notes.append(
                f"Replay stopped early at max_time={max_time_arg} < alert_time={t_alert}."
            )
            return (
                mode,
                "coverage_incomplete",
                "incomplete_partial_history_window",
                notes,
                required_start,
                eff_cov_start,
            )

        if source_coverage_end is not None and int(source_coverage_end) < t_alert:
            notes.append(
                f"Verified replay partition ends at {source_coverage_end} < alert_time={t_alert}."
            )
            return (
                mode,
                "coverage_incomplete",
                "incomplete_replay_coverage_gap",
                notes,
                required_start,
                eff_cov_start,
            )

        if (
            (not initial_prov.provided or init_last is None or init_last < 0.0)
            and (
                selected_partition in ("val", "validation")
                or (eff_cov_start is not None and eff_cov_start >= TRAIN_END_TIME)
            )
        ):
            notes.append(
                "Replay started at or after Validation boundary without "
                "pre-Validation Train initial state."
            )
            return (
                mode,
                "coverage_incomplete",
                "incomplete_missing_prior_partition_history",
                notes,
                required_start,
                eff_cov_start,
            )

        if min_time_arg is not None and int(min_time_arg) > required_start:
            notes.append(
                f"Replay started at min_time={min_time_arg} > required_coverage_start="
                f"{required_start}."
            )
            status_tag = (
                "incomplete_replay_coverage_gap"
                if (initial_prov.provided and init_last is not None and init_last >= 0.0)
                else "incomplete_partial_history_window"
            )
            return (
                mode,
                "coverage_incomplete",
                status_tag,
                notes,
                required_start,
                eff_cov_start,
            )

        if eff_cov_start is None:
            notes.append("Replay observed zero telemetry events without manifest coverage proof.")
            return (
                mode,
                "coverage_incomplete",
                "incomplete_no_prior_events_observed",
                notes,
                required_start,
                None,
            )

        if eff_cov_start > required_start:
            if initial_prov.provided and init_last is not None and init_last >= 0.0:
                notes.append(
                    f"Uncovered history gap [{required_start}, {eff_cov_start}) between "
                    f"initial_state last_committed_time={init_last} and effective replay start "
                    f"{eff_cov_start}; no evidence establishes this gap is empty."
                )
                return (
                    mode,
                    "coverage_incomplete",
                    "incomplete_replay_coverage_gap",
                    notes,
                    required_start,
                    eff_cov_start,
                )
            notes.append(
                f"Replay without initial state begins at t={eff_cov_start} > 0 without "
                f"full-prefix coverage provenance; [0, {eff_cov_start}) may contain unobserved "
                "telemetry."
            )
            return (
                mode,
                "coverage_incomplete",
                "incomplete_unverified_prefix_gap",
                notes,
                required_start,
                eff_cov_start,
            )

        if (
            events_committed == 0
            and (init_last is None or init_last < 0.0)
            and not stream_yielded_any
            and not source_has_verified_manifest
        ):
            notes.append(
                "Neither initial state nor replay committed any events strictly prior to alert."
            )
            return (
                mode,
                "coverage_incomplete",
                "incomplete_empty_initial_state",
                notes,
                required_start,
                eff_cov_start,
            )

        # No gap was observed, but verified complete coverage requires a trusted full-prefix
        # manifest (not an unverified raw iterable or an unmanifested initial graph snapshot).
        if source_has_verified_manifest and not initial_prov.provided:
            return (
                mode,
                "coverage_verified",
                "complete_up_to_alert_boundary",
                notes,
                required_start,
                eff_cov_start,
            )

        if source_has_verified_manifest and initial_prov.provided:
            notes.append(
                "Replay shard manifest verified from required_coverage_start, but pre-watermark "
                "history relies on supplied initial_graph_state without a source manifest; "
                "overall coverage is assumed rather than verified."
            )
        else:
            notes.append(
                "Stream begins at required_coverage_start with no observed gap, but lacks a "
                "trusted complete-source manifest; source completeness is assumed rather than "
                "verified."
            )
        return (
            mode,
            "coverage_assumed",
            "assumed_complete_unverified_source",
            notes,
            required_start,
            eff_cov_start,
        )

    def _explain_single_alert(
        self,
        *,
        alert: dict[str, Any],
        tracker: TemporalGraphTracker | None,
        initial_prov: InitialStateProvenance,
        has_replay_stream: bool,
        replay_source_path: str | None,
        selected_partition: str | None,
        replay_start_time: int | None,
        replay_end_time: int | None,
        min_time_arg: int | None,
        max_time_arg: int | None,
        source_coverage_start: int | None,
        source_coverage_end: int | None,
        source_has_verified_manifest: bool,
        events_committed: int,
        stream_yielded_any: bool,
        replay_mode_name: str,
        max_hops: int,
        history_window_seconds: int | None,
        max_subgraph_edges: int,
        layer_idx: int,
        max_attention_edges_per_relation: int,
        exact_sampling_context: bool,
    ) -> EventExplanation:
        t_int = int(alert["time"])
        mode_tag, cov_state, completeness_status, notes, req_start, eff_cov_start = (
            self._replay_completeness_for_alert(
                t_alert=t_int,
                tracker=tracker,
                initial_prov=initial_prov,
                has_replay_stream=has_replay_stream,
                selected_partition=selected_partition,
                replay_start_time=replay_start_time,
                min_time_arg=min_time_arg,
                max_time_arg=max_time_arg,
                source_coverage_start=source_coverage_start,
                source_coverage_end=source_coverage_end,
                source_has_verified_manifest=source_has_verified_manifest,
                events_committed=events_committed,
                stream_yielded_any=stream_yielded_any,
            )
        )

        causal_ctx = CausalSubgraphExtractor.extract(
            tracker=tracker,
            alert=alert,
            max_hops=max_hops,
            history_window_seconds=history_window_seconds,
            max_edges=max_subgraph_edges,
            reconstruction_mode=mode_tag,
            completeness_status=completeness_status,
        )
        attn_ev, pred_ver = GATAttentionExtractor.extract(
            predictor=self.predictor,
            tracker=tracker,
            alert=alert,
            layer_idx=layer_idx,
            max_edges_per_relation=max_attention_edges_per_relation,
            seed=self.seed,
            exact_sampling_context=exact_sampling_context,
            subgraph_pre_alert_available=causal_ctx.available,
        )
        mitre_res = map_alert_to_mitre(alert=alert, graph_context=causal_ctx)

        ev_replay_prov = ReplayProvenance(
            replay_mode=replay_mode_name,
            source_path=replay_source_path,
            selected_partition=selected_partition,
            replay_start_time=replay_start_time,
            replay_end_time=replay_end_time,
            last_committed_timestamp=(
                float(tracker.last_committed_time)
                if tracker is not None and tracker.last_committed_time >= 0.0
                else None
            ),
            events_committed=events_committed,
            history_completeness_status=completeness_status,
            coverage_verification_state=cov_state,
            initial_state_last_committed_time=initial_prov.last_committed_time,
            required_coverage_start=req_start,
            effective_replay_coverage_start=eff_cov_start,
            notes=tuple(notes),
        )
        event_payload = {
            "event_id": str(alert["event_id"]),
            "time": t_int,
            "day_index": int(alert["day_index"]),
            "split": str(alert.get("split", "unknown")),
            "src_user": str(alert["src_user"]),
            "dst_user": str(alert.get("dst_user", alert["src_user"])),
            "src_computer": str(alert["src_computer"]),
            "dst_computer": str(alert["dst_computer"]),
            "auth_type": str(alert.get("auth_type", "?")),
            "logon_type": str(alert.get("logon_type", "?")),
            "orientation": str(alert.get("orientation", "LogOn")),
            "result": str(alert.get("result", "Success")),
            "modality_mask": list(alert.get("modality_mask", [1, 1, 1])),
            "rank": int(alert["rank"]),
            "in_budgets": [int(b) for b in alert.get("in_budgets", [])],
            "stream_seq": int(alert.get("stream_seq", 0)),
            "line_no": alert.get("line_no"),
            "cold_start_flags": {
                "is_cold_start_user": bool(alert.get("is_cold_start_user", False)),
                "is_cold_start_src_host": bool(alert.get("is_cold_start_src_host", False)),
                "is_cold_start_dst_host": bool(alert.get("is_cold_start_dst_host", False)),
            },
        }
        return EventExplanation(
            schema_version=EXPLANATION_SCHEMA_VERSION,
            event=event_payload,
            model_prediction=pred_ver,
            causal_graph_context=causal_ctx,
            attention_evidence=attn_ev,
            mitre_attack_candidates=mitre_res,
            replay_provenance=ev_replay_prov,
            attack_chain_id=None,
        )

    def explain(
        self,
        alerts: Sequence[Mapping[str, Any] | InferenceAlert],
        *,
        alerts_jsonl_path: str | Path | None = None,
        initial_graph_state: str | Path | dict[str, Any] | TemporalGraphTracker | None = None,
        replay_source: str | Path | Iterable[Any] | BinaryEventBatchIterator | None = None,
        replay_min_time: int | None = None,
        replay_max_time: int | None = None,
        replay_batch_size: int = 128,
        event_id: str | None = None,
        day: int | None = None,
        k: int | None = None,
        top: int | None = None,
        history_window_seconds: int | None = None,
        max_hops: int = 1,
        max_subgraph_edges: int = 50,
        layer_idx: int = 1,
        max_attention_edges_per_relation: int = 10,
        exact_sampling_context: bool = False,
        chain_window_seconds: int = 3600,
        min_chain_len: int = 2,
    ) -> ExplanationBundle:
        """Generate timestamp-atomic explanations and correlative chains for selected alerts."""
        selected = self.select_alerts(
            alerts,
            event_id=event_id,
            day=day,
            k=k,
            top=top,
        )
        tracker, initial_prov = self._inspect_initial_state(initial_graph_state)
        has_replay = replay_source is not None

        replay_source_path: str | None = None
        selected_partition: str | None = None
        source_coverage_start: int | None = None
        source_coverage_end: int | None = None
        source_has_verified_manifest = False
        replay_mode_name = "alerts_only"
        if tracker is not None and not has_replay:
            replay_mode_name = "initial_state_only"
        elif has_replay:
            if isinstance(replay_source, BinaryEventBatchIterator):
                replay_mode_name = (
                    "initial_state_plus_binary_replay"
                    if initial_prov.provided
                    else "binary_cache_replay"
                )
                replay_source_path = str(replay_source.cache_dir)
                selected_partition = str(replay_source.split)
                source_coverage_start = int(replay_source.min_time)
                source_coverage_end = int(replay_source.max_time)
                source_has_verified_manifest = self._has_verified_binary_manifest(replay_source)
            else:
                replay_mode_name = (
                    "initial_state_plus_raw_replay"
                    if initial_prov.provided
                    else "raw_stream_replay"
                )
                if isinstance(replay_source, (str, Path)):
                    replay_source_path = str(replay_source)

        checkpoint_prov: dict[str, Any] | None = None
        if self.predictor is not None:
            checkpoint_prov = {
                "model_name": self.predictor.model_name,
                "model_architecture": self.predictor.model_architecture,
                "checkpoint_path": str(self.predictor.checkpoint_path),
                "checkpoint_sha256": self.predictor.checkpoint_sha256,
                "checkpoint_schema_version": self.predictor.checkpoint.schema_version,
                "checkpoint_epoch": int(self.predictor.checkpoint.epoch),
                "device": str(self.predictor.device),
            }

        if not selected:
            bundle_prov = ReplayProvenance(
                replay_mode=replay_mode_name,
                source_path=replay_source_path,
                selected_partition=selected_partition,
                replay_start_time=replay_min_time,
                replay_end_time=None,
                last_committed_timestamp=initial_prov.last_committed_time,
                events_committed=0,
                history_completeness_status=(
                    "unavailable_alerts_only"
                    if tracker is None and not has_replay
                    else "no_alerts_selected"
                ),
                coverage_verification_state="coverage_incomplete",
                initial_state_last_committed_time=initial_prov.last_committed_time,
                notes=("No alerts matched the selection filter.",),
            )
            return ExplanationBundle(
                schema_version=EXPLANATION_SCHEMA_VERSION,
                generated_at=utc_now_iso(),
                alerts_jsonl=str(alerts_jsonl_path) if alerts_jsonl_path is not None else None,
                checkpoint_provenance=checkpoint_prov,
                initial_state_provenance=initial_prov,
                replay_provenance=bundle_prov,
                explanations=(),
                attack_chains=(),
            )

        if has_replay and tracker is None:
            tracker = TemporalGraphTracker(compact_mode=True)

        alerts_by_time: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for rec in selected:
            alerts_by_time[int(rec["time"])].append(rec)
        sorted_target_times = sorted(alerts_by_time.keys())
        max_target_time = sorted_target_times[-1]

        effective_replay_max = (
            max_target_time
            if replay_max_time is None
            else min(int(replay_max_time), max_target_time)
        )
        effective_replay_min = 0 if replay_min_time is None else int(replay_min_time)
        if has_replay:
            _validate_non_test_window(effective_replay_min, effective_replay_max, "explain replay")

        explanations_by_idx: dict[int, EventExplanation] = {}
        alert_index_by_key = {
            (str(rec["event_id"]), int(rec["time"]), int(rec.get("stream_seq", 0))): idx
            for idx, rec in enumerate(selected)
        }

        first_replay_ts: int | None = None
        last_replay_ts: int | None = None
        events_committed = 0
        stream_yielded_any = False
        replay_notes: list[str] = []
        next_target_ptr = 0

        def _flush_timestamp(target_t: int) -> None:
            for rec in alerts_by_time[target_t]:
                eid = str(rec["event_id"])
                exp = self._explain_single_alert(
                    alert=rec,
                    tracker=tracker,
                    initial_prov=initial_prov,
                    has_replay_stream=has_replay,
                    replay_source_path=replay_source_path,
                    selected_partition=selected_partition,
                    replay_start_time=first_replay_ts,
                    replay_end_time=last_replay_ts,
                    min_time_arg=replay_min_time,
                    max_time_arg=replay_max_time,
                    source_coverage_start=source_coverage_start,
                    source_coverage_end=source_coverage_end,
                    source_has_verified_manifest=source_has_verified_manifest,
                    events_committed=events_committed,
                    stream_yielded_any=stream_yielded_any,
                    replay_mode_name=replay_mode_name,
                    max_hops=max_hops,
                    history_window_seconds=history_window_seconds,
                    max_subgraph_edges=max_subgraph_edges,
                    layer_idx=layer_idx,
                    max_attention_edges_per_relation=max_attention_edges_per_relation,
                    exact_sampling_context=exact_sampling_context,
                )
                key = (eid, int(rec["time"]), int(rec.get("stream_seq", 0)))
                explanations_by_idx[alert_index_by_key[key]] = exp

        if has_replay:
            assert tracker is not None
            if isinstance(replay_source, BinaryEventBatchIterator):
                if replay_source.split == "test":
                    raise ValueError("Test partition replay is prohibited in Phase 7.3.")
                _validate_non_test_window(
                    replay_source.min_time, replay_source.max_time, "binary replay cache"
                )
                cache_to_u = np.full(len(replay_source.users), -1, dtype=np.int64)
                cache_to_h = np.full(len(replay_source.hosts), -1, dtype=np.int64)
                for vec_slice in replay_source.iter_vectorized_timestamp_slices(
                    max_batch_size=replay_batch_size
                ):
                    ts_float = float(vec_slice.timestamp)
                    ts_int = int(ts_float)
                    if TEST_START_TIME <= ts_int < TEST_END_TIME:
                        raise ValueError(
                            f"Test partition protection triggered in binary replay at t={ts_int}."
                        )
                    if ts_int < effective_replay_min:
                        continue
                    stream_yielded_any = True
                    if first_replay_ts is None:
                        first_replay_ts = ts_int
                    while (
                        next_target_ptr < len(sorted_target_times)
                        and sorted_target_times[next_target_ptr] <= ts_int
                    ):
                        _flush_timestamp(sorted_target_times[next_target_ptr])
                        next_target_ptr += 1
                    if (
                        next_target_ptr >= len(sorted_target_times)
                        or ts_int >= effective_replay_max
                    ):
                        break
                    if initial_prov.provided and tracker.last_committed_time >= ts_float:
                        continue
                    resolve_vectorized_slice_entities(
                        tracker=tracker,
                        cache_users=replay_source.users,
                        cache_hosts=replay_source.hosts,
                        cache_to_tracker_u=cache_to_u,
                        cache_to_tracker_h=cache_to_h,
                        vec_slice=vec_slice,
                    )
                    events_committed += int(vec_slice.u_ids.shape[0])
                    if vec_slice.is_last_for_timestamp:
                        tracker.commit_timestamp_batch(ts_float)
                        last_replay_ts = ts_int
            else:
                if isinstance(replay_source, (str, Path)):
                    src_path = Path(replay_source)
                    if not src_path.exists():
                        raise FileNotFoundError(f"Replay input file not found: {src_path}")
                    raw_iter: Iterable[Any] = (
                        rec for _, rec in iter_auth(src_path, report=ValidationReport())
                    )
                else:
                    raw_iter = replay_source

                guarded = _guard_replay_raw_records(
                    raw_iter, upper_bound=effective_replay_max
                )
                chron_it = ChronologicalEventIterator(
                    source=guarded,
                    min_time=effective_replay_min,
                    max_time=effective_replay_max,
                    enforce_chronological=True,
                ).iter_timestamp_batches(max_batch_size=replay_batch_size)

                for ts_float, ev_list, is_last in chron_it:
                    ts_int = int(ts_float)
                    if TEST_START_TIME <= ts_int < TEST_END_TIME:
                        raise ValueError(
                            f"Test partition protection triggered in raw replay at t={ts_int}."
                        )
                    stream_yielded_any = True
                    if first_replay_ts is None:
                        first_replay_ts = ts_int
                        if selected_partition is None:
                            selected_partition = (
                                "val" if first_replay_ts >= TRAIN_END_TIME else "train"
                            )
                    while (
                        next_target_ptr < len(sorted_target_times)
                        and sorted_target_times[next_target_ptr] <= ts_int
                    ):
                        _flush_timestamp(sorted_target_times[next_target_ptr])
                        next_target_ptr += 1
                    if (
                        next_target_ptr >= len(sorted_target_times)
                        or ts_int >= effective_replay_max
                    ):
                        break
                    if initial_prov.provided and tracker.last_committed_time >= ts_float:
                        continue
                    for _, ev in ev_list:
                        assert isinstance(ev, AuthEvent)
                        tracker.stage_event(
                            t=ts_float,
                            user=ev.src_user,
                            src_host=ev.src_computer,
                            dst_host=ev.dst_computer,
                        )
                    events_committed += len(ev_list)
                    if is_last:
                        tracker.commit_timestamp_batch(ts_float)
                        last_replay_ts = ts_int

        while next_target_ptr < len(sorted_target_times):
            _flush_timestamp(sorted_target_times[next_target_ptr])
            next_target_ptr += 1

        ordered_explanations = [explanations_by_idx[i] for i in range(len(selected))]
        ctx_by_eid = {
            exp.event["event_id"]: exp.causal_graph_context for exp in ordered_explanations
        }
        chains = AttackChainReconstructor.reconstruct(
            selected,
            chain_window_seconds=chain_window_seconds,
            min_chain_len=min_chain_len,
            context_by_event_id=ctx_by_eid,
        )
        chain_lookup: dict[str, str] = {}
        for ch in chains:
            for eid in ch.event_ids:
                chain_lookup[eid] = ch.chain_id

        final_explanations = tuple(
            EventExplanation(
                schema_version=exp.schema_version,
                event=exp.event,
                model_prediction=exp.model_prediction,
                causal_graph_context=exp.causal_graph_context,
                attention_evidence=exp.attention_evidence,
                mitre_attack_candidates=exp.mitre_attack_candidates,
                replay_provenance=exp.replay_provenance,
                attack_chain_id=chain_lookup.get(exp.event["event_id"]),
            )
            for exp in ordered_explanations
        )

        # Bundle-level provenance cannot report complete or verified if any event is assumed
        # or incomplete.
        cov_states = {
            exp.replay_provenance.coverage_verification_state for exp in final_explanations
        }
        if "coverage_incomplete" in cov_states:
            bundle_cov_state = "coverage_incomplete"
        elif "coverage_assumed" in cov_states:
            bundle_cov_state = "coverage_assumed"
        elif cov_states == {"coverage_verified"}:
            bundle_cov_state = "coverage_verified"
        else:
            bundle_cov_state = "coverage_incomplete"

        statuses = {exp.replay_provenance.history_completeness_status for exp in final_explanations}
        if (
            bundle_cov_state == "coverage_verified"
            and statuses == {"complete_up_to_alert_boundary"}
        ):
            bundle_completeness = "complete_up_to_alert_boundary"
        elif len(statuses) == 1:
            bundle_completeness = next(iter(statuses))
        elif any("unavailable" in s for s in statuses):
            bundle_completeness = "mixed_with_unavailable_context"
        else:
            bundle_completeness = "mixed_incomplete_or_assumed_history"

        if selected_partition in ("val", "validation") and not initial_prov.provided and has_replay:
            replay_notes.append(
                "Validation replay without Train initial graph state yields incomplete history."
            )
        for exp in final_explanations:
            for note in exp.replay_provenance.notes:
                if note not in replay_notes:
                    replay_notes.append(note)

        req_starts = [
            exp.replay_provenance.required_coverage_start
            for exp in final_explanations
            if exp.replay_provenance.required_coverage_start is not None
        ]
        eff_cov_starts = [
            exp.replay_provenance.effective_replay_coverage_start
            for exp in final_explanations
            if exp.replay_provenance.effective_replay_coverage_start is not None
        ]
        bundle_prov = ReplayProvenance(
            replay_mode=replay_mode_name,
            source_path=replay_source_path,
            selected_partition=selected_partition,
            replay_start_time=first_replay_ts if first_replay_ts is not None else replay_min_time,
            replay_end_time=last_replay_ts,
            last_committed_timestamp=(
                float(tracker.last_committed_time)
                if tracker is not None and tracker.last_committed_time >= 0.0
                else None
            ),
            events_committed=events_committed,
            history_completeness_status=bundle_completeness,
            coverage_verification_state=bundle_cov_state,
            initial_state_last_committed_time=initial_prov.last_committed_time,
            required_coverage_start=req_starts[0] if req_starts else None,
            effective_replay_coverage_start=max(eff_cov_starts) if eff_cov_starts else None,
            notes=tuple(replay_notes),
        )
        return ExplanationBundle(
            schema_version=EXPLANATION_SCHEMA_VERSION,
            generated_at=utc_now_iso(),
            alerts_jsonl=str(alerts_jsonl_path) if alerts_jsonl_path is not None else None,
            checkpoint_provenance=checkpoint_prov,
            initial_state_provenance=initial_prov,
            replay_provenance=bundle_prov,
            explanations=final_explanations,
            attack_chains=tuple(chains),
        )
