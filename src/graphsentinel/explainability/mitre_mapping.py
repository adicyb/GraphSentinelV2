"""Conservative, evidence-first MITRE ATT&CK candidate mapper for LANL auth alerts.

Rules:
- Strictly treats T1078 and T1021 as low-confidence candidates, never confirmed detections.
- Every candidate includes exact observed telemetry evidence, inference rationale, and
  explicit limitations.
- Explicitly notes that a non-unknown logon_type alone does not prove a specific remote-service
  protocol or malicious activity.
- Explicitly reports techniques unsupported by LANL authentication telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graphsentinel.explainability.subgraph_extractor import CausalSubgraphEvidence

UNSUPPORTED_TECHNIQUES: tuple[dict[str, str], ...] = (
    {
        "technique_id": "T1059",
        "name": "Command and Scripting Interpreter",
        "tactic": "TA0002",
        "reason": "Authentication telemetry contains no process creation or command-line logs.",
    },
    {
        "technique_id": "T1003",
        "name": "OS Credential Dumping",
        "tactic": "TA0006",
        "reason": "No memory-access, LSASS, or registry-hive telemetry is available.",
    },
    {
        "technique_id": "T1550",
        "name": "Use Alternate Authentication Material",
        "tactic": "TA0008",
        "reason": "No Kerberos ticket/NTLM hash artifact payloads are available in auth records.",
    },
    {
        "technique_id": "TA0004",
        "name": "Privilege Escalation",
        "tactic": "TA0004",
        "reason": "No token-elevation or authorization-change events are recorded.",
    },
    {
        "technique_id": "TA0005",
        "name": "Defense Evasion",
        "tactic": "TA0005",
        "reason": "No log-tampering, binary modification, or process injection logs exist.",
    },
    {
        "technique_id": "T1071",
        "name": "Application Layer Protocol",
        "tactic": "TA0011",
        "reason": "No network packet payloads or C2 application protocol telemetry exist.",
    },
)

_REMOTE_LOGON_TYPES: frozenset[str] = frozenset(
    {"Network", "RemoteInteractive", "NewCredentials", "Unlock", "NetworkCleartext"}
)


@dataclass(frozen=True)
class MitreCandidate:
    """Single conservative MITRE ATT&CK candidate hypothesis."""

    technique_id: str
    name: str
    tactic: str
    status: str
    confidence: str
    observed_evidence: tuple[str, ...]
    rationale: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique_id": self.technique_id,
            "name": self.name,
            "tactic": self.tactic,
            "status": self.status,
            "confidence": self.confidence,
            "observed_evidence": list(self.observed_evidence),
            "rationale": self.rationale,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class MitreMappingResult:
    """Complete conservative ATT&CK mapping breakdown for one alert."""

    candidate_techniques: tuple[MitreCandidate, ...]
    insufficient_telemetry: tuple[dict[str, str], ...]
    unsupported_techniques: tuple[dict[str, str], ...] = UNSUPPORTED_TECHNIQUES

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_confirmed_attack_technique": False,
            "candidate_techniques": [c.to_dict() for c in self.candidate_techniques],
            "insufficient_telemetry": [dict(x) for x in self.insufficient_telemetry],
            "unsupported_techniques": [dict(x) for x in self.unsupported_techniques],
        }


def map_alert_to_mitre(
    alert: dict[str, Any],
    graph_context: CausalSubgraphEvidence | None = None,
) -> MitreMappingResult:
    """Map observed authentication telemetry conservatively without overclaiming."""
    t_val = int(alert["time"])
    user = str(alert["src_user"])
    src_host = str(alert["src_computer"])
    dst_host = str(alert["dst_computer"])
    orientation = str(alert.get("orientation", "LogOn"))
    result = str(alert.get("result", "Success"))
    logon_type = str(alert.get("logon_type", "?"))
    auth_type = str(alert.get("auth_type", "?"))
    anom_score = float(alert["anomaly_score"])
    rank = int(alert["rank"])

    r1_hist = (
        graph_context.tripartite_edge_history.get("R1_user_to_dst")
        if graph_context is not None and graph_context.available
        else None
    )
    r1_is_novel = bool(r1_hist is not None and not r1_hist.get("historical", False))
    user_cold = bool(alert.get("is_cold_start_user", False))
    dst_cold = bool(alert.get("is_cold_start_dst_host", False))

    candidates: list[MitreCandidate] = []
    insufficient: list[dict[str, str]] = []

    # 1. T1078 — Valid Accounts (candidate only when LogOn succeeded + novelty/anomaly signal)
    if orientation == "LogOn" and result.lower() == "success":
        t1078_ev = [
            f"Event t={t_val}: orientation={orientation}, result={result}, user={user}",
            f"Route={src_host}->{dst_host}, anomaly_score={anom_score:.6f}, daily_rank={rank}",
        ]
        if r1_hist is not None:
            t1078_ev.append(
                f"Pre-alert R1 ({user} logon_to {dst_host}) count={r1_hist.get('count', 0)}"
            )
        if user_cold or dst_cold:
            t1078_ev.append(
                f"Cold-start flags: user={user_cold}, dst_host={dst_cold}"
            )
        candidates.append(
            MitreCandidate(
                technique_id="T1078",
                name="Valid Accounts",
                tactic="TA0001 / TA0008",
                status="candidate",
                confidence="low",
                observed_evidence=tuple(t1078_ev),
                rationale=(
                    "Successful LogOn telemetry scored as anomalous (or targeting an "
                    f"{'unseen' if r1_is_novel or dst_cold else 'historical'} destination "
                    f"host {dst_host}); consistent with either compromised credentials or "
                    "legitimate newly observed access."
                ),
                limitations=(
                    "Authentication logs cannot confirm credential compromise or unauthorized "
                    "intent.",
                    "Legitimate administrative or user workflow changes also emit valid LogOn "
                    "events.",
                ),
            )
        )
    else:
        insufficient.append(
            {
                "technique_id": "T1078",
                "name": "Valid Accounts",
                "reason": (
                    f"Alert telemetry has orientation={orientation}, result={result}; does not "
                    "demonstrate successful account logon."
                ),
            }
        )

    # 2. T1021 — Remote Services (requires cross-host successful LogOn + non-unknown logon_type)
    is_cross_host = src_host != dst_host
    if (
        orientation == "LogOn"
        and result.lower() == "success"
        and is_cross_host
        and logon_type != "?"
        and logon_type in _REMOTE_LOGON_TYPES
    ):
        t1021_ev = [
            f"Cross-host LogOn: src_computer={src_host} != dst_computer={dst_host}",
            f"Observed fields: logon_type={logon_type}, auth_type={auth_type}, result={result}",
            f"Event t={t_val}, anomaly_score={anom_score:.6f}, daily_rank={rank}",
        ]
        if r1_hist is not None:
            t1021_ev.append(
                f"Pre-alert R1 ({user} logon_to {dst_host}) count={r1_hist.get('count', 0)}"
            )
        candidates.append(
            MitreCandidate(
                technique_id="T1021",
                name="Remote Services",
                tactic="TA0008",
                status="candidate",
                confidence="low",
                observed_evidence=tuple(t1021_ev),
                rationale=(
                    f"Successful cross-host authentication ({src_host} -> {dst_host}) with "
                    f"logon_type='{logon_type}' matches remote-service authentication patterns "
                    "at a coarse level."
                ),
                limitations=(
                    "A non-unknown logon_type alone does not prove a specific remote-service "
                    "protocol (e.g., RDP, SMB, WinRM, SSH) or malicious lateral movement.",
                    "No session, process execution, or service-control telemetry is present in "
                    "LANL authentication records.",
                ),
            )
        )
    else:
        if not is_cross_host:
            reason_1021 = f"Same-host event ({src_host} == {dst_host}) is not cross-host remote."
        elif logon_type == "?":
            reason_1021 = (
                "logon_type='?' (e.g., binary stream cache omission); cannot verify remote "
                "logon semantics without raw categorical fields."
            )
        else:
            reason_1021 = (
                f"logon_type='{logon_type}', orientation='{orientation}', result='{result}' "
                "does not establish remote-service authentication."
            )
        insufficient.append(
            {
                "technique_id": "T1021",
                "name": "Remote Services",
                "reason": reason_1021,
            }
        )

    return MitreMappingResult(
        candidate_techniques=tuple(candidates),
        insufficient_telemetry=tuple(insufficient),
        unsupported_techniques=UNSUPPORTED_TECHNIQUES,
    )
