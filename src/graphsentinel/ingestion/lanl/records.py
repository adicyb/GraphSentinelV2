"""LANL raw telemetry record definitions.

CRITICAL DESIGN REQUIREMENTS:
- Frozen dataclasses with slots=True for memory efficiency and high-throughput streaming.
- Time is integer seconds, dataset-relative (NOT Unix epoch).
- All identifiers and textual fields are preserved EXACTLY as in raw files (no lowercasing).
- No provenance fields on records (line numbers are yielded separately by the reader).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AuthRecord:
    """Authentication event record from LANL auth.txt.gz.

    Field count: 9 comma-separated values.
    Time is dataset-relative seconds (NOT Unix epoch).
    """

    time: int
    src_user: str
    dst_user: str
    src_computer: str
    dst_computer: str
    auth_type: str
    logon_type: str
    orientation: str
    result: str


@dataclass(frozen=True, slots=True)
class FlowRecord:
    """Network flow record from LANL flows.txt.gz.

    Field count: 9 comma-separated values.
    Time and duration are dataset-relative seconds (NOT Unix epoch).
    Ports are preserved as strings (e.g. '389', 'N10451').
    """

    time: int
    duration: int
    src_computer: str
    src_port: str
    dst_computer: str
    dst_port: str
    protocol: int
    packet_count: int
    byte_count: int


@dataclass(frozen=True, slots=True)
class ProcRecord:
    """Process execution event record from LANL proc.txt.gz.

    Field count: 5 comma-separated values.
    Time is dataset-relative seconds (NOT Unix epoch).
    event_type is strictly 'Start' or 'End'.
    """

    time: int
    user: str
    computer: str
    process: str
    event_type: str


@dataclass(frozen=True, slots=True)
class DnsRecord:
    """DNS lookup event record from LANL dns.txt.gz.

    Field count: 3 comma-separated values.
    Time is dataset-relative seconds (NOT Unix epoch).
    """

    time: int
    src_computer: str
    resolved_computer: str
