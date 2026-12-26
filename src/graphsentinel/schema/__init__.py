"""Canonical schema definitions, security event representations, and entity abstractions."""

from graphsentinel.schema.entities import Host, Process, Service, User
from graphsentinel.schema.enums import (
    AuthResult,
    LogonType,
    Modality,
    Orientation,
    ProcessEventType,
    ProtocolType,
    SplitPartition,
)
from graphsentinel.schema.events import (
    AuthEvent,
    DNSEvent,
    FlowEvent,
    ModalityMask,
    ProcEvent,
    SecurityEvent,
)

__all__ = [
    "AuthEvent",
    "AuthResult",
    "DNSEvent",
    "FlowEvent",
    "Host",
    "LogonType",
    "Modality",
    "ModalityMask",
    "Orientation",
    "ProcEvent",
    "Process",
    "ProcessEventType",
    "ProtocolType",
    "SecurityEvent",
    "Service",
    "SplitPartition",
    "User",
]
