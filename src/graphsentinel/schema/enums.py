"""Enumeration types for event modalities, authentication types, and edge relationships."""

from __future__ import annotations

from enum import Enum


class Modality(str, Enum):
    """Telemetry modalities supported by GraphSentinel."""

    AUTH = "auth"
    FLOW = "flow"
    PROC = "proc"
    DNS = "dns"


class SplitPartition(str, Enum):
    """Chronological split partition under Decision D4."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    OUT_OF_WINDOW = "out_of_window"


class LogonType(str, Enum):
    """Windows logon types observed in LANL authentication logs."""

    NETWORK = "Network"
    INTERACTIVE = "Interactive"
    REMOTE_INTERACTIVE = "RemoteInteractive"
    SERVICE = "Service"
    BATCH = "Batch"
    UNLOCK = "Unlock"
    NEW_CREDENTIALS = "NewCredentials"
    NETWORK_CLEARTEXT = "NetworkCleartext"
    CACHED_INTERACTIVE = "CachedInteractive"
    UNKNOWN = "?"


class Orientation(str, Enum):
    """Authentication orientation/action observed in LANL auth logs."""

    LOGON = "LogOn"
    LOGOFF = "LogOff"
    TGS = "TGS"
    TGT = "TGT"
    AUTH_MAP = "AuthMap"
    SCREEN_LOCK = "ScreenLock"
    SCREEN_UNLOCK = "ScreenUnlock"


class AuthResult(str, Enum):
    """Authentication result outcome."""

    SUCCESS = "Success"
    FAIL = "Fail"


class ProcessEventType(str, Enum):
    """Process execution event lifecycle types in LANL telemetry."""

    START = "Start"
    END = "End"


class ProtocolType(int, Enum):
    """Transport protocol numbers observed in LANL network flows."""

    TCP = 6
    UDP = 17
    ICMP = 1
    IPV6_ENCAP = 41
