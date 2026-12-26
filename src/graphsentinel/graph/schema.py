"""Canonical schema definitions for heterogeneous temporal USER/HOST graphs.

Implements Architectural Decision A10:
- Node types: USER, HOST
- Typed directed forward relations:
    R1: USER -> destination HOST (logon_to)
    R2: USER -> source HOST (originates_at)
    R3: source HOST -> destination HOST (communicates_with)
- Explicit reverse message-passing relations:
    R1_rev: destination HOST -> USER (logged_on_from)
    R2_rev: source HOST -> USER (origin_of)
    R3_rev: destination HOST -> source HOST (received_from)
- Dynamic edge attribute multiplicity:
    recurrence_count, first_seen_time, last_seen_time, log_interval
- Pure structural node features excluding account-class and auth_type shortcuts.
"""

from typing import Final

# Canonical Node Types
NODE_USER: Final[str] = "user"
NODE_HOST: Final[str] = "host"
NODE_TYPES: Final[tuple[str, str]] = (NODE_USER, NODE_HOST)

# Typed Directed Forward Relations (EdgeType = tuple[str, str, str])
REL_R1: Final[tuple[str, str, str]] = (NODE_USER, "logon_to", NODE_HOST)
REL_R2: Final[tuple[str, str, str]] = (NODE_USER, "originates_at", NODE_HOST)
REL_R3: Final[tuple[str, str, str]] = (NODE_HOST, "communicates_with", NODE_HOST)

FORWARD_RELATIONS: Final[tuple[tuple[str, str, str], ...]] = (
    REL_R1,
    REL_R2,
    REL_R3,
)

# Explicit Reverse Relations for Bidirectional Heterogeneous Message Passing
REL_R1_REV: Final[tuple[str, str, str]] = (NODE_HOST, "logged_on_from", NODE_USER)
REL_R2_REV: Final[tuple[str, str, str]] = (NODE_HOST, "origin_of", NODE_USER)
REL_R3_REV: Final[tuple[str, str, str]] = (NODE_HOST, "received_from", NODE_HOST)

REVERSE_RELATIONS: Final[tuple[tuple[str, str, str], ...]] = (
    REL_R1_REV,
    REL_R2_REV,
    REL_R3_REV,
)

ALL_RELATIONS: Final[tuple[tuple[str, str, str], ...]] = (
    FORWARD_RELATIONS + REVERSE_RELATIONS
)

# Mapping between Forward and Reverse Relations
REVERSE_RELATION_MAP: Final[dict[tuple[str, str, str], tuple[str, str, str]]] = {
    REL_R1: REL_R1_REV,
    REL_R2: REL_R2_REV,
    REL_R3: REL_R3_REV,
    REL_R1_REV: REL_R1,
    REL_R2_REV: REL_R2,
    REL_R3_REV: REL_R3,
}

# Dynamic Edge Attribute Multiplicity Vector
# Each unique entity pair stores 4 causal summary attributes queried as-of t' < t
ATTR_RECURRENCE_COUNT: Final[str] = "recurrence_count"
ATTR_FIRST_SEEN_TIME: Final[str] = "first_seen_time"
ATTR_LAST_SEEN_TIME: Final[str] = "last_seen_time"
ATTR_LOG_INTERVAL: Final[str] = "log_interval"

EDGE_ATTR_NAMES: Final[tuple[str, ...]] = (
    ATTR_RECURRENCE_COUNT,
    ATTR_FIRST_SEEN_TIME,
    ATTR_LAST_SEEN_TIME,
    ATTR_LOG_INTERVAL,
)
EDGE_FEATURE_DIM: Final[int] = len(EDGE_ATTR_NAMES)

# Structural Node Features (Excluding Account-Class and Auth-Type Shortcuts)
# Dimension: 4 per node type
USER_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "in_degree",
    "out_degree",
    "total_events",
    "distinct_hosts_contacted",
)
HOST_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "in_degree",
    "out_degree",
    "total_events",
    "distinct_users_contacted",
)
NODE_FEATURE_DIM: Final[int] = 4
