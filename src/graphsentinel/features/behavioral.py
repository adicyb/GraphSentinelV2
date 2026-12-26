"""Causal, streaming behavioral feature extraction for enterprise security telemetry."""

from __future__ import annotations

import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.schema.events import AuthEvent, SecurityEvent
from graphsentinel.utils.chronological import time_to_day


@dataclass(frozen=True, slots=True)
class BehavioralFeatures:
    """Extracted behavioral feature vector for an authentication event.

    All features are strictly causal: they reflect state strictly PRIOR to
    updating historical profiles with the scored event.
    """

    # Identifiers & Primary Evaluation Key
    time: int
    src_user: str
    src_computer: str
    dst_computer: str

    # User-level historical features
    user_total_auths: int
    user_success_count: int
    user_fail_count: int
    user_fail_ratio: float
    user_distinct_dst_hosts: int
    user_auth_count_1h: int
    user_auth_count_24h: int
    user_fail_count_1h: int
    user_fail_count_24h: int
    user_time_since_last_auth: float  # seconds, or -1.0 if first seen

    # Source-host historical features
    src_host_total_auths: int
    src_host_distinct_users: int
    src_host_distinct_dst_hosts: int
    src_host_auth_count_1h: int
    src_host_auth_count_24h: int
    src_host_time_since_last_auth: float

    # Destination-host historical features
    dst_host_total_auths: int
    dst_host_distinct_src_users: int
    dst_host_distinct_src_hosts: int
    dst_host_auth_count_1h: int
    dst_host_auth_count_24h: int
    dst_host_time_since_last_auth: float

    # Relationship novelty features
    is_first_seen_user_to_host: float  # 1.0 if user has never logged into dst_host, else 0.0
    user_to_host_prior_count: int
    is_first_seen_host_to_host: float  # 1.0 if src_host has never connected to dst_host, else 0.0
    host_to_host_prior_count: int

    # Temporal & diurnal features
    time_of_day_seconds: int  # time % 86400
    hour_of_day: int  # (time % 86400) // 3600
    is_weekend: float  # 1.0 if day index indicates weekend in LANL (days 3,4, 10,11), else 0.0

    # Event context features
    is_logon: float  # 1.0 if orientation == LogOn else 0.0
    is_network_logon: float  # 1.0 if logon_type == Network else 0.0
    is_failed_auth: float  # 1.0 if result == Fail else 0.0

    # Modality availability indicators (mask)
    has_auth: float  # 1.0
    has_flow: float  # 0.0 (or 1.0 if multimodal record)
    has_proc: float  # 0.0 (or 1.0 if multimodal record)

    @property
    def primary_key(self) -> tuple[int, str, str, str]:
        """Return the primary evaluation key tuple."""
        return (self.time, self.src_user, self.src_computer, self.dst_computer)

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature vector to dictionary."""
        return {
            "time": self.time,
            "src_user": self.src_user,
            "src_computer": self.src_computer,
            "dst_computer": self.dst_computer,
            "user_total_auths": self.user_total_auths,
            "user_success_count": self.user_success_count,
            "user_fail_count": self.user_fail_count,
            "user_fail_ratio": self.user_fail_ratio,
            "user_distinct_dst_hosts": self.user_distinct_dst_hosts,
            "user_auth_count_1h": self.user_auth_count_1h,
            "user_auth_count_24h": self.user_auth_count_24h,
            "user_fail_count_1h": self.user_fail_count_1h,
            "user_fail_count_24h": self.user_fail_count_24h,
            "user_time_since_last_auth": self.user_time_since_last_auth,
            "src_host_total_auths": self.src_host_total_auths,
            "src_host_distinct_users": self.src_host_distinct_users,
            "src_host_distinct_dst_hosts": self.src_host_distinct_dst_hosts,
            "src_host_auth_count_1h": self.src_host_auth_count_1h,
            "src_host_auth_count_24h": self.src_host_auth_count_24h,
            "src_host_time_since_last_auth": self.src_host_time_since_last_auth,
            "dst_host_total_auths": self.dst_host_total_auths,
            "dst_host_distinct_src_users": self.dst_host_distinct_src_users,
            "dst_host_distinct_src_hosts": self.dst_host_distinct_src_hosts,
            "dst_host_auth_count_1h": self.dst_host_auth_count_1h,
            "dst_host_auth_count_24h": self.dst_host_auth_count_24h,
            "dst_host_time_since_last_auth": self.dst_host_time_since_last_auth,
            "is_first_seen_user_to_host": self.is_first_seen_user_to_host,
            "user_to_host_prior_count": self.user_to_host_prior_count,
            "is_first_seen_host_to_host": self.is_first_seen_host_to_host,
            "host_to_host_prior_count": self.host_to_host_prior_count,
            "time_of_day_seconds": self.time_of_day_seconds,
            "hour_of_day": self.hour_of_day,
            "is_weekend": self.is_weekend,
            "is_logon": self.is_logon,
            "is_network_logon": self.is_network_logon,
            "is_failed_auth": self.is_failed_auth,
            "has_auth": self.has_auth,
            "has_flow": self.has_flow,
            "has_proc": self.has_proc,
        }

    def to_feature_vector(self) -> np.ndarray:
        """Convert numeric behavioral features to a 1D float32 numpy array.

        Excludes string identifiers and raw timestamps to prevent memorization shortcuts.
        Length: 35 features.
        """
        return np.array(
            [
                float(self.user_total_auths),
                float(self.user_success_count),
                float(self.user_fail_count),
                float(self.user_fail_ratio),
                float(self.user_distinct_dst_hosts),
                float(self.user_auth_count_1h),
                float(self.user_auth_count_24h),
                float(self.user_fail_count_1h),
                float(self.user_fail_count_24h),
                float(self.user_time_since_last_auth),
                float(self.src_host_total_auths),
                float(self.src_host_distinct_users),
                float(self.src_host_distinct_dst_hosts),
                float(self.src_host_auth_count_1h),
                float(self.src_host_auth_count_24h),
                float(self.src_host_time_since_last_auth),
                float(self.dst_host_total_auths),
                float(self.dst_host_distinct_src_users),
                float(self.dst_host_distinct_src_hosts),
                float(self.dst_host_auth_count_1h),
                float(self.dst_host_auth_count_24h),
                float(self.dst_host_time_since_last_auth),
                float(self.is_first_seen_user_to_host),
                float(self.user_to_host_prior_count),
                float(self.is_first_seen_host_to_host),
                float(self.host_to_host_prior_count),
                float(self.time_of_day_seconds),
                float(self.hour_of_day),
                float(self.is_weekend),
                float(self.is_logon),
                float(self.is_network_logon),
                float(self.is_failed_auth),
                float(self.has_auth),
                float(self.has_flow),
                float(self.has_proc),
            ],
            dtype=np.float32,
        )


NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "user_total_auths",
    "user_success_count",
    "user_fail_count",
    "user_fail_ratio",
    "user_distinct_dst_hosts",
    "user_auth_count_1h",
    "user_auth_count_24h",
    "user_fail_count_1h",
    "user_fail_count_24h",
    "user_time_since_last_auth",
    "src_host_total_auths",
    "src_host_distinct_users",
    "src_host_distinct_dst_hosts",
    "src_host_auth_count_1h",
    "src_host_auth_count_24h",
    "src_host_time_since_last_auth",
    "dst_host_total_auths",
    "dst_host_distinct_src_users",
    "dst_host_distinct_src_hosts",
    "dst_host_auth_count_1h",
    "dst_host_auth_count_24h",
    "dst_host_time_since_last_auth",
    "is_first_seen_user_to_host",
    "user_to_host_prior_count",
    "is_first_seen_host_to_host",
    "host_to_host_prior_count",
    "time_of_day_seconds",
    "hour_of_day",
    "is_weekend",
    "is_logon",
    "is_network_logon",
    "is_failed_auth",
    "has_auth",
    "has_flow",
    "has_proc",
)


class UserProfile:
    """Historical state profile for an individual user."""

    __slots__ = (
        "_last_1h_prune_time",
        "auth_timestamps",
        "auth_timestamps_1h",
        "distinct_dst_hosts",
        "fail_count",
        "fail_timestamps",
        "fail_timestamps_1h",
        "last_auth_time",
        "success_count",
        "total_auths",
    )

    def __init__(self) -> None:
        self.total_auths: int = 0
        self.success_count: int = 0
        self.fail_count: int = 0
        self.last_auth_time: int | None = None
        self.distinct_dst_hosts: set[str] = set()
        self.auth_timestamps: deque[int] = deque()
        self.fail_timestamps: deque[int] = deque()
        self.auth_timestamps_1h: deque[int] = deque()
        self.fail_timestamps_1h: deque[int] = deque()
        self._last_1h_prune_time: int = -1

    def prune_windows(self, current_time: int) -> None:
        """Evict expired timestamps from 24-hour and 1-hour sliding windows."""
        cutoff_24h = current_time - 86400
        while self.auth_timestamps and self.auth_timestamps[0] < cutoff_24h:
            self.auth_timestamps.popleft()
        while self.fail_timestamps and self.fail_timestamps[0] < cutoff_24h:
            self.fail_timestamps.popleft()

        if current_time >= self._last_1h_prune_time:
            cutoff_1h = current_time - 3600
            while self.auth_timestamps_1h and self.auth_timestamps_1h[0] < cutoff_1h:
                self.auth_timestamps_1h.popleft()
            while self.fail_timestamps_1h and self.fail_timestamps_1h[0] < cutoff_1h:
                self.fail_timestamps_1h.popleft()
            self._last_1h_prune_time = current_time

    def count_1h_auth(self, current_time: int) -> int:
        """Return count of auth events in [current_time - 3600, current_time] in O(1) amortized."""
        if current_time >= self._last_1h_prune_time:
            cutoff_1h = current_time - 3600
            while self.auth_timestamps_1h and self.auth_timestamps_1h[0] < cutoff_1h:
                self.auth_timestamps_1h.popleft()
            self._last_1h_prune_time = current_time
            return len(self.auth_timestamps_1h)
        return self.count_window(self.auth_timestamps, 3600, current_time)

    def count_1h_fail(self, current_time: int) -> int:
        """Return count of fail events in [current_time - 3600, current_time] in O(1) amortized."""
        if current_time >= self._last_1h_prune_time:
            cutoff_1h = current_time - 3600
            while self.fail_timestamps_1h and self.fail_timestamps_1h[0] < cutoff_1h:
                self.fail_timestamps_1h.popleft()
            self._last_1h_prune_time = current_time
            return len(self.fail_timestamps_1h)
        return self.count_window(self.fail_timestamps, 3600, current_time)

    def count_window(self, timestamps: deque[int], window_seconds: int, current_time: int) -> int:
        """Count events in the sliding window [current_time - window_seconds, current_time]."""
        cutoff = current_time - window_seconds
        # Timestamps are monotonically non-decreasing
        count = 0
        for t in reversed(timestamps):
            if t >= cutoff:
                count += 1
            else:
                break
        return count


class HostProfile:
    """Historical state profile for an individual host."""

    __slots__ = (
        "_last_1h_prune_time",
        "auth_timestamps",
        "auth_timestamps_1h",
        "distinct_peers",
        "distinct_users",
        "last_auth_time",
        "total_auths",
    )

    def __init__(self) -> None:
        self.total_auths: int = 0
        self.last_auth_time: int | None = None
        self.distinct_users: set[str] = set()
        self.distinct_peers: set[str] = set()
        self.auth_timestamps: deque[int] = deque()
        self.auth_timestamps_1h: deque[int] = deque()
        self._last_1h_prune_time: int = -1

    def prune_windows(self, current_time: int) -> None:
        cutoff_24h = current_time - 86400
        while self.auth_timestamps and self.auth_timestamps[0] < cutoff_24h:
            self.auth_timestamps.popleft()

        if current_time >= self._last_1h_prune_time:
            cutoff_1h = current_time - 3600
            while self.auth_timestamps_1h and self.auth_timestamps_1h[0] < cutoff_1h:
                self.auth_timestamps_1h.popleft()
            self._last_1h_prune_time = current_time

    def count_1h_auth(self, current_time: int) -> int:
        """Return count of auth events in [current_time - 3600, current_time] in O(1) amortized."""
        if current_time >= self._last_1h_prune_time:
            cutoff_1h = current_time - 3600
            while self.auth_timestamps_1h and self.auth_timestamps_1h[0] < cutoff_1h:
                self.auth_timestamps_1h.popleft()
            self._last_1h_prune_time = current_time
            return len(self.auth_timestamps_1h)
        return self.count_window(3600, current_time)

    def count_window(self, window_seconds: int, current_time: int) -> int:
        cutoff = current_time - window_seconds
        count = 0
        for t in reversed(self.auth_timestamps):
            if t >= cutoff:
                count += 1
            else:
                break
        return count


EXTRACTOR_STATE_VERSION = "1.0"


class StreamingBehavioralExtractor:
    """Streaming, causal behavioral feature extractor.

    Maintains historical state across streaming events and calculates
    anti-leakage features at time t strictly using state from t' <= t.
    """

    def __init__(self, prune_interval: int = 1_000_000) -> None:
        self._user_profiles: dict[str, UserProfile] = {}
        self._src_host_profiles: dict[str, HostProfile] = {}
        self._dst_host_profiles: dict[str, HostProfile] = {}
        self._user_dst_counts: dict[tuple[str, str], int] = {}
        self._host_host_counts: dict[tuple[str, str], int] = {}
        self._last_event_time: int = 0
        self._events_processed: int = 0
        self._prune_interval: int = prune_interval

    def reset(self) -> None:
        """Clear all historical profile state."""
        self._user_profiles.clear()
        self._src_host_profiles.clear()
        self._dst_host_profiles.clear()
        self._user_dst_counts.clear()
        self._host_host_counts.clear()
        self._last_event_time = 0
        self._events_processed = 0

    def prune_all(self, current_time: int) -> None:
        """Prune expired 1h/24h window entries across all tracked profiles."""
        for u_prof in self._user_profiles.values():
            u_prof.prune_windows(current_time)
        for src_prof in self._src_host_profiles.values():
            src_prof.prune_windows(current_time)
        for dst_prof in self._dst_host_profiles.values():
            dst_prof.prune_windows(current_time)

    def extract_features(
        self,
        event: AuthEvent | SecurityEvent,
        has_flow: bool = False,
        has_proc: bool = False,
    ) -> BehavioralFeatures:
        """Extract causal behavioral features for an event.

        CRITICAL CAUSALITY GUARANTEE:
        Features are computed using historical state strictly PRIOR to updating
        state with this event. Call `update_state(event)` after extraction.
        """
        auth = event.auth if isinstance(event, SecurityEvent) else event
        if auth is None:
            raise ValueError("Cannot extract authentication behavioral features from None auth")

        t = auth.time
        u = auth.src_user
        src_h = auth.src_computer
        dst_h = auth.dst_computer

        # Look up existing profiles (do not mutate yet)
        u_prof = self._user_profiles.get(u)
        src_prof = self._src_host_profiles.get(src_h)
        dst_prof = self._dst_host_profiles.get(dst_h)

        # 1. User historical features
        if u_prof is not None:
            u_prof.prune_windows(t)
            user_total = u_prof.total_auths
            user_success = u_prof.success_count
            user_fail = u_prof.fail_count
            user_fail_ratio = float(user_fail) / max(1.0, float(user_total))
            user_dsts = len(u_prof.distinct_dst_hosts)
            user_1h = u_prof.count_1h_auth(t)
            user_24h = len(u_prof.auth_timestamps)
            user_fail_1h = u_prof.count_1h_fail(t)
            user_fail_24h = len(u_prof.fail_timestamps)
            user_time_since = (
                float(t - u_prof.last_auth_time) if u_prof.last_auth_time is not None else -1.0
            )
        else:
            user_total = 0
            user_success = 0
            user_fail = 0
            user_fail_ratio = 0.0
            user_dsts = 0
            user_1h = 0
            user_24h = 0
            user_fail_1h = 0
            user_fail_24h = 0
            user_time_since = -1.0

        # 2. Source-host historical features
        if src_prof is not None:
            src_prof.prune_windows(t)
            src_total = src_prof.total_auths
            src_users = len(src_prof.distinct_users)
            src_dsts = len(src_prof.distinct_peers)
            src_1h = src_prof.count_1h_auth(t)
            src_24h = len(src_prof.auth_timestamps)
            src_time_since = (
                float(t - src_prof.last_auth_time) if src_prof.last_auth_time is not None else -1.0
            )
        else:
            src_total = 0
            src_users = 0
            src_dsts = 0
            src_1h = 0
            src_24h = 0
            src_time_since = -1.0

        # 3. Destination-host historical features
        if dst_prof is not None:
            dst_prof.prune_windows(t)
            dst_total = dst_prof.total_auths
            dst_users = len(dst_prof.distinct_users)
            dst_srcs = len(dst_prof.distinct_peers)
            dst_1h = dst_prof.count_1h_auth(t)
            dst_24h = len(dst_prof.auth_timestamps)
            dst_time_since = (
                float(t - dst_prof.last_auth_time) if dst_prof.last_auth_time is not None else -1.0
            )
        else:
            dst_total = 0
            dst_users = 0
            dst_srcs = 0
            dst_1h = 0
            dst_24h = 0
            dst_time_since = -1.0

        # 4. Relationship novelty
        u_dst_key = (u, dst_h)
        user_to_host_prior = self._user_dst_counts.get(u_dst_key, 0)
        is_first_seen_u_dst = 1.0 if user_to_host_prior == 0 else 0.0

        h_h_key = (src_h, dst_h)
        host_to_host_prior = self._host_host_counts.get(h_h_key, 0)
        is_first_seen_h_h = 1.0 if host_to_host_prior == 0 else 0.0

        # 5. Temporal diurnal features
        time_of_day = t % 86400
        hour_of_day = time_of_day // 3600
        day_idx = time_to_day(t)
        # LANL weekend diurnal cycle: days 3, 4 (first weekend) and days 10, 11 (second weekend)
        is_weekend = 1.0 if (day_idx % 7) in (3, 4) else 0.0

        # 6. Event context features
        is_logon = 1.0 if auth.orientation == "LogOn" else 0.0
        is_network = 1.0 if auth.logon_type == "Network" else 0.0
        is_fail = 1.0 if auth.result == "Fail" else 0.0

        return BehavioralFeatures(
            time=t,
            src_user=u,
            src_computer=src_h,
            dst_computer=dst_h,
            user_total_auths=user_total,
            user_success_count=user_success,
            user_fail_count=user_fail,
            user_fail_ratio=user_fail_ratio,
            user_distinct_dst_hosts=user_dsts,
            user_auth_count_1h=user_1h,
            user_auth_count_24h=user_24h,
            user_fail_count_1h=user_fail_1h,
            user_fail_count_24h=user_fail_24h,
            user_time_since_last_auth=user_time_since,
            src_host_total_auths=src_total,
            src_host_distinct_users=src_users,
            src_host_distinct_dst_hosts=src_dsts,
            src_host_auth_count_1h=src_1h,
            src_host_auth_count_24h=src_24h,
            src_host_time_since_last_auth=src_time_since,
            dst_host_total_auths=dst_total,
            dst_host_distinct_src_users=dst_users,
            dst_host_distinct_src_hosts=dst_srcs,
            dst_host_auth_count_1h=dst_1h,
            dst_host_auth_count_24h=dst_24h,
            dst_host_time_since_last_auth=dst_time_since,
            is_first_seen_user_to_host=is_first_seen_u_dst,
            user_to_host_prior_count=user_to_host_prior,
            is_first_seen_host_to_host=is_first_seen_h_h,
            host_to_host_prior_count=host_to_host_prior,
            time_of_day_seconds=time_of_day,
            hour_of_day=hour_of_day,
            is_weekend=is_weekend,
            is_logon=is_logon,
            is_network_logon=is_network,
            is_failed_auth=is_fail,
            has_auth=1.0,
            has_flow=1.0 if has_flow else 0.0,
            has_proc=1.0 if has_proc else 0.0,
        )

    def update_state(self, event: AuthEvent | SecurityEvent) -> None:
        """Update historical profiles with the event after feature extraction."""
        auth = event.auth if isinstance(event, SecurityEvent) else event
        if auth is None:
            return

        t = auth.time
        u = auth.src_user
        src_h = auth.src_computer
        dst_h = auth.dst_computer
        is_success = auth.result == "Success"
        self._last_event_time = max(self._last_event_time, t)
        self._events_processed += 1

        # Update UserProfile
        if u not in self._user_profiles:
            self._user_profiles[u] = UserProfile()
        u_prof = self._user_profiles[u]
        u_prof.total_auths += 1
        if is_success:
            u_prof.success_count += 1
        else:
            u_prof.fail_count += 1
            u_prof.fail_timestamps.append(t)
            u_prof.fail_timestamps_1h.append(t)
        u_prof.last_auth_time = t
        u_prof.distinct_dst_hosts.add(dst_h)
        u_prof.auth_timestamps.append(t)
        u_prof.auth_timestamps_1h.append(t)

        # Update Source HostProfile
        if src_h not in self._src_host_profiles:
            self._src_host_profiles[src_h] = HostProfile()
        src_prof = self._src_host_profiles[src_h]
        src_prof.total_auths += 1
        src_prof.last_auth_time = t
        src_prof.distinct_users.add(u)
        src_prof.distinct_peers.add(dst_h)
        src_prof.auth_timestamps.append(t)
        src_prof.auth_timestamps_1h.append(t)

        # Update Destination HostProfile
        if dst_h not in self._dst_host_profiles:
            self._dst_host_profiles[dst_h] = HostProfile()
        dst_prof = self._dst_host_profiles[dst_h]
        dst_prof.total_auths += 1
        dst_prof.last_auth_time = t
        dst_prof.distinct_users.add(u)
        dst_prof.distinct_peers.add(src_h)
        dst_prof.auth_timestamps.append(t)
        dst_prof.auth_timestamps_1h.append(t)

        # Update Relationship Counts
        u_dst_key = (u, dst_h)
        self._user_dst_counts[u_dst_key] = self._user_dst_counts.get(u_dst_key, 0) + 1

        h_h_key = (src_h, dst_h)
        self._host_host_counts[h_h_key] = self._host_host_counts.get(h_h_key, 0) + 1

        if self._prune_interval > 0 and self._events_processed % self._prune_interval == 0:
            self.prune_all(self._last_event_time)

    def extract_and_update(
        self,
        event: AuthEvent | SecurityEvent,
        has_flow: bool = False,
        has_proc: bool = False,
    ) -> BehavioralFeatures:
        """Extract causal features first, then update historical state."""
        features = self.extract_features(event, has_flow=has_flow, has_proc=has_proc)
        self.update_state(event)
        return features

    def save_state(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Persist extractor state atomically to disk after pruning expired windows."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.prune_all(self._last_event_time)
        tmp_path = target.with_name(f"{target.name}.tmp")
        payload = {
            "state_version": EXTRACTOR_STATE_VERSION,
            "last_event_time": self._last_event_time,
            "events_processed": self._events_processed,
            "prune_interval": self._prune_interval,
            "user_profiles": self._user_profiles,
            "src_host_profiles": self._src_host_profiles,
            "dst_host_profiles": self._dst_host_profiles,
            "user_dst_counts": self._user_dst_counts,
            "host_host_counts": self._host_host_counts,
            "metadata": dict(metadata) if metadata is not None else {},
        }
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(target)
        return target

    @classmethod
    def load_state(cls, path: Path | str) -> tuple[StreamingBehavioralExtractor, dict[str, Any]]:
        """Load persisted extractor state and provenance metadata from disk."""
        p = Path(path)
        with open(p, "rb") as f:
            payload = pickle.load(f)  # noqa: S301
        if not isinstance(payload, dict) or payload.get("state_version") != EXTRACTOR_STATE_VERSION:
            got_ver = (
                payload.get("state_version")
                if isinstance(payload, dict)
                else type(payload).__name__
            )
            raise ValueError(
                f"Incompatible extractor state payload in {p}: "
                f"expected version {EXTRACTOR_STATE_VERSION}, got {got_ver}"
            )
        extractor = cls(prune_interval=int(payload.get("prune_interval", 1_000_000)))
        extractor._last_event_time = int(payload["last_event_time"])
        extractor._events_processed = int(payload["events_processed"])
        extractor._user_profiles = payload["user_profiles"]
        extractor._src_host_profiles = payload["src_host_profiles"]
        extractor._dst_host_profiles = payload["dst_host_profiles"]
        extractor._user_dst_counts = payload["user_dst_counts"]
        extractor._host_host_counts = payload["host_host_counts"]
        meta = dict(payload.get("metadata", {}))
        return extractor, meta
