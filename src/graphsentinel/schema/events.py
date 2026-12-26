"""Normalized canonical SecurityEvent models with dataset-relative timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphsentinel.schema.entities import Host, Process, Service, User
from graphsentinel.schema.enums import Modality, SplitPartition
from graphsentinel.utils.chronological import (
    get_split_partition,
    is_in_multimodal_window,
    time_to_day,
)

if TYPE_CHECKING:
    from graphsentinel.ingestion.lanl.records import (
        AuthRecord,
        DnsRecord,
        FlowRecord,
        ProcRecord,
    )


@dataclass(frozen=True, slots=True)
class AuthEvent:
    """Canonical Authentication Event.

    Attributes:
        time: Dataset-relative seconds.
        src_user: Account initiating authentication (e.g. 'U123@DOM1').
        dst_user: Account targeted on destination computer.
        src_computer: Originating host machine.
        dst_computer: Destination host machine.
        auth_type: Authentication protocol/package (e.g. 'Kerberos', 'NTLM', '?').
        logon_type: Windows logon type (e.g. 'Network', 'Interactive', '?').
        orientation: Authentication direction (e.g. 'LogOn', 'LogOff').
        result: Outcome ('Success' or 'Fail').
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

    @classmethod
    def from_record(cls, record: AuthRecord) -> AuthEvent:
        """Construct AuthEvent from an ingestion AuthRecord."""
        return cls(
            time=record.time,
            src_user=record.src_user,
            dst_user=record.dst_user,
            src_computer=record.src_computer,
            dst_computer=record.dst_computer,
            auth_type=record.auth_type,
            logon_type=record.logon_type,
            orientation=record.orientation,
            result=record.result,
        )

    @property
    def source_user_entity(self) -> User:
        """Return canonical User entity for source identity."""
        return User.from_raw(self.src_user)

    @property
    def destination_user_entity(self) -> User:
        """Return canonical User entity for destination identity."""
        return User.from_raw(self.dst_user)

    @property
    def source_host_entity(self) -> Host:
        """Return canonical Host entity for source computer."""
        return Host.from_raw(self.src_computer)

    @property
    def destination_host_entity(self) -> Host:
        """Return canonical Host entity for destination computer."""
        return Host.from_raw(self.dst_computer)

    @property
    def primary_key(self) -> tuple[int, str, str, str]:
        """Primary evaluation key matching Decision D1 and Label Rule L1.

        (time, src_user, src_computer, dst_computer)
        """
        return (self.time, self.src_user, self.src_computer, self.dst_computer)

    @property
    def is_logon(self) -> bool:
        """Check if orientation is LogOn."""
        return self.orientation == "LogOn"

    @property
    def is_success(self) -> bool:
        """Check if outcome is Success."""
        return self.result == "Success"

    @property
    def is_network_logon(self) -> bool:
        """Check if event is a network logon (remote traversal signature)."""
        return self.is_logon and self.logon_type == "Network"


@dataclass(frozen=True, slots=True)
class FlowEvent:
    """Canonical Network Flow Event.

    Attributes:
        time: Connection start timestamp in dataset-relative seconds.
        duration: Session duration in seconds.
        src_computer: Originating host machine.
        src_port: Source port (preserved strictly as string, e.g. '389', 'N10451').
        dst_computer: Destination host machine.
        dst_port: Destination port (preserved strictly as string).
        protocol: Transport protocol number (e.g. 6=TCP, 17=UDP).
        packet_count: Total transmitted packets.
        byte_count: Total transmitted bytes.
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

    @classmethod
    def from_record(cls, record: FlowRecord) -> FlowEvent:
        """Construct FlowEvent from an ingestion FlowRecord."""
        return cls(
            time=record.time,
            duration=record.duration,
            src_computer=record.src_computer,
            src_port=str(record.src_port),
            dst_computer=record.dst_computer,
            dst_port=str(record.dst_port),
            protocol=record.protocol,
            packet_count=record.packet_count,
            byte_count=record.byte_count,
        )

    @property
    def source_host_entity(self) -> Host:
        """Return canonical Host entity for source computer."""
        return Host.from_raw(self.src_computer)

    @property
    def destination_host_entity(self) -> Host:
        """Return canonical Host entity for destination computer."""
        return Host.from_raw(self.dst_computer)

    @property
    def source_service_entity(self) -> Service:
        """Return Service entity for source port."""
        return Service.from_port(self.src_port, self.src_computer)

    @property
    def destination_service_entity(self) -> Service:
        """Return Service entity for destination port."""
        return Service.from_port(self.dst_port, self.dst_computer)

    @property
    def end_time(self) -> int:
        """Return connection end timestamp."""
        return self.time + self.duration


@dataclass(frozen=True, slots=True)
class ProcEvent:
    """Canonical Process Event.

    Attributes:
        time: Occurrence timestamp in dataset-relative seconds.
        user: Account executing process.
        computer: Endpoint host on which process was executed.
        process: Process executable token (e.g. 'P16').
        event_type: Lifecycle transition ('Start' or 'End').
    """

    time: int
    user: str
    computer: str
    process: str
    event_type: str

    @classmethod
    def from_record(cls, record: ProcRecord) -> ProcEvent:
        """Construct ProcEvent from an ingestion ProcRecord."""
        return cls(
            time=record.time,
            user=record.user,
            computer=record.computer,
            process=record.process,
            event_type=record.event_type,
        )

    @property
    def user_entity(self) -> User:
        """Return canonical User entity."""
        return User.from_raw(self.user)

    @property
    def host_entity(self) -> Host:
        """Return canonical Host entity."""
        return Host.from_raw(self.computer)

    @property
    def process_entity(self) -> Process:
        """Return canonical Process entity."""
        return Process.from_raw(self.process, self.computer)

    @property
    def is_start(self) -> bool:
        """Check if process event is Start."""
        return self.event_type == "Start"

    @property
    def is_end(self) -> bool:
        """Check if process event is End."""
        return self.event_type == "End"


@dataclass(frozen=True, slots=True)
class DNSEvent:
    """Canonical DNS Resolution Event.

    Attributes:
        time: Lookup timestamp in dataset-relative seconds.
        src_computer: Host requesting resolution.
        resolved_computer: Host resolved by DNS query.
    """

    time: int
    src_computer: str
    resolved_computer: str

    @classmethod
    def from_record(cls, record: DnsRecord) -> DNSEvent:
        """Construct DNSEvent from an ingestion DNSRecord."""
        return cls(
            time=record.time,
            src_computer=record.src_computer,
            resolved_computer=record.resolved_computer,
        )

    @property
    def source_host_entity(self) -> Host:
        """Return canonical Host entity requesting DNS."""
        return Host.from_raw(self.src_computer)

    @property
    def resolved_host_entity(self) -> Host:
        """Return canonical Host entity resolved."""
        return Host.from_raw(self.resolved_computer)


@dataclass(frozen=True, slots=True)
class ModalityMask:
    """Explicit modality availability mask.

    Represents presence of telemetry streams for late fusion scoring
    without fabricating zero-valued observations.

    Attributes:
        has_auth: Flag indicating presence of authentication signal.
        has_flow: Flag indicating presence of network flow signal.
        has_proc: Flag indicating presence of process execution signal.
        has_dns: Optional flag indicating presence of DNS resolution signal.
    """

    has_auth: bool
    has_flow: bool
    has_proc: bool
    has_dns: bool = False

    @property
    def as_trimodal_tuple(self) -> tuple[int, int, int]:
        """Return 3-dimensional integer indicator vector [auth, flow, proc]."""
        return (
            1 if self.has_auth else 0,
            1 if self.has_flow else 0,
            1 if self.has_proc else 0,
        )

    @property
    def is_trimodal(self) -> bool:
        """Check if all three core modalities are present."""
        return self.has_auth and self.has_flow and self.has_proc

    @property
    def active_modalities_count(self) -> int:
        """Return count of active modalities."""
        return int(self.has_auth) + int(self.has_flow) + int(self.has_proc) + int(self.has_dns)


@dataclass(frozen=True, slots=True)
class SecurityEvent:
    """Unified canonical SecurityEvent representation.

    Anchors multimodal security telemetry in dataset-relative seconds with
    anti-leakage chronological ordering and explicit modality availability masks.

    Attributes:
        event_id: Unique deterministic event identifier string.
        time: Timestamp in dataset-relative seconds.
        primary_modality: Modality that anchors or initiates this security event.
        auth: Optional associated authentication event.
        flow: Optional associated network flow event.
        proc: Optional associated process event.
        dns: Optional associated DNS event.
    """

    event_id: str
    time: int
    primary_modality: Modality
    auth: AuthEvent | None = None
    flow: FlowEvent | None = None
    proc: ProcEvent | None = None
    dns: DNSEvent | None = None

    def __post_init__(self) -> None:
        """Validate invariant timestamp and non-empty modalities."""
        if self.time < 0:
            raise ValueError(f"SecurityEvent timestamp cannot be negative: {self.time}")
        if self.auth is None and self.flow is None and self.proc is None and self.dns is None:
            raise ValueError("SecurityEvent must contain at least one concrete modality event")

    @property
    def day_index(self) -> int:
        """Return 0-based day index = floor(time / 86400)."""
        return time_to_day(self.time)

    @property
    def partition(self) -> SplitPartition:
        """Return Decision D4 chronological split partition."""
        return get_split_partition(self.time)

    @property
    def in_multimodal_window(self) -> bool:
        """Return True if event is within Days 0–14 (t < 1,296,000s)."""
        return is_in_multimodal_window(self.time)

    @property
    def modality_mask(self) -> ModalityMask:
        """Return explicit modality availability mask."""
        return ModalityMask(
            has_auth=self.auth is not None,
            has_flow=self.flow is not None,
            has_proc=self.proc is not None,
            has_dns=self.dns is not None,
        )

    # Chronological ordering support
    def __lt__(self, other: SecurityEvent) -> bool:
        if not isinstance(other, SecurityEvent):
            return NotImplemented
        if self.time != other.time:
            return self.time < other.time
        return self.event_id < other.event_id

    def __le__(self, other: SecurityEvent) -> bool:
        if not isinstance(other, SecurityEvent):
            return NotImplemented
        if self.time != other.time:
            return self.time < other.time
        return self.event_id <= other.event_id

    def __gt__(self, other: SecurityEvent) -> bool:
        if not isinstance(other, SecurityEvent):
            return NotImplemented
        if self.time != other.time:
            return self.time > other.time
        return self.event_id > other.event_id

    def __ge__(self, other: SecurityEvent) -> bool:
        if not isinstance(other, SecurityEvent):
            return NotImplemented
        if self.time != other.time:
            return self.time > other.time
        return self.event_id >= other.event_id

    @classmethod
    def from_auth(
        cls,
        auth: AuthRecord | AuthEvent,
        event_id: str | None = None,
    ) -> SecurityEvent:
        """Factory constructor from an authentication record or event."""
        event = auth if isinstance(auth, AuthEvent) else AuthEvent.from_record(auth)
        eid = (
            event_id
            or f"auth_{event.time}_{event.src_user}_{event.src_computer}_{event.dst_computer}"
        )
        return cls(
            event_id=eid,
            time=event.time,
            primary_modality=Modality.AUTH,
            auth=event,
        )

    @classmethod
    def from_flow(
        cls,
        flow: FlowRecord | FlowEvent,
        event_id: str | None = None,
    ) -> SecurityEvent:
        """Factory constructor from a network flow record or event."""
        event = flow if isinstance(flow, FlowEvent) else FlowEvent.from_record(flow)
        eid = (
            event_id
            or f"flow_{event.time}_{event.src_computer}_{event.dst_computer}_{event.dst_port}"
        )
        return cls(
            event_id=eid,
            time=event.time,
            primary_modality=Modality.FLOW,
            flow=event,
        )

    @classmethod
    def from_proc(
        cls,
        proc: ProcRecord | ProcEvent,
        event_id: str | None = None,
    ) -> SecurityEvent:
        """Factory constructor from a process record or event."""
        event = proc if isinstance(proc, ProcEvent) else ProcEvent.from_record(proc)
        eid = (
            event_id
            or f"proc_{event.time}_{event.user}_{event.computer}_{event.process}_{event.event_type}"
        )
        return cls(
            event_id=eid,
            time=event.time,
            primary_modality=Modality.PROC,
            proc=event,
        )

    @classmethod
    def from_dns(
        cls,
        dns: DnsRecord | DNSEvent,
        event_id: str | None = None,
    ) -> SecurityEvent:
        """Factory constructor from a DNS record or event."""
        event = dns if isinstance(dns, DNSEvent) else DNSEvent.from_record(dns)
        eid = (
            event_id
            or f"dns_{event.time}_{event.src_computer}_{event.resolved_computer}"
        )
        return cls(
            event_id=eid,
            time=event.time,
            primary_modality=Modality.DNS,
            dns=event,
        )
