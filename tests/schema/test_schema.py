"""Targeted unit tests for canonical schemas, entities, events, and modality masks."""

from __future__ import annotations

import pytest

from graphsentinel.ingestion.lanl.records import (
    AuthRecord,
    DnsRecord,
    FlowRecord,
    ProcRecord,
)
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


class TestEntityRepresentations:
    """Tests for User, Host, Process, and Service entity representations."""

    def test_user_domain_parsing(self) -> None:
        user_with_dom = User.from_raw("U123@DOM1")
        assert user_with_dom.user_id == "U123@DOM1"
        assert user_with_dom.domain == "DOM1"
        assert user_with_dom.account_name == "U123"
        assert str(user_with_dom) == "U123@DOM1"

        user_no_dom = User.from_raw("U456")
        assert user_no_dom.user_id == "U456"
        assert user_no_dom.domain is None
        assert user_no_dom.account_name == "U456"

    def test_host_representation(self) -> None:
        host = Host.from_raw("C1000")
        assert host.host_id == "C1000"
        assert str(host) == "C1000"

    def test_process_representation(self) -> None:
        proc = Process.from_raw("P16", "C1000")
        assert proc.process_name == "P16"
        assert proc.host_id == "C1000"
        assert str(proc) == "C1000:P16"

    def test_service_string_port_preservation(self) -> None:
        # String-prefixed non-numeric port
        service_alpha = Service.from_port("N10451", "C2000")
        assert service_alpha.port_id == "N10451"
        assert isinstance(service_alpha.port_id, str)
        assert str(service_alpha) == "C2000:N10451"

        # Standard numeric string port
        service_num = Service.from_port("389")
        assert service_num.port_id == "389"
        assert isinstance(service_num.port_id, str)
        assert str(service_num) == "389"

    def test_entity_immutability_and_hashing(self) -> None:
        user1 = User.from_raw("U100")
        user2 = User.from_raw("U100")
        assert user1 == user2
        assert hash(user1) == hash(user2)

        with pytest.raises(AttributeError):
            user1.user_id = "U200"  # type: ignore[misc]


class TestEventConversionsAndProperties:
    """Tests for record-to-event conversions and canonical properties."""

    def test_auth_event_from_record(self) -> None:
        record = AuthRecord(
            time=150885,
            src_user="U123@DOM1",
            dst_user="U123@DOM1",
            src_computer="C17693",
            dst_computer="C1000",
            auth_type="NTLM",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        )
        event = AuthEvent.from_record(record)
        assert event.time == 150885
        assert event.src_user == "U123@DOM1"
        assert event.primary_key == (150885, "U123@DOM1", "C17693", "C1000")
        assert event.is_logon is True
        assert event.is_success is True
        assert event.is_network_logon is True
        assert event.source_user_entity.account_name == "U123"
        assert event.destination_host_entity.host_id == "C1000"

    def test_flow_event_preserves_string_ports_and_duration(self) -> None:
        record = FlowRecord(
            time=100,
            duration=30,
            src_computer="C1000",
            src_port="N500",
            dst_computer="C2000",
            dst_port="389",
            protocol=6,
            packet_count=15,
            byte_count=1200,
        )
        event = FlowEvent.from_record(record)
        assert event.time == 100
        assert event.duration == 30
        assert event.end_time == 130
        assert event.src_port == "N500"
        assert isinstance(event.src_port, str)
        assert event.dst_port == "389"
        assert isinstance(event.dst_port, str)
        assert event.source_host_entity.host_id == "C1000"
        assert event.destination_service_entity.port_id == "389"

    def test_proc_event_from_record(self) -> None:
        record_start = ProcRecord(
            time=500,
            user="U55",
            computer="C1000",
            process="P16",
            event_type="Start",
        )
        event_start = ProcEvent.from_record(record_start)
        assert event_start.is_start is True
        assert event_start.is_end is False
        assert event_start.process_entity.process_name == "P16"

        record_end = ProcRecord(
            time=600,
            user="U55",
            computer="C1000",
            process="P16",
            event_type="End",
        )
        event_end = ProcEvent.from_record(record_end)
        assert event_end.is_start is False
        assert event_end.is_end is True

    def test_dns_event_from_record(self) -> None:
        record = DnsRecord(
            time=42,
            src_computer="C1000",
            resolved_computer="C2000",
        )
        event = DNSEvent.from_record(record)
        assert event.time == 42
        assert event.source_host_entity.host_id == "C1000"
        assert event.resolved_host_entity.host_id == "C2000"


class TestSecurityEventAndModalityMask:
    """Tests for unified SecurityEvent and explicit modality availability masks."""

    def test_single_modality_security_event(self) -> None:
        auth_record = AuthRecord(
            time=1000,
            src_user="U1",
            dst_user="U1",
            src_computer="C1",
            dst_computer="C2",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        )
        sec_event = SecurityEvent.from_auth(auth_record)
        assert sec_event.time == 1000
        assert sec_event.primary_modality == Modality.AUTH
        assert sec_event.auth is not None
        assert sec_event.flow is None
        assert sec_event.proc is None
        assert sec_event.dns is None

        mask = sec_event.modality_mask
        assert mask.has_auth is True
        assert mask.has_flow is False
        assert mask.has_proc is False
        assert mask.as_trimodal_tuple == (1, 0, 0)
        assert mask.is_trimodal is False
        assert mask.active_modalities_count == 1

    def test_multimodal_security_event_mask(self) -> None:
        auth = AuthEvent(
            time=2000,
            src_user="U1",
            dst_user="U1",
            src_computer="C1",
            dst_computer="C2",
            auth_type="NTLM",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        )
        flow = FlowEvent(
            time=2000,
            duration=5,
            src_computer="C1",
            src_port="445",
            dst_computer="C2",
            dst_port="445",
            protocol=6,
            packet_count=10,
            byte_count=500,
        )
        proc = ProcEvent(
            time=2000,
            user="U1",
            computer="C2",
            process="P1",
            event_type="Start",
        )
        sec_event = SecurityEvent(
            event_id="multi_2000_1",
            time=2000,
            primary_modality=Modality.AUTH,
            auth=auth,
            flow=flow,
            proc=proc,
        )
        mask = sec_event.modality_mask
        assert isinstance(mask, ModalityMask)
        assert mask.has_auth is True
        assert mask.has_flow is True
        assert mask.has_proc is True
        assert mask.as_trimodal_tuple == (1, 1, 1)
        assert mask.is_trimodal is True
        assert mask.active_modalities_count == 3

    def test_empty_event_raises_error(self) -> None:
        with pytest.raises(ValueError, match="at least one concrete modality"):
            SecurityEvent(
                event_id="invalid",
                time=100,
                primary_modality=Modality.AUTH,
            )

    def test_negative_timestamp_raises_error(self) -> None:
        auth = AuthEvent(
            time=-5,
            src_user="U1",
            dst_user="U1",
            src_computer="C1",
            dst_computer="C2",
            auth_type="?",
            logon_type="?",
            orientation="LogOn",
            result="Success",
        )
        with pytest.raises(ValueError, match="negative"):
            SecurityEvent(
                event_id="invalid",
                time=-5,
                primary_modality=Modality.AUTH,
                auth=auth,
            )


class TestEnums:
    """Tests for schema enumeration types."""

    def test_enum_values(self) -> None:
        assert Modality.AUTH == "auth"
        assert Modality.FLOW == "flow"
        assert Modality.PROC == "proc"
        assert Modality.DNS == "dns"

        assert SplitPartition.TRAIN == "train"
        assert SplitPartition.VAL == "val"
        assert SplitPartition.TEST == "test"
        assert SplitPartition.OUT_OF_WINDOW == "out_of_window"

        assert LogonType.NETWORK == "Network"
        assert LogonType.UNKNOWN == "?"

        assert Orientation.LOGON == "LogOn"
        assert Orientation.LOGOFF == "LogOff"

        assert AuthResult.SUCCESS == "Success"
        assert AuthResult.FAIL == "Fail"

        assert ProcessEventType.START == "Start"
        assert ProcessEventType.END == "End"

        assert ProtocolType.TCP == 6
        assert ProtocolType.UDP == 17

