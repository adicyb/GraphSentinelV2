"""Entity reference definitions (User, Host, Process, Service) across modalities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class User:
    """Canonical User identity entity.

    Attributes:
        user_id: Full user account identifier (e.g. 'U123@DOM1' or 'U123').
        domain: Domain component if specified (e.g. 'DOM1'), or None.
    """

    user_id: str
    domain: str | None = None

    @classmethod
    def from_raw(cls, user_str: str) -> User:
        """Create a User entity from raw telemetry account string."""
        if "@" in user_str:
            parts = user_str.split("@", 1)
            return cls(user_id=user_str, domain=parts[1] if parts[1] else None)
        return cls(user_id=user_str, domain=None)

    @property
    def account_name(self) -> str:
        """Return the account name without domain prefix/suffix."""
        if "@" in self.user_id:
            return self.user_id.split("@", 1)[0]
        return self.user_id

    def __str__(self) -> str:
        return self.user_id


@dataclass(frozen=True, slots=True)
class Host:
    """Canonical Host computer endpoint entity.

    Attributes:
        host_id: Computer identifier string (e.g. 'C1000').
        ip_address: Optional IP address string where supported.
    """

    host_id: str
    ip_address: str | None = None

    @classmethod
    def from_raw(cls, host_str: str) -> Host:
        """Create a Host entity from raw computer string."""
        return cls(host_id=host_str.strip(), ip_address=None)

    def __str__(self) -> str:
        return self.host_id


@dataclass(frozen=True, slots=True)
class Process:
    """Canonical Process entity on an endpoint host.

    In LANL telemetry, processes are represented by executable name tokens
    (e.g. 'P16'), without numeric operating system PIDs.

    Attributes:
        process_name: Process executable identifier (e.g. 'P16').
        host_id: Host endpoint on which process runs.
    """

    process_name: str
    host_id: str

    @classmethod
    def from_raw(cls, process_str: str, host_str: str) -> Process:
        """Create a Process entity from process token and host identifier."""
        return cls(process_name=process_str.strip(), host_id=host_str.strip())

    def __str__(self) -> str:
        return f"{self.host_id}:{self.process_name}"


@dataclass(frozen=True, slots=True)
class Service:
    """Canonical Service or destination port entity.

    Port identifiers must be preserved strictly as strings (e.g. '389', 'N10451')
    to prevent string-prefixed port corruption.

    Attributes:
        port_id: Port identifier string.
        service_name: Optional human-readable service name (e.g. 'LDAP').
        host_id: Optional destination host identifier hosting the service.
    """

    port_id: str
    service_name: str | None = None
    host_id: str | None = None

    @classmethod
    def from_port(cls, port_str: str, host_id: str | None = None) -> Service:
        """Create a Service entity preserving string port formatting."""
        return cls(port_id=str(port_str).strip(), host_id=host_id)

    def __str__(self) -> str:
        if self.host_id:
            return f"{self.host_id}:{self.port_id}"
        return self.port_id
