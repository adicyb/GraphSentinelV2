"""Integration smoke tests streaming real LANL raw datasets (auth, flows, proc, dns).

Reads the first 200,000 lines of each dataset file, verifying the structural invariant:
parsed + invalid == lines_read == 200,000.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ValidationReport  # noqa: E402
from graphsentinel.ingestion.lanl.auth import iter_auth  # noqa: E402
from graphsentinel.ingestion.lanl.dns import iter_dns  # noqa: E402
from graphsentinel.ingestion.lanl.flows import iter_flows  # noqa: E402
from graphsentinel.ingestion.lanl.proc import iter_proc  # noqa: E402

DATA_DIR = Path("data/raw/lanl")
pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def check_data_dir() -> Path:
    """Ensure data/raw/lanl directory and files exist before running integration tests."""
    if not DATA_DIR.exists():
        pytest.skip(f"Data directory missing: {DATA_DIR}")
    return DATA_DIR


def test_auth_real_data_sample(check_data_dir: Path) -> None:
    """Stream 200,000 lines from auth.txt.gz and verify report invariants."""
    auth_file = check_data_dir / "auth.txt.gz"
    if not auth_file.exists():
        pytest.skip(f"Telemetry file not found: {auth_file}")

    report = ValidationReport()
    count = 0
    for _line_no, _rec in iter_auth(auth_file, report=report, max_lines=200000):
        count += 1

    assert report.lines_read == 200000
    assert report.parsed + report.invalid == report.lines_read
    parse_rate = report.parsed / report.lines_read if report.lines_read > 0 else 0.0
    print(
        f"\n[Auth Sample] lines={report.lines_read}, parsed={report.parsed}, "
        f"invalid={report.invalid}, parse_rate={parse_rate:.4%}"
    )


def test_flows_real_data_sample(check_data_dir: Path) -> None:
    """Stream 200,000 lines from flows.txt.gz and verify report invariants."""
    flows_file = check_data_dir / "flows.txt.gz"
    if not flows_file.exists():
        pytest.skip(f"Telemetry file not found: {flows_file}")

    report = ValidationReport()
    count = 0
    for _line_no, _rec in iter_flows(flows_file, report=report, max_lines=200000):
        count += 1

    assert report.lines_read == 200000
    assert report.parsed + report.invalid == report.lines_read
    parse_rate = report.parsed / report.lines_read if report.lines_read > 0 else 0.0
    print(
        f"\n[Flows Sample] lines={report.lines_read}, parsed={report.parsed}, "
        f"invalid={report.invalid}, parse_rate={parse_rate:.4%}"
    )


def test_proc_real_data_sample(check_data_dir: Path) -> None:
    """Stream 200,000 lines from proc.txt.gz and verify report invariants."""
    proc_file = check_data_dir / "proc.txt.gz"
    if not proc_file.exists():
        pytest.skip(f"Telemetry file not found: {proc_file}")

    report = ValidationReport()
    count = 0
    for _line_no, _rec in iter_proc(proc_file, report=report, max_lines=200000):
        count += 1

    assert report.lines_read == 200000
    assert report.parsed + report.invalid == report.lines_read
    parse_rate = report.parsed / report.lines_read if report.lines_read > 0 else 0.0
    print(
        f"\n[Proc Sample] lines={report.lines_read}, parsed={report.parsed}, "
        f"invalid={report.invalid}, parse_rate={parse_rate:.4%}"
    )


def test_dns_real_data_sample(check_data_dir: Path) -> None:
    """Stream 200,000 lines from dns.txt.gz and verify report invariants."""
    dns_file = check_data_dir / "dns.txt.gz"
    if not dns_file.exists():
        pytest.skip(f"Telemetry file not found: {dns_file}")

    report = ValidationReport()
    count = 0
    for _line_no, _rec in iter_dns(dns_file, report=report, max_lines=200000):
        count += 1

    assert report.lines_read == 200000
    assert report.parsed + report.invalid == report.lines_read
    parse_rate = report.parsed / report.lines_read if report.lines_read > 0 else 0.0
    print(
        f"\n[Dns Sample] lines={report.lines_read}, parsed={report.parsed}, "
        f"invalid={report.invalid}, parse_rate={parse_rate:.4%}"
    )
