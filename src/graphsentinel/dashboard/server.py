"""Local read-only HTTP server and Jinja2 renderer for GraphSentinel dashboard.

Milestone 1 serves Security Overview (``/``), Alert Explorer (``/alerts``), and
health metadata (``/healthz``) over Python's standard-library
``ThreadingHTTPServer`` bound strictly to loopback by default.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import jinja2

from graphsentinel.dashboard.loader import (
    ALLOWED_BUDGETS,
    ALLOWED_CHAIN_SORTS,
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    AlertFilterQuery,
    ChainDetailView,
    ChainEventRef,
    ChainFilterQuery,
    DashboardDataStore,
    DashboardUsageError,
)
from graphsentinel.dashboard.visualizations import (
    build_attack_chain_svg,
    build_causal_subgraph_svg,
    build_daily_distribution_svg,
)

logger = logging.getLogger(__name__)

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    (
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'none'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Cache-Control", "no-store"),
)


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` resolves statically to a local loopback address."""
    norm = host.strip().lower()
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def validate_bind_host(host: str, *, allow_nonlocal_bind: bool = False) -> str:
    """Validate HTTP bind host, rejecting non-loopback hosts unless explicitly authorized."""
    clean = host.strip()
    if not clean:
        raise DashboardUsageError("Dashboard bind host cannot be empty.")
    if not is_loopback_host(clean) and not allow_nonlocal_bind:
        raise DashboardUsageError(
            f"Refusing to bind dashboard server to non-loopback host '{clean}'. "
            "Use 127.0.0.1 / localhost or pass --allow-nonlocal-bind explicitly."
        )
    return clean


def create_jinja_env() -> jinja2.Environment:
    """Create strict autoescaping Jinja2 template environment."""
    return jinja2.Environment(
        loader=jinja2.PackageLoader("graphsentinel.dashboard", "templates"),
        autoescape=jinja2.select_autoescape(["html", "xml"], default_for_string=True),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _first_param(params: dict[str, list[str]], key: str, default: str = "") -> str:
    vals = params.get(key)
    if not vals:
        return default
    return str(vals[0])


def _try_parse_int(raw: str) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def _try_parse_finite_float(raw: str) -> float | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_alert_filter_query(
    query_string: str,
    *,
    default_page_size: int = DEFAULT_PAGE_SIZE,
) -> AlertFilterQuery:
    """Parse HTTP query parameters into a bounded ``AlertFilterQuery``."""
    params = parse_qs(query_string, keep_blank_values=False)
    search = _first_param(params, "search", "")
    day = _try_parse_int(_first_param(params, "day", ""))
    if day is not None and day < 0:
        day = None

    k_raw = _try_parse_int(_first_param(params, "k", ""))
    k_val = k_raw if k_raw in ALLOWED_BUDGETS else None

    min_score = _try_parse_finite_float(_first_param(params, "min_score", ""))

    cold_start = _first_param(params, "cold_start", "any").strip().lower()
    if cold_start not in ("any", "yes", "user", "src_host", "dst_host"):
        cold_start = "any"

    sort = _first_param(params, "sort", "rank").strip().lower()
    if sort not in ("rank", "anomaly_desc", "time_asc", "time_desc"):
        sort = "rank"

    page_raw = _try_parse_int(_first_param(params, "page", "1"))
    page = page_raw if page_raw is not None and page_raw >= 1 else 1

    ps_raw = _try_parse_int(_first_param(params, "page_size", str(default_page_size)))
    page_size = (
        max(1, min(ps_raw, MAX_PAGE_SIZE)) if ps_raw is not None else default_page_size
    )

    return AlertFilterQuery(
        search=search,
        day=day,
        k=k_val,
        min_score=min_score,
        cold_start=cold_start,
        sort=sort,
        page=page,
        page_size=page_size,
    )


def _build_page_url(query: AlertFilterQuery, target_page: int) -> str:
    """Build deterministic ``/alerts?...`` URL preserving active filters."""
    items: list[tuple[str, str]] = []
    if query.search:
        items.append(("search", query.search))
    if query.day is not None:
        items.append(("day", str(query.day)))
    if query.k is not None:
        items.append(("k", str(query.k)))
    if query.min_score is not None:
        items.append(("min_score", str(query.min_score)))
    if query.cold_start != "any":
        items.append(("cold_start", query.cold_start))
    if query.sort != "rank":
        items.append(("sort", query.sort))
    items.append(("page_size", str(query.page_size)))
    items.append(("page", str(max(1, target_page))))
    return f"/alerts?{urlencode(items)}"


def parse_chain_filter_query(
    query_string: str,
    *,
    default_page_size: int = DEFAULT_PAGE_SIZE,
) -> ChainFilterQuery:
    """Parse HTTP query parameters into a bounded ``ChainFilterQuery``."""
    params = parse_qs(query_string, keep_blank_values=False)
    search = _first_param(params, "search", "")
    link_type = _first_param(params, "link_type", "any").strip() or "any"

    min_ev_raw = _try_parse_int(_first_param(params, "min_events", ""))
    min_events = min_ev_raw if min_ev_raw is not None and min_ev_raw >= 1 else None

    sort = _first_param(params, "sort", "length_desc").strip().lower()
    if sort not in ALLOWED_CHAIN_SORTS:
        sort = "length_desc"

    page_raw = _try_parse_int(_first_param(params, "page", "1"))
    page = page_raw if page_raw is not None and page_raw >= 1 else 1

    ps_raw = _try_parse_int(_first_param(params, "page_size", str(default_page_size)))
    page_size = (
        max(1, min(ps_raw, MAX_PAGE_SIZE)) if ps_raw is not None else default_page_size
    )

    return ChainFilterQuery(
        search=search,
        link_type=link_type,
        min_events=min_events,
        sort=sort,
        page=page,
        page_size=page_size,
    )


def _build_chain_page_url(query: ChainFilterQuery, target_page: int) -> str:
    """Build deterministic ``/chains?...`` URL preserving active filters."""
    items: list[tuple[str, str]] = []
    if query.search:
        items.append(("search", query.search))
    if query.link_type != "any":
        items.append(("link_type", query.link_type))
    if query.min_events is not None:
        items.append(("min_events", str(query.min_events)))
    if query.sort != "length_desc":
        items.append(("sort", query.sort))
    items.append(("page_size", str(query.page_size)))
    items.append(("page", str(max(1, target_page))))
    return f"/chains?{urlencode(items)}"


def _format_shared_entities(raw_entities: Any) -> str:
    """Format chain-link ``shared_entities`` cleanly for HTML display."""
    if not isinstance(raw_entities, dict) or not raw_entities:
        return "—"
    parts: list[str] = []
    for key in sorted(raw_entities):
        val = raw_entities[key]
        if isinstance(val, (list, tuple, set)):
            items = [str(v) for v in val if v is not None and str(v) != ""]
            if items:
                parts.append(f"{key}: {', '.join(items)}")
        elif val is not None and str(val) != "":
            parts.append(f"{key}: {val}")
    return " · ".join(parts) if parts else "—"


def _resolve_chain_link_event_ref(
    events: tuple[ChainEventRef, ...],
    *,
    event_id: str,
    timestamp: Any,
    stream_seq: Any,
    rank: Any,
) -> tuple[int | None, str]:
    """Match a chain-link endpoint strictly against chain event members.

    Returns ``(resolved_stream_seq, status)`` where ``status`` is one of:
    - ``"resolved"``: unique member agrees with all supplied identity fields.
    - ``"ambiguous"``: multiple identical members match (requires explicit disambiguation).
    - ``"malformed"``: a supplied identity field is boolean, fractional, negative, or non-integer.
    - ``"contradictory"``: candidate members exist for ``event_id`` but conflict with supplied
      ``stream_seq``, ``timestamp``, or ``rank``.
    - ``"unresolved"``: no chain member matches ``event_id``.
    """
    parsed_checks: list[tuple[str, int]] = []
    for raw_val, ev_attr, min_val in (
        (stream_seq, "resolved_stream_seq", 0),
        (timestamp, "time", 0),
        (rank, "rank", 1),
    ):
        if raw_val is not None:
            if isinstance(raw_val, bool) or not isinstance(raw_val, int):
                return None, "malformed"
            if raw_val < min_val:
                return None, "malformed"
            parsed_checks.append((ev_attr, int(raw_val)))

    candidates = [ev for ev in events if ev.event_id == event_id]
    if not candidates:
        return None, "unresolved"

    matched = [
        ev
        for ev in candidates
        if all(getattr(ev, ev_attr) == expected for ev_attr, expected in parsed_checks)
    ]
    if len(matched) == 1:
        ev = matched[0]
        if ev.is_ambiguous_id or ev.resolved_stream_seq is None:
            return None, "ambiguous"
        return ev.resolved_stream_seq, "resolved"
    if len(matched) > 1:
        return None, "ambiguous"
    return None, "contradictory"


def _build_chain_link_rows(chain: ChainDetailView) -> tuple[dict[str, Any], ...]:
    """Prepare clickable, safely resolved table rows for ``chain_detail.html``."""
    rows: list[dict[str, Any]] = []
    for lnk in chain.links:
        from_id = str(lnk.get("from_event_id", ""))
        to_id = str(lnk.get("to_event_id", ""))
        from_seq, from_status = _resolve_chain_link_event_ref(
            chain.events,
            event_id=from_id,
            timestamp=lnk.get("from_time"),
            stream_seq=lnk.get("from_stream_seq"),
            rank=lnk.get("from_rank"),
        )
        to_seq, to_status = _resolve_chain_link_event_ref(
            chain.events,
            event_id=to_id,
            timestamp=lnk.get("to_time"),
            stream_seq=lnk.get("to_stream_seq"),
            rank=lnk.get("to_rank"),
        )
        rows.append(
            {
                "from_event_id": from_id,
                "from_stream_seq": from_seq,
                "from_status": from_status,
                "from_ambiguous": from_status == "ambiguous",
                "to_event_id": to_id,
                "to_stream_seq": to_seq,
                "to_status": to_status,
                "to_ambiguous": to_status == "ambiguous",
                "from_time": lnk.get("from_time"),
                "to_time": lnk.get("to_time"),
                "delta_t_seconds": lnk.get("delta_t_seconds"),
                "link_types": [str(x) for x in (lnk.get("link_types") or [])],
                "shared_entities_formatted": _format_shared_entities(lnk.get("shared_entities")),
            }
        )
    return tuple(rows)


class _BoundThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying read-only dashboard dependencies."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        store: DashboardDataStore,
        jinja_env: jinja2.Environment,
        default_page_size: int,
    ) -> None:
        self.store = store
        self.jinja_env = jinja_env
        self.default_page_size = default_page_size
        super().__init__(server_address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Read-only HTTP request handler supporting GET and HEAD only."""

    server: _BoundThreadingHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("dashboard %s - " + format, self.address_string(), *args)

    def _send_bytes(
        self,
        status: HTTPStatus,
        body: bytes,
        *,
        content_type: str,
        extra_headers: tuple[tuple[str, str], ...] = (),
        send_body: bool = True,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for k, v in _SECURITY_HEADERS:
            self.send_header(k, v)
        for k, v in extra_headers:
            self.send_header(k, v)
        self.end_headers()
        if send_body and body:
            self.wfile.write(body)

    def _render_html(
        self,
        template_name: str,
        context: dict[str, Any],
        *,
        status: HTTPStatus = HTTPStatus.OK,
        send_body: bool = True,
    ) -> None:
        tmpl = self.server.jinja_env.get_template(template_name)
        render_ctx = {
            "synthetic_demo": self.server.store.provenance.synthetic_demo,
            **context,
        }
        rendered = tmpl.render(**render_ctx).encode("utf-8")
        self._send_bytes(
            status,
            rendered,
            content_type="text/html; charset=utf-8",
            send_body=send_body,
        )

    def _render_error(
        self,
        status: HTTPStatus,
        *,
        title: str,
        message: str,
        extra_headers: tuple[tuple[str, str], ...] = (),
        send_body: bool = True,
    ) -> None:
        tmpl = self.server.jinja_env.get_template("error.html")
        rendered = tmpl.render(
            page_title=title,
            active_nav="",
            coverage_badge=self.server.store.provenance.coverage_badge,
            synthetic_demo=self.server.store.provenance.synthetic_demo,
            status_code=int(status),
            error_title=title,
            error_message=message,
        ).encode("utf-8")
        self._send_bytes(
            status,
            rendered,
            content_type="text/html; charset=utf-8",
            extra_headers=extra_headers,
            send_body=send_body,
        )

    def _serve_alert_detail(
        self,
        *,
        event_id: str,
        raw_stream_seq: str | None,
        send_body: bool,
    ) -> None:
        if not event_id:
            self._render_error(
                HTTPStatus.BAD_REQUEST,
                title="Missing Event ID",
                message="Provide non-empty 'event_id' to inspect an alert.",
                send_body=send_body,
            )
            return

        stream_seq: int | None = None
        if raw_stream_seq is not None and raw_stream_seq.strip() != "":
            stream_seq = _try_parse_int(raw_stream_seq)
            if stream_seq is None or stream_seq < 0:
                self._render_error(
                    HTTPStatus.BAD_REQUEST,
                    title="Invalid stream_seq",
                    message=(
                        "Parameter stream_seq must be a non-negative integer, "
                        f"got {raw_stream_seq!r}."
                    ),
                    send_body=send_body,
                )
                return

        store = self.server.store
        lookup = store.lookup_alert(event_id, stream_seq=stream_seq)
        if not lookup.found:
            self._render_error(
                HTTPStatus.NOT_FOUND,
                title="Alert Not Found",
                message=f"No loaded alert matches event_id={event_id!r}"
                + (f" and stream_seq={stream_seq}" if stream_seq is not None else "")
                + ".",
                send_body=send_body,
            )
            return

        if lookup.ambiguous or lookup.detail is None:
            self._render_html(
                "alert_detail.html",
                {
                    "page_title": f"Disambiguate {event_id}",
                    "active_nav": "alerts",
                    "coverage_badge": store.provenance.coverage_badge,
                    "lookup": lookup,
                    "detail": None,
                    "requested_event_id": event_id,
                    "causal_svg": "",
                },
                send_body=send_body,
            )
            return

        detail = lookup.detail
        exp = detail.explanation
        causal_ctx = exp.get("causal_graph_context") if exp is not None else None
        event_payload = (
            exp["event"]
            if exp is not None
            else {
                "time": detail.alert.time,
                "src_user": detail.alert.src_user,
                "src_computer": detail.alert.src_computer,
                "dst_computer": detail.alert.dst_computer,
            }
        )
        causal_svg = build_causal_subgraph_svg(causal_ctx, event_payload)
        self._render_html(
            "alert_detail.html",
            {
                "page_title": f"Alert {detail.alert.event_id}",
                "active_nav": "alerts",
                "coverage_badge": store.provenance.coverage_badge,
                "lookup": lookup,
                "detail": detail,
                "requested_event_id": event_id,
                "causal_svg": causal_svg,
            },
            send_body=send_body,
        )

    def _handle_read(self, *, send_body: bool) -> None:
        parsed = urlparse(self.path)
        path = parsed.path or "/"
        store = self.server.store

        if path == "/":
            overview = store.get_overview(preview_limit=10)
            daily_svg = build_daily_distribution_svg(overview.daily_summaries)
            self._render_html(
                "overview.html",
                {
                    "page_title": "Security Overview",
                    "active_nav": "overview",
                    "coverage_badge": store.provenance.coverage_badge,
                    "overview": overview,
                    "daily_chart_svg": daily_svg,
                },
                send_body=send_body,
            )
            return

        if path == "/alerts":
            query = parse_alert_filter_query(
                parsed.query,
                default_page_size=self.server.default_page_size,
            )
            result = store.query_alerts(query)
            self._render_html(
                "alerts.html",
                {
                    "page_title": "Alert Explorer",
                    "active_nav": "alerts",
                    "coverage_badge": store.provenance.coverage_badge,
                    "result": result,
                    "total_loaded": len(store.alerts),
                    "available_days": store.available_days(),
                    "allowed_budgets": ALLOWED_BUDGETS,
                    "page_url": lambda p: _build_page_url(result.query, p),
                },
                send_body=send_body,
            )
            return

        if path == "/alerts/detail":
            params = parse_qs(parsed.query, keep_blank_values=False)
            ev_id = _first_param(params, "event_id", "")
            raw_seq = _first_param(params, "stream_seq", "") or None
            self._serve_alert_detail(
                event_id=ev_id,
                raw_stream_seq=raw_seq,
                send_body=send_body,
            )
            return

        if path.startswith("/alerts/") and len(path) > len("/alerts/"):
            raw_id = path[len("/alerts/") :]
            ev_id = unquote(raw_id)
            params = parse_qs(parsed.query, keep_blank_values=False)
            raw_seq = _first_param(params, "stream_seq", "") or None
            self._serve_alert_detail(
                event_id=ev_id,
                raw_stream_seq=raw_seq,
                send_body=send_body,
            )
            return

        if path in ("/chains", "/chains/"):
            chain_query = parse_chain_filter_query(
                parsed.query,
                default_page_size=self.server.default_page_size,
            )
            chain_view = store.query_chains(chain_query)
            prev_url = (
                _build_chain_page_url(chain_view.query, chain_view.page - 1)
                if chain_view.has_prev
                else None
            )
            next_url = (
                _build_chain_page_url(chain_view.query, chain_view.page + 1)
                if chain_view.has_next
                else None
            )
            self._render_html(
                "chains.html",
                {
                    "page_title": "Attack Chains",
                    "active_nav": "chains",
                    "coverage_badge": store.provenance.coverage_badge,
                    "chain_view": chain_view,
                    "prev_url": prev_url,
                    "next_url": next_url,
                },
                send_body=send_body,
            )
            return

        if path.startswith("/chains/") and len(path) > len("/chains/"):
            chain_id = unquote(path[len("/chains/") :])
            chain = store.get_chain_detail(chain_id)
            if chain is None:
                self._render_error(
                    HTTPStatus.NOT_FOUND,
                    title="Attack Chain Not Found",
                    message=f"No correlative attack chain matches chain_id={chain_id!r}.",
                    send_body=send_body,
                )
                return
            self._render_html(
                "chain_detail.html",
                {
                    "page_title": f"Chain {chain.chain_id}",
                    "active_nav": "chains",
                    "coverage_badge": store.provenance.coverage_badge,
                    "chain": chain,
                    "chain_svg": build_attack_chain_svg(chain),
                    "link_rows": _build_chain_link_rows(chain),
                },
                send_body=send_body,
            )
            return

        if path == "/mitre":
            mitre_view = store.get_mitre_overview()
            self._render_html(
                "mitre.html",
                {
                    "page_title": "MITRE ATT&CK",
                    "active_nav": "mitre",
                    "coverage_badge": store.provenance.coverage_badge,
                    "mitre_view": mitre_view,
                },
                send_body=send_body,
            )
            return

        if path == "/provenance":
            prov_view = store.get_provenance_overview()
            self._render_html(
                "provenance.html",
                {
                    "page_title": "Model & Data Provenance",
                    "active_nav": "provenance",
                    "coverage_badge": store.provenance.coverage_badge,
                    "prov_view": prov_view,
                },
                send_body=send_body,
            )
            return

        if path == "/healthz":
            payload = json.dumps(store.health_payload(), sort_keys=True).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                payload,
                content_type="application/json; charset=utf-8",
                send_body=send_body,
            )
            return

        self._render_error(
            HTTPStatus.NOT_FOUND,
            title="Not Found",
            message=f"Route '{path}' does not exist on this read-only dashboard server.",
            send_body=send_body,
        )

    def _reject_mutating_method(self) -> None:
        self._render_error(
            HTTPStatus.METHOD_NOT_ALLOWED,
            title="Method Not Allowed",
            message=(
                f"HTTP method '{self.command}' is rejected: GraphSentinel dashboard is strictly "
                "read-only (GET and HEAD only)."
            ),
            extra_headers=(("Allow", "GET, HEAD"),),
            send_body=True,
        )

    def do_GET(self) -> None:
        self._handle_read(send_body=True)

    def do_HEAD(self) -> None:
        self._handle_read(send_body=False)

    def do_POST(self) -> None:
        self._reject_mutating_method()

    def do_PUT(self) -> None:
        self._reject_mutating_method()

    def do_PATCH(self) -> None:
        self._reject_mutating_method()

    def do_DELETE(self) -> None:
        self._reject_mutating_method()

    def do_OPTIONS(self) -> None:
        self._reject_mutating_method()

    def do_TRACE(self) -> None:
        self._reject_mutating_method()


class DashboardServer:
    """Lifecycle wrapper around GraphSentinel's read-only local ``ThreadingHTTPServer``."""

    def __init__(
        self,
        store: DashboardDataStore,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        default_page_size: int = DEFAULT_PAGE_SIZE,
        allow_nonlocal_bind: bool = False,
    ) -> None:
        if port < 0 or port > 65535:
            raise DashboardUsageError(f"Port must be in range 0..65535, got {port}.")
        if default_page_size < 1 or default_page_size > MAX_PAGE_SIZE:
            raise DashboardUsageError(
                f"Page size must be in range 1..{MAX_PAGE_SIZE}, got {default_page_size}."
            )
        bound_host = validate_bind_host(host, allow_nonlocal_bind=allow_nonlocal_bind)
        jinja_env = create_jinja_env()
        self.store = store
        self._httpd = _BoundThreadingHTTPServer(
            (bound_host, int(port)),
            store=store,
            jinja_env=jinja_env,
            default_page_size=int(default_page_size),
        )
        self.host = str(self._httpd.server_address[0])
        self.port = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        """Return base local HTTP URL."""
        host_fmt = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host_fmt}:{self.port}"

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        """Block serving read-only requests until ``shutdown()`` or interrupt."""
        self._httpd.serve_forever(poll_interval=poll_interval)

    def shutdown(self) -> None:
        """Signal running ``serve_forever()`` loop to stop."""
        self._httpd.shutdown()

    def server_close(self) -> None:
        """Close the listening socket cleanly."""
        self._httpd.server_close()

    def __enter__(self) -> DashboardServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.server_close()
