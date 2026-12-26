"""Deterministic server-side SVG visualization builders for GraphSentinel dashboard.

Milestone 1 implements the Daily Alert Distribution SVG bar chart using pure
Python string formatting and strict XML escaping (zero external CDNs, zero
browser-side JavaScript execution).
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

from graphsentinel.dashboard.loader import ChainDetailView, DayAlertSummary


def _esc(value: object) -> str:
    """Escape any dynamic value safely for SVG/XML attribute and text context."""
    return html.escape(str(value), quote=True)


def _short_label(text: str, max_len: int = 18) -> str:
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 1]}..."


def build_daily_distribution_svg(daily_summaries: Sequence[DayAlertSummary]) -> str:
    """Render a deterministic dark-themed SVG chart of daily alert counts.

    Args:
        daily_summaries: Sequence of daily alert aggregations sorted by ``day_index``.

    Returns:
        Self-contained inline ``<svg>`` markup safe for embedding inside Jinja2 templates.
    """
    width = 780
    height = 240
    pad_left = 54
    pad_right = 20
    pad_top = 24
    pad_bottom = 44
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    if not daily_summaries:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="soc-svg" role="img" '
            'aria-label="Daily alert distribution empty chart">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1422" '
            'stroke="#1f2a3c" stroke-width="1" />'
            f'<text x="{width // 2}" y="{height // 2 - 8}" text-anchor="middle" '
            'fill="#94a3b8" font-size="14" font-family="ui-sans-serif, system-ui, sans-serif">'
            "No daily alert distribution available"
            "</text>"
            f'<text x="{width // 2}" y="{height // 2 + 16}" text-anchor="middle" '
            'fill="#64748b" font-size="12" font-family="ui-monospace, monospace">'
            "Load alerts_top&lt;K&gt;.jsonl or Phase 7.3 explanations JSON to render daily bars"
            "</text>"
            "</svg>"
        )

    max_count = max(max(d.count for d in daily_summaries), 1)
    n = len(daily_summaries)
    slot_w = plot_w / n
    bar_w = max(8.0, min(52.0, slot_w * 0.62))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="soc-svg" role="img" '
        'aria-label="Daily alert distribution bar chart">',
        "<defs>",
        '<linearGradient id="gsBarGrad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#38bdf8" />',
        '<stop offset="100%" stop-color="#0284c7" stop-opacity="0.75" />',
        "</linearGradient>",
        '<linearGradient id="gsTop50Grad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#f59e0b" />',
        '<stop offset="100%" stop-color="#d97706" stop-opacity="0.85" />',
        "</linearGradient>",
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1422" '
        'stroke="#1f2a3c" stroke-width="1" />',
    ]

    # Horizontal gridlines at 0%, 25%, 50%, 75%, 100%
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_top + plot_h * (1.0 - frac)
        tick_val = round(max_count * frac)
        stroke = "#334155" if frac == 0.0 else "#1e293b"
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" '
            f'font-size="10" font-family="ui-monospace, monospace">{tick_val}</text>'
        )

    # Legend
    parts.append(
        f'<rect x="{width - 210}" y="8" width="10" height="10" rx="2" fill="#38bdf8" />'
        f'<text x="{width - 195}" y="17" fill="#94a3b8" font-size="10" '
        'font-family="ui-sans-serif, system-ui, sans-serif">Total Alerts</text>'
        f'<rect x="{width - 115}" y="8" width="10" height="10" rx="2" fill="#f59e0b" />'
        f'<text x="{width - 100}" y="17" fill="#94a3b8" font-size="10" '
        'font-family="ui-sans-serif, system-ui, sans-serif">Top-50 Subset</text>'
    )

    for idx, day in enumerate(daily_summaries):
        cx = pad_left + slot_w * (idx + 0.5)
        bar_x = cx - bar_w / 2.0
        total_h = (day.count / max_count) * plot_h
        bar_y = pad_top + plot_h - total_h
        top50_h = (day.top50_count / max_count) * plot_h
        top50_y = pad_top + plot_h - top50_h

        tooltip = _esc(
            f"Day {day.day_index}: total={day.count}, top50={day.top50_count}, "
            f"top100={day.top100_count}, max_anomaly={day.max_anomaly_score:.4f}"
        )
        href = _esc(f"/alerts?day={day.day_index}")
        parts.append(f'<a href="{href}">')
        parts.append(f"<title>{tooltip}</title>")
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{total_h:.1f}" '
            'rx="3" fill="url(#gsBarGrad)" />'
        )
        if day.top50_count > 0:
            parts.append(
                f'<rect x="{bar_x:.1f}" y="{top50_y:.1f}" width="{bar_w:.1f}" '
                f'height="{top50_h:.1f}" rx="2" fill="url(#gsTop50Grad)" opacity="0.88" />'
            )
        if total_h >= 16 or n <= 12:
            label_y = max(pad_top + 10.0, bar_y - 4.0)
            parts.append(
                f'<text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" fill="#cbd5e1" '
                f'font-size="10" font-family="ui-monospace, monospace">{day.count}</text>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 18}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="11" font-family="ui-monospace, monospace">D{_esc(day.day_index)}</text>'
        )
        parts.append("</a>")

    parts.append("</svg>")
    return "".join(parts)


def build_causal_subgraph_svg(
    causal_ctx: Mapping[str, Any] | None,
    event: Mapping[str, Any],
) -> str:
    """Render deterministic pre-update causal subgraph SVG for one alert.

    Never renders invented edges when ``causal_ctx`` is missing or ``available=False``.
    """
    width = 820
    height = 340
    t_alert = int(event.get("time", 0))

    if causal_ctx is None or not bool(causal_ctx.get("available", False)):
        status_txt = (
            str(causal_ctx.get("status", "unavailable"))
            if isinstance(causal_ctx, Mapping)
            else "unavailable_no_explanation"
        )
        reason_txt = (
            str(causal_ctx.get("reason") or "Causal graph state is unavailable.")
            if isinstance(causal_ctx, Mapping)
            else "No Phase 7.3 explanation loaded for this alert."
        )
        return (
            f'<svg viewBox="0 0 {width} 170" class="soc-svg" role="img" '
            'aria-label="Causal subgraph unavailable">'
            f'<rect x="0" y="0" width="{width}" height="170" rx="8" fill="#0d1422" '
            'stroke="#475569" stroke-dasharray="5,4" stroke-width="1" />'
            f'<text x="{width // 2}" y="72" text-anchor="middle" fill="#f59e0b" '
            'font-size="13" font-weight="bold" font-family="ui-monospace, monospace">'
            f"CAUSAL SUBGRAPH UNAVAILABLE ({_esc(status_txt)})</text>"
            f'<text x="{width // 2}" y="98" text-anchor="middle" fill="#94a3b8" '
            'font-size="11" font-family="ui-sans-serif, system-ui, sans-serif">'
            f"{_esc(_short_label(reason_txt, 96))}</text>"
            "</svg>"
        )

    subgraph = causal_ctx.get("subgraph") or {}
    all_edges = list(subgraph.get("edges") or [])
    max_render = 36
    render_edges = all_edges[:max_render]
    truncated_flag = bool(subgraph.get("truncated", False)) or len(all_edges) > len(render_edges)

    q_user = str(event["src_user"])
    q_src = str(event["src_computer"])
    q_dst = str(event["dst_computer"])

    # Collect deterministic node list grouped by type: left=USER, right=HOST
    user_nodes: list[tuple[str, str]] = [("USER", q_user)]
    host_nodes: list[tuple[str, str]] = [("HOST", q_src)]
    if q_dst != q_src:
        host_nodes.append(("HOST", q_dst))

    seen_users = {q_user}
    seen_hosts = {q_src, q_dst}
    normalized_edges: list[dict[str, Any]] = []
    for e in render_edges:
        rel_name = str(e.get("relation", ""))
        st = str(
            e.get("src_type")
            or ("user" if ("logon_to" in rel_name or "originates_at" in rel_name) else "host")
        )
        se = str(e.get("src_entity") or e.get("src", "?"))
        dt = str(e.get("dst_type") or "host")
        de = str(e.get("dst_entity") or e.get("dst", "?"))
        normalized_edges.append(
            {
                "relation": rel_name,
                "src_type": st,
                "src_entity": se,
                "dst_type": dt,
                "dst_entity": de,
                "hop_distance": int(e.get("hop_distance", 1)),
                "recurrence_count": int(e.get("recurrence_count", 1)),
                "first_seen": e.get("first_seen"),
                "last_seen": e.get("last_seen"),
            }
        )
        if st == "user" and se not in seen_users:
            seen_users.add(se)
            user_nodes.append(("USER", se))
        elif st == "host" and se not in seen_hosts:
            seen_hosts.add(se)
            host_nodes.append(("HOST", se))
        if dt == "user" and de not in seen_users:
            seen_users.add(de)
            user_nodes.append(("USER", de))
        elif dt == "host" and de not in seen_hosts:
            seen_hosts.add(de)
            host_nodes.append(("HOST", de))

    max_rows = max(len(user_nodes), len(host_nodes), 3)
    dyn_h = max(height, 96 + max_rows * 44)
    node_pos: dict[tuple[str, str], tuple[float, float]] = {}

    u_step = (dyn_h - 90) / max(len(user_nodes), 1)
    for idx, (_nt, name) in enumerate(user_nodes):
        node_pos[("user", name)] = (175.0, 72.0 + (idx + 0.5) * u_step)

    h_step = (dyn_h - 90) / max(len(host_nodes), 1)
    for idx, (_nt, name) in enumerate(host_nodes):
        x_h = 460.0 if (idx % 2 == 0 and len(host_nodes) > 2) else 655.0
        if name == q_src:
            x_h = 450.0
        elif name == q_dst:
            x_h = 670.0
        node_pos[("host", name)] = (x_h, 72.0 + (idx + 0.5) * h_step)

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {dyn_h}" class="soc-svg" role="img" '
        f'aria-label="Causal pre-alert subgraph strictly prior to t={t_alert}">',
        "<defs>",
        '<marker id="gsArrowCyan" markerWidth="8" markerHeight="6" refX="7" refY="3" '
        'orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#38bdf8" /></marker>',
        '<marker id="gsArrowTeal" markerWidth="8" markerHeight="6" refX="7" refY="3" '
        'orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#10b981" /></marker>',
        '<marker id="gsArrowAmber" markerWidth="8" markerHeight="6" refX="7" refY="3" '
        'orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#f59e0b" /></marker>',
        '<marker id="gsArrowQuery" markerWidth="8" markerHeight="6" refX="7" refY="3" '
        'orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#ef4444" /></marker>',
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{dyn_h}" rx="8" fill="#0d1422" '
        'stroke="#1f2a3c" stroke-width="1" />',
        '<text x="16" y="22" fill="#94a3b8" font-size="11" font-family="ui-monospace, monospace">'
        f"STRICT PRE-ALERT BOUNDARY: t &lt; {t_alert}s · "
        f"EDGES SHOWN: {len(render_edges)}/{len(all_edges)}"
        f'{" (TRUNCATED)" if truncated_flag else ""}</text>',
        f'<text x="{width - 16}" y="22" text-anchor="end" fill="#64748b" font-size="10" '
        'font-family="ui-sans-serif, system-ui, sans-serif">'
        "Cyan=R1 logon_to · Green=R2 originates_at · Amber=R3 communicates_with · "
        "Red Dashed=Scored Event (not committed)</text>",
    ]

    rel_style = {
        "logon_to": ("#38bdf8", "gsArrowCyan"),
        "originates_at": ("#10b981", "gsArrowTeal"),
        "communicates_with": ("#f59e0b", "gsArrowAmber"),
    }

    # Draw historical causal edges strictly < t_alert
    for idx, e in enumerate(normalized_edges):
        src_p = node_pos.get((str(e["src_type"]), str(e["src_entity"])))
        dst_p = node_pos.get((str(e["dst_type"]), str(e["dst_entity"])))
        if src_p is None or dst_p is None:
            continue
        color, marker = rel_style.get(str(e["relation"]), ("#64748b", "gsArrowCyan"))
        dash = ' stroke-dasharray="4,3"' if int(e.get("hop_distance", 1)) == 2 else ""
        bend = ((idx % 5) - 2) * 14.0
        mx = (src_p[0] + dst_p[0]) / 2.0
        my = (src_p[1] + dst_p[1]) / 2.0 + bend
        tip = _esc(
            f"{e['relation']}: {e['src_entity']} -> {e['dst_entity']} | "
            f"hop={e['hop_distance']}, count={e['recurrence_count']}, "
            f"first_seen={e['first_seen']}, last_seen={e['last_seen']}"
        )
        parts.append("<g>")
        parts.append(f"<title>{tip}</title>")
        if src_p == dst_p:
            parts.append(
                f'<path d="M {src_p[0]:.1f} {src_p[1] - 12:.1f} '
                f'C {src_p[0] - 40:.1f} {src_p[1] - 45:.1f}, '
                f'{src_p[0] + 40:.1f} {src_p[1] - 45:.1f}, {src_p[0]:.1f} {src_p[1] - 12:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.6"{dash} '
                f'marker-end="url(#{marker})" />'
            )
        else:
            parts.append(
                f'<path d="M {src_p[0]:.1f} {src_p[1]:.1f} '
                f'Q {mx:.1f} {my:.1f} {dst_p[0]:.1f} {dst_p[1]:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.7" opacity="0.88"{dash} '
                f'marker-end="url(#{marker})" />'
            )
        parts.append("</g>")

    # Draw dashed red query-event edges (explicitly NOT part of pre-update history)
    pu = node_pos.get(("user", q_user))
    ps = node_pos.get(("host", q_src))
    pd = node_pos.get(("host", q_dst))
    if pu and pd:
        parts.append(
            f'<line x1="{pu[0]:.1f}" y1="{pu[1]:.1f}" x2="{pd[0]:.1f}" y2="{pd[1]:.1f}" '
            'stroke="#ef4444" stroke-width="1.8" stroke-dasharray="6,4" '
            'marker-end="url(#gsArrowQuery)"><title>'
            + _esc(f"Query R1 (t={t_alert}, scored pre-update): {q_user} -> {q_dst}")
            + "</title></line>"
        )
    if ps and pd and ps != pd:
        parts.append(
            f'<line x1="{ps[0]:.1f}" y1="{ps[1]:.1f}" x2="{pd[0]:.1f}" y2="{pd[1]:.1f}" '
            'stroke="#ef4444" stroke-width="1.5" stroke-dasharray="6,4" opacity="0.8" '
            'marker-end="url(#gsArrowQuery)"><title>'
            + _esc(f"Query R3 (t={t_alert}, scored pre-update): {q_src} -> {q_dst}")
            + "</title></line>"
        )

    # Render nodes cleanly on top of edges
    for (ntype, name), (nx, ny) in node_pos.items():
        is_query = (ntype == "user" and name == q_user) or (
            ntype == "host" and name in (q_src, q_dst)
        )
        fill = "#172554" if ntype == "user" else "#0f292e"
        stroke = "#ef4444" if is_query else ("#38bdf8" if ntype == "user" else "#10b981")
        role_tag = ""
        if ntype == "user" and name == q_user:
            role_tag = "QUERY USER: "
        elif ntype == "host" and name == q_src and name == q_dst:
            role_tag = "SRC/DST: "
        elif ntype == "host" and name == q_src:
            role_tag = "SRC: "
        elif ntype == "host" and name == q_dst:
            role_tag = "DST: "
        box_w = 152.0
        box_h = 30.0
        parts.append("<g>")
        parts.append(f"<title>{_esc(f'{ntype.upper()}: {name}')}</title>")
        parts.append(
            f'<rect x="{nx - box_w / 2:.1f}" y="{ny - box_h / 2:.1f}" '
            f'width="{box_w:.1f}" height="{box_h:.1f}" rx="6" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{"2.0" if is_query else "1.2"}" />'
        )
        parts.append(
            f'<text x="{nx:.1f}" y="{ny + 4:.1f}" text-anchor="middle" fill="#f8fafc" '
            'font-size="10.5" font-family="ui-monospace, monospace">'
            f"{_esc(_short_label(role_tag + name, 20))}</text>"
        )
        parts.append("</g>")

    if not render_edges:
        parts.append(
            f'<text x="{width // 2}" y="{dyn_h - 14}" text-anchor="middle" fill="#94a3b8" '
            'font-size="11" font-family="ui-sans-serif, system-ui, sans-serif">'
            "Zero historical neighbor edges observed prior to t_alert within window/hop bounds."
            "</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def _extract_chain_instance(ev: Any, idx: int) -> dict[str, Any]:
    """Extract per-instance event metadata preserving unique instance identity and stream_seq."""
    if hasattr(ev, "event_id"):
        eid = str(ev.event_id)
        t_val = int(ev.time)
        user = str(ev.src_user)
        src_h = str(ev.src_computer)
        dst_h = str(ev.dst_computer)
        nov = str(ev.r1_relationship_status)
        rank_val: int | None = int(ev.rank)
        seq_val: int | None = (
            int(ev.resolved_stream_seq)
            if ev.resolved_stream_seq is not None and not ev.is_ambiguous_id
            else None
        )
    else:
        eid = str(ev["event_id"])
        t_val = int(ev["time"])
        user = str(ev["src_user"])
        src_h = str(ev["src_computer"])
        dst_h = str(ev["dst_computer"])
        nov = str(ev.get("r1_relationship_status", "unknown_without_state"))
        raw_rank = ev.get("rank")
        rank_val = (
            int(raw_rank)
            if isinstance(raw_rank, int) and not isinstance(raw_rank, bool)
            else None
        )
        raw_seq = ev.get("stream_seq")
        seq_val = (
            int(raw_seq)
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
            else None
        )
    return {
        "idx": idx,
        "event_id": eid,
        "stream_seq": seq_val,
        "time": t_val,
        "rank": rank_val,
        "src_user": user,
        "src_computer": src_h,
        "dst_computer": dst_h,
        "r1_relationship_status": nov,
    }


def _resolve_chain_link_endpoint(
    instances: Sequence[dict[str, Any]],
    *,
    event_id: str,
    stream_seq: Any,
    time_val: Any,
    rank_val: Any,
) -> tuple[int | None, str | None]:
    """Resolve one chain link endpoint cleanly when every supplied field agrees.

    Checks ``event_id`` first, then verifies that any candidate matches all
    supplied identity fields among ``stream_seq``, ``time``, and ``rank`` so
    contradictory endpoint metadata never resolves silently to an arbitrary row.
    """
    candidates = [i for i, inst in enumerate(instances) if inst["event_id"] == event_id]
    if not candidates:
        return None, "unresolved endpoint"

    checks: list[tuple[str, int]] = []
    for key, raw_val in (
        ("stream_seq", stream_seq),
        ("time", time_val),
        ("rank", rank_val),
    ):
        if raw_val is not None:
            if isinstance(raw_val, bool) or not isinstance(raw_val, int):
                return None, f"invalid {key} identity field"
            checks.append((key, int(raw_val)))

    matched = [
        i
        for i in candidates
        if all(instances[i][field] == expected for field, expected in checks)
    ]
    if len(matched) == 1:
        return matched[0], None
    if len(matched) > 1:
        return None, "ambiguous duplicate endpoint"
    if isinstance(stream_seq, int) and not isinstance(stream_seq, bool):
        if any(instances[i]["stream_seq"] == int(stream_seq) for i in candidates):
            return None, "contradictory identity fields"
    return None, "unresolved endpoint"


def build_attack_chain_svg(chain: ChainDetailView | Mapping[str, Any]) -> str:
    """Render deterministic chronological relationship SVG preserving duplicate event instances."""
    if isinstance(chain, ChainDetailView):
        chain_id = chain.chain_id
        events = list(chain.events)
        links = list(chain.links)
    else:
        chain_id = str(chain.get("chain_id", "chain"))
        events = list(chain.get("events") or [])
        links = list(chain.get("links") or [])

    width = 840
    height = 280
    if not events:
        return (
            f'<svg viewBox="0 0 {width} 140" class="soc-svg" role="img" '
            f'aria-label="Empty attack chain {_esc(chain_id)}">'
            f'<rect x="0" y="0" width="{width}" height="140" rx="8" fill="#0d1422" '
            'stroke="#1f2a3c" stroke-width="1" />'
            f'<text x="{width // 2}" y="74" text-anchor="middle" fill="#94a3b8" '
            'font-size="13">No events in chain</text></svg>'
        )

    shown_events = events[:10]
    n = len(shown_events)
    margin_x = 85.0
    span_w = max(width - 2.0 * margin_x, 120.0)
    node_y = 150.0

    instances = [_extract_chain_instance(ev, idx) for idx, ev in enumerate(shown_events)]
    pos_by_idx: dict[int, tuple[float, float]] = {}
    for idx in range(n):
        x = (width / 2.0) if n == 1 else margin_x + (idx / (n - 1)) * span_w
        pos_by_idx[idx] = (x, node_y)

    # Resolve all links against unique event instances first so any omission note adjusts height.
    drawn_links: list[tuple[int, int, dict[str, Any]]] = []
    omitted_warnings: list[str] = []
    for lnk in links:
        fe = str(lnk["from_event_id"])
        te = str(lnk["to_event_id"])
        from_idx, from_err = _resolve_chain_link_endpoint(
            instances,
            event_id=fe,
            stream_seq=lnk.get("from_stream_seq"),
            time_val=lnk.get("from_time"),
            rank_val=lnk.get("from_rank"),
        )
        to_idx, to_err = _resolve_chain_link_endpoint(
            instances,
            event_id=te,
            stream_seq=lnk.get("to_stream_seq"),
            time_val=lnk.get("to_time"),
            rank_val=lnk.get("to_rank"),
        )
        if from_idx is None or to_idx is None:
            if len(events) > len(shown_events) and (
                from_err == "unresolved endpoint" or to_err == "unresolved endpoint"
            ):
                continue
            why = from_err or to_err or "ambiguous duplicate endpoint"
            omitted_warnings.append(f"{fe} -> {te} ({why})")
            continue
        drawn_links.append((from_idx, to_idx, lnk))

    extra_rows = int(bool(omitted_warnings)) + int(len(events) > len(shown_events))
    dyn_height = height + extra_rows * 18

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {dyn_height}" class="soc-svg" role="img" '
        f'aria-label="Attack chain {_esc(chain_id)} chronological relationship diagram">',
        "<defs>",
        '<marker id="gsChainArrow" markerWidth="8" markerHeight="6" refX="7" refY="3" '
        'orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#f59e0b" /></marker>',
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{dyn_height}" rx="8" fill="#0d1422" '
        'stroke="#1f2a3c" stroke-width="1" />',
        '<text x="16" y="22" fill="#f59e0b" font-size="11" font-weight="bold" '
        'font-family="ui-monospace, monospace">'
        f"CHAIN {_esc(chain_id)} · CORRELATIVE CANDIDATE ONLY · "
        f"CONFIRMED LATERAL MOVEMENT: FALSE</text>",
        f'<line x1="40" y1="{node_y:.1f}" x2="{width - 40}" y2="{node_y:.1f}" '
        'stroke="#1e293b" stroke-width="2" />',
    ]

    for arc_idx, (from_idx, to_idx, lnk) in enumerate(drawn_links):
        fe = str(lnk["from_event_id"])
        te = str(lnk["to_event_id"])
        p1 = pos_by_idx[from_idx]
        p2 = pos_by_idx[to_idx]
        above = arc_idx % 2 == 0
        arc_h = (42.0 + (arc_idx % 3) * 18.0) * (-1.0 if above else 1.0)
        mx = (p1[0] + p2[0]) / 2.0
        cy = node_y + arc_h
        ltypes = ", ".join(str(t) for t in (lnk.get("link_types") or []))
        dt = int(lnk.get("delta_t_seconds", 0))
        tip = _esc(f"E{from_idx + 1} ({fe}) -> E{to_idx + 1} ({te}) | delta_t={dt}s | {ltypes}")
        parts.append(
            f'<g data-link-from-idx="{from_idx}" data-link-to-idx="{to_idx}">'
        )
        parts.append(f"<title>{tip}</title>")
        parts.append(
            f'<path d="M {p1[0]:.1f} {p1[1] + (-14 if above else 14):.1f} '
            f'Q {mx:.1f} {cy:.1f} {p2[0]:.1f} {p2[1] + (-14 if above else 14):.1f}" '
            f'data-from-x="{p1[0]:.1f}" data-to-x="{p2[0]:.1f}" '
            'fill="none" stroke="#f59e0b" stroke-width="1.6" marker-end="url(#gsChainArrow)" />'
        )
        lbl_y = cy - 4.0 if above else cy + 12.0
        parts.append(
            f'<text x="{mx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="#cbd5e1" '
            'font-size="9.5" font-family="ui-monospace, monospace">'
            f"{_esc(_short_label(f'dt={dt}s ({ltypes})', 26))}</text>"
        )
        parts.append("</g>")

    for inst in instances:
        idx = int(inst["idx"])
        eid = str(inst["event_id"])
        t_val = int(inst["time"])
        seq_val = inst["stream_seq"]
        user = str(inst["src_user"])
        src_h = str(inst["src_computer"])
        dst_h = str(inst["dst_computer"])
        nov = str(inst["r1_relationship_status"])
        x, y = pos_by_idx[idx]
        stroke = (
            "#f59e0b"
            if nov == "first_seen_r1"
            else ("#38bdf8" if nov == "repeated_r1" else "#64748b")
        )
        seq_part = f" (seq={seq_val})" if seq_val is not None else ""
        tip = _esc(f"#{idx + 1} {eid}{seq_part} | t={t_val} | {user}: {src_h}->{dst_h} | R1={nov}")
        seq_attr = f' data-stream-seq="{seq_val}"' if seq_val is not None else ""
        parts.append(
            f'<g data-instance-idx="{idx}" data-event-id="{_esc(eid)}"{seq_attr}>'
        )
        parts.append(f"<title>{tip}</title>")
        parts.append(
            f'<rect x="{x - 54:.1f}" y="{y - 18:.1f}" width="108" height="36" rx="6" '
            f'fill="#162033" stroke="{stroke}" stroke-width="1.6" />'
        )
        head_txt = (
            f"E{idx + 1} · s{seq_val} · t={t_val}"
            if seq_val is not None
            else f"E{idx + 1} · t={t_val}"
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y - 2:.1f}" text-anchor="middle" fill="#f8fafc" '
            'font-size="9.5" font-family="ui-monospace, monospace">'
            f"{_esc(head_txt)}</text>"
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 11:.1f}" text-anchor="middle" fill="#94a3b8" '
            'font-size="9" font-family="ui-monospace, monospace">'
            f"{_esc(_short_label(f'{src_h}->{dst_h}', 16))}</text>"
        )
        parts.append("</g>")

    footer_y = dyn_height - 12
    if omitted_warnings:
        prefix = (
            "Ambiguous link omitted (not guessed)"
            if any("ambiguous" in w for w in omitted_warnings)
            else "Contradictory/unresolved link omitted (not guessed)"
        )
        warn_summary = "; ".join(omitted_warnings[:2])
        if len(omitted_warnings) > 2:
            warn_summary += f" (+{len(omitted_warnings) - 2} more)"
        parts.append(
            f'<text x="{width // 2}" y="{footer_y}" text-anchor="middle" fill="#ef4444" '
            'font-size="10" font-family="ui-monospace, monospace">'
            f"{prefix}: {_esc(_short_label(warn_summary, 78))}</text>"
        )
        footer_y -= 18

    if len(events) > len(shown_events):
        parts.append(
            f'<text x="{width // 2}" y="{footer_y}" text-anchor="middle" fill="#94a3b8" '
            'font-size="10.5" font-family="ui-monospace, monospace">'
            f"Showing first {len(shown_events)} of {len(events)} chronological chain events.</text>"
        )

    parts.append("</svg>")
    return "".join(parts)

