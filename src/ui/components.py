"""Pure HTML component builders with strict escaping for the Paris 2024 dashboard."""

from __future__ import annotations

import base64
import html
import math
from typing import Any, Mapping
from urllib.parse import urlparse


def _esc(value: Any, fallback: str = "Not reported") -> str:
    """Safely convert any value to escaped HTML text."""
    if value is None:
        return html.escape(fallback)
    if isinstance(value, float) and math.isnan(value):
        return html.escape(fallback)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return html.escape(fallback)
    return html.escape(text, quote=True)


def _is_missing_number(value: Any) -> bool:
    if value is None:
        return True
    try:
        num = float(value)
    except (TypeError, ValueError):
        return True
    return math.isnan(num) or math.isinf(num)


def _format_int(value: Any) -> str:
    if _is_missing_number(value):
        return "0"
    return f"{int(round(float(value))):,}"


def _format_metric(value: Any, unit: str = "", digits: int = 1) -> tuple[str, bool]:
    """Return formatted metric text and whether the value was missing."""
    if _is_missing_number(value):
        return "Not reported", True
    num = float(value)
    if num <= 0:
        return "Not reported", True
    if digits == 0:
        formatted = f"{int(round(num))}{unit}"
    else:
        formatted = f"{num:.{digits}f}{unit}"
    return formatted, False


def _monogram_data_uri(name: str, noc: str) -> str:
    """Build an inline SVG monogram data URI for missing or failed photos."""
    cleaned = [part[0].upper() for part in name.replace("-", " ").split() if part and part[0].isalnum()]
    initials = "".join(cleaned[:2]) or (noc[:2].upper() if noc else "OL")
    initials_esc = html.escape(initials, quote=True)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">'
        '<rect width="96" height="96" rx="8" fill="#E9F0F8"/>'
        '<rect x="1" y="1" width="94" height="94" rx="7" fill="none" stroke="#CBD7E8" stroke-width="2"/>'
        f'<text x="48" y="56" text-anchor="middle" font-family="Inter, Arial, sans-serif" '
        f'font-size="30" font-weight="700" fill="#0B4F9C">{initials_esc}</text>'
        "</svg>"
    )
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _safe_photo_url(raw_url: Any) -> str:
    """Allow only http/https image URLs; return empty string otherwise."""
    if raw_url is None:
        return ""
    if isinstance(raw_url, float) and math.isnan(raw_url):
        return ""
    url = str(raw_url).strip()
    if not url or url.lower() in {"nan", "none"}:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return html.escape(url, quote=True)


def render_masthead(model_version: str = "v1", status: str = "healthy") -> str:
    """Render the clean editorial masthead header."""
    badge = render_status_badge(status)
    ver_esc = _esc(model_version, "v1")
    return f"""
    <header class="p24-masthead">
      <div>
        <h1 class="p24-masthead-title">Paris 2024 Olympic Games Analytics &amp; MLOps</h1>
        <p class="p24-masthead-sub">
          Interactive athlete, schedule, and venue explorer paired with medal forecasting,
          sport DNA matching, drift checks, and experiment tracking.
        </p>
      </div>
      <div class="p24-masthead-meta">
        <span>Active model: <strong>{ver_esc}</strong></span>
        {badge}
      </div>
    </header>
    """


def render_section_head(title: str, subtitle: str = "") -> str:
    """Render a minimal section heading without eyebrows or section numbers."""
    sub_html = f"<p>{_esc(subtitle, '')}</p>" if subtitle else ""
    return f'<div class="p24-section-head"><h3>{_esc(title, "")}</h3>{sub_html}</div>'


def render_status_badge(status: str) -> str:
    """Render a compact status badge for healthy, warning, or drifted states."""
    norm = str(status or "healthy").strip().lower()
    if norm in {"healthy", "ok", "pass", "passed", "good"}:
        css_class = "status-healthy"
        label = "Healthy"
    elif norm in {"warning", "warn", "watch", "degrading"}:
        css_class = "status-warning"
        label = "Warning"
    elif norm in {"drifted", "alert", "fail", "failed", "critical", "error"}:
        css_class = "status-drifted"
        label = "Drifted" if norm in {"drifted", "alert", "critical"} else norm.title()
    else:
        css_class = "status-warning"
        label = norm.title()
    return (
        f'<span class="status-badge {css_class}">'
        f'<span class="status-badge-dot"></span>{html.escape(label)}'
        f"</span>"
    )


def render_kpi_strip(metrics_dict: Mapping[str, Any]) -> str:
    """Render the 5-card KPI strip: Athletes, Countries, Sports, Events, Total Medals."""
    items = [
        ("Athletes", metrics_dict.get("athletes", 0), metrics_dict.get("athletes_sub", ""), False),
        ("Countries", metrics_dict.get("countries", 0), metrics_dict.get("countries_sub", ""), False),
        ("Sports", metrics_dict.get("sports", 0), metrics_dict.get("sports_sub", ""), False),
        ("Events", metrics_dict.get("events", 0), metrics_dict.get("events_sub", ""), False),
        ("Total Medals", metrics_dict.get("total_medals", 0), metrics_dict.get("medals_sub", ""), True),
    ]
    cards = []
    for label, value, sub, accent in items:
        val_cls = "kpi-value kpi-value-accent" if accent else "kpi-value"
        sub_html = f'<p class="kpi-sub">{_esc(sub, "")}</p>' if sub else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<p class="kpi-label">{html.escape(label)}</p>'
            f'<p class="{val_cls}">{_format_int(value)}</p>'
            f"{sub_html}"
            f"</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def render_metric_cards(cards: list[tuple[str, str, str]], columns: int = 3) -> str:
    """Render a compact row of arbitrary escaped KPI cards."""
    grid_cls = "kpi-grid-4" if columns == 4 else "kpi-grid-3"
    html_cards = []
    for label, value, sub in cards:
        sub_html = f'<p class="kpi-sub">{_esc(sub, "")}</p>' if sub else ""
        html_cards.append(
            f'<div class="kpi-card">'
            f'<p class="kpi-label">{_esc(label, "")}</p>'
            f'<p class="kpi-value">{_esc(value, "N/A")}</p>'
            f"{sub_html}"
            f"</div>"
        )
    return f'<div class="{grid_cls}">{"".join(html_cards)}</div>'


def _read_row_field(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row:
            val = row[key]
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                return val
    return default


def render_athlete_card(row: Mapping[str, Any], subtitle_note: str = "") -> str:
    """Render a safe, XSS-escaped athlete profile card with SVG monogram fallback."""
    raw_name = _read_row_field(row, "name", "full_name", "name_short", default="Unknown Athlete")
    raw_noc = _read_row_field(row, "country_code", "noc", default="OLY")
    raw_country = _read_row_field(row, "country", "team", default="Not reported")
    raw_height = _read_row_field(row, "height_cm", "height")
    raw_weight = _read_row_field(row, "weight_kg", "weight")
    raw_age = _read_row_field(row, "age")
    raw_coach = _read_row_field(row, "coach", "coaches", default="Not reported")
    raw_disciplines = _read_row_field(row, "disciplines_str", "disciplines", "primary_discipline", "sport_family")
    raw_events = _read_row_field(row, "events_str", "events", "event")
    raw_photo = _read_row_field(row, "photo_url", "image_url", "photo")

    name_str = str(raw_name).strip() if raw_name is not None else "Unknown Athlete"
    noc_str = str(raw_noc).strip() if raw_noc is not None else "OLY"

    name_esc = _esc(name_str, "Unknown Athlete")
    noc_esc = _esc(noc_str, "OLY")
    country_esc = _esc(raw_country, "Not reported")
    coach_esc = _esc(raw_coach, "Not reported")
    disciplines_esc = _esc(raw_disciplines, "Not reported")
    events_esc = _esc(raw_events, "Not reported")

    height_txt, h_missing = _format_metric(raw_height, " cm", digits=0)
    weight_txt, w_missing = _format_metric(raw_weight, " kg", digits=1)
    age_txt, a_missing = _format_metric(raw_age, " yrs", digits=0)

    h_cls = "athlete-stat-val athlete-stat-missing" if h_missing else "athlete-stat-val"
    w_cls = "athlete-stat-val athlete-stat-missing" if w_missing else "athlete-stat-val"
    a_cls = "athlete-stat-val athlete-stat-missing" if a_missing else "athlete-stat-val"

    gold = int(_read_row_field(row, "gold", default=0) or 0)
    silver = int(_read_row_field(row, "silver", default=0) or 0)
    bronze = int(_read_row_field(row, "bronze", default=0) or 0)
    n_medals = int(_read_row_field(row, "n_medals", "medals", default=gold + silver + bronze) or 0)

    pills = []
    if gold > 0:
        pills.append(f'<span class="medal-pill medal-pill-gold">Gold: {gold}</span>')
    if silver > 0:
        pills.append(f'<span class="medal-pill medal-pill-silver">Silver: {silver}</span>')
    if bronze > 0:
        pills.append(f'<span class="medal-pill medal-pill-bronze">Bronze: {bronze}</span>')
    if not pills:
        if n_medals > 0:
            pills.append(f'<span class="medal-pill medal-pill-silver">Medals: {n_medals}</span>')
        else:
            pills.append('<span class="medal-pill medal-pill-none">No medal recorded</span>')

    fallback_uri = _monogram_data_uri(name_str, noc_str)
    photo_url = _safe_photo_url(raw_photo)
    if photo_url:
        # onerror swaps to embedded SVG monogram so broken icons never render
        avatar_html = (
            f'<img class="athlete-avatar" src="{photo_url}" alt="{name_esc}" '
            f'loading="lazy" referrerpolicy="no-referrer" '
            f'onerror="this.onerror=null;this.src=\'{fallback_uri}\';"/>'
        )
    else:
        avatar_html = f'<img class="athlete-avatar" src="{fallback_uri}" alt="{name_esc}"/>'

    note_html = (
        f'<div><strong>Match note:</strong> {_esc(subtitle_note, "")}</div>' if subtitle_note else ""
    )

    return f"""
    <article class="athlete-card">
      <div class="athlete-card-header">
        {avatar_html}
        <div class="athlete-identity">
          <h4 class="athlete-name">{name_esc}</h4>
          <p class="athlete-origin"><span class="athlete-noc">{noc_esc}</span>{country_esc}</p>
        </div>
      </div>
      <div class="athlete-stats">
        <div>
          <div class="athlete-stat-label">Height</div>
          <div class="{h_cls}">{html.escape(height_txt)}</div>
        </div>
        <div>
          <div class="athlete-stat-label">Weight</div>
          <div class="{w_cls}">{html.escape(weight_txt)}</div>
        </div>
        <div>
          <div class="athlete-stat-label">Age</div>
          <div class="{a_cls}">{html.escape(age_txt)}</div>
        </div>
      </div>
      <div class="athlete-meta-list">
        <div><strong>Disciplines:</strong> {disciplines_esc}</div>
        <div><strong>Events:</strong> {events_esc}</div>
        <div><strong>Coach:</strong> {coach_esc}</div>
        {note_html}
      </div>
      <div class="medal-pills">{"".join(pills)}</div>
    </article>
    """


def render_sport_prob_bars(probs: list[tuple[str, float]]) -> str:
    """Render top predicted sport families as clean horizontal probability bars."""
    if not probs:
        return '<div class="p24-empty-card">No probability output available.</div>'
    rows = []
    for idx, (label, prob) in enumerate(probs):
        pct = max(0.0, min(100.0, float(prob) * 100.0))
        fill_cls = "prob-fill" if idx == 0 else "prob-fill prob-fill-muted"
        rows.append(
            f'<div class="prob-row">'
            f'<div class="prob-head"><span>{_esc(label, "Unknown")}</span><span>{pct:.1f}%</span></div>'
            f'<div class="prob-track"><div class="{fill_cls}" style="width:{pct:.1f}%"></div></div>'
            f"</div>"
        )
    return f'<div class="prob-list">{"".join(rows)}</div>'


def render_html_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render an editorial escaped HTML table for audit summaries and metadata."""
    if not rows:
        return '<div class="p24-empty-card">No records available.</div>'
    thead = "".join(f"<th>{_esc(h, '')}</th>" for h in headers)
    tbody_rows = []
    for row in rows:
        tds = "".join(f"<td>{_esc(cell, 'N/A')}</td>" for cell in row)
        tbody_rows.append(f"<tr>{tds}</tr>")
    return (
        '<div class="p24-table-wrap"><table class="p24-table">'
        f"<thead><tr>{thead}</tr></thead>"
        f'<tbody>{"".join(tbody_rows)}</tbody>'
        "</table></div>"
    )
