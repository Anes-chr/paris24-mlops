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
    """Render the clean editorial masthead header without static status chrome."""
    del model_version, status
    return """
    <header class="p24-masthead">
      <div>
        <h1 class="p24-masthead-title">Olympics Analytics &amp; MLOps (1896-2024)</h1>
        <p class="p24-masthead-sub">
          128 years of Olympic history (1896-2016) combined with audited Paris 2024 data,
          explainable forecasting, sport DNA matching, and automated drift monitoring.
        </p>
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


def render_animated_medal_race(medals_df: Any, top_n: int = 10) -> str:
    """Render a smooth self-contained HTML/JS bar-chart race inside a sandboxed iframe.

    Avoids Gradio 6's gr.Plot bug that drops Plotly animation frames on render.
    """
    import json

    import pandas as pd

    if medals_df is None or not isinstance(medals_df, pd.DataFrame) or medals_df.empty:
        return '<div class="p24-empty-card">No dated medal records match the current filters.</div>'

    date_col = next((c for c in ("medal_date", "date") if c in medals_df.columns), None)
    country_col = next((c for c in ("country", "country_code", "noc") if c in medals_df.columns), None)
    if not date_col or not country_col:
        return '<div class="p24-empty-card">Medal date or country column is unavailable.</div>'

    df = medals_df[[date_col, country_col]].copy()
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df = df.dropna(subset=["_date", country_col])
    if df.empty:
        return '<div class="p24-empty-card">No valid medal dates in the current selection.</div>'

    top_countries = df[country_col].astype(str).value_counts().head(top_n).index.tolist()
    df = df[df[country_col].astype(str).isin(top_countries)].copy()
    df[country_col] = df[country_col].astype(str)
    daily = df.groupby(["_date", country_col]).size().rename("daily").reset_index()

    all_dates = sorted(daily["_date"].unique())
    if not all_dates:
        return '<div class="p24-empty-card">No daily medal timeline available.</div>'

    idx = pd.MultiIndex.from_product([all_dates, top_countries], names=["_date", country_col])
    full = daily.set_index(["_date", country_col]).reindex(idx, fill_value=0).reset_index()
    full = full.sort_values(["_date", country_col])
    full["cumulative"] = full.groupby(country_col)["daily"].cumsum()
    full["date_label"] = full["_date"].dt.strftime("%Y-%m-%d")

    date_labels = sorted(full["date_label"].unique().tolist())
    max_val = max(1, int(full["cumulative"].max()))

    palette = [
        "#0B4F9C", "#C99A2E", "#4A6FA5", "#A96B3D", "#2E7D6B",
        "#6B5B95", "#8D99AE", "#B56576", "#3D7EA6", "#5E7B4F",
    ]
    color_map = {c: palette[i % len(palette)] for i, c in enumerate(top_countries)}

    frames = []
    for dlabel in date_labels:
        sub = full[full["date_label"] == dlabel].sort_values(["cumulative", country_col], ascending=[False, True])
        rows = [
            {"country": str(r[country_col]), "value": int(r["cumulative"])}
            for _, r in sub.iterrows()
        ]
        frames.append({"date": dlabel, "rows": rows})

    n_rows = len(top_countries)
    row_h = 34
    chart_h = max(120, n_rows * row_h + 10)
    iframe_h = chart_h + 122

    payload_json = json.dumps(
        {
            "frames": frames,
            "countries": top_countries,
            "colors": color_map,
            "maxVal": max_val,
            "rowH": row_h,
            "title": f"Daily Cumulative Medal Race (Top {n_rows})",
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    srcdoc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: #FFFFFF; color: #172033;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
    padding: 16px 20px 14px 20px; overflow: hidden;
  }}
  .head {{
    display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px;
  }}
  .title {{ font-size: 15px; font-weight: 650; color: #172033; }}
  .date-badge {{
    font-size: 14px; font-weight: 700; color: #0B4F9C;
    background: #E9F0F8; border: 1px solid #C2D4EB;
    padding: 3px 10px; border-radius: 5px; font-variant-numeric: tabular-nums;
  }}
  .stage {{ position: relative; height: {chart_h}px; width: 100%; }}
  .bar-row {{
    position: absolute; left: 0; right: 0; height: 26px;
    display: flex; align-items: center; gap: 10px;
    transition: transform 420ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .cname {{
    width: 148px; flex-shrink: 0; text-align: right;
    font-size: 12.5px; font-weight: 600; color: #323C4F;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .track {{
    flex: 1; height: 22px; background: #F0EFE9; border-radius: 4px;
    position: relative; overflow: visible;
  }}
  .fill {{
    height: 100%; border-radius: 4px; min-width: 2px;
    transition: width 420ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .cval {{
    width: 44px; flex-shrink: 0; font-size: 12.5px; font-weight: 700;
    color: #172033; font-variant-numeric: tabular-nums;
  }}
  .controls {{
    display: flex; align-items: center; gap: 10px;
    margin-top: 12px; padding-top: 12px; border-top: 1px solid #E2E0D8;
  }}
  button {{
    cursor: pointer; font-size: 12.5px; font-weight: 600;
    padding: 6px 14px; border-radius: 5px;
    border: 1px solid #CBC7BA; background: #FFFFFF; color: #172033;
    transition: background 120ms ease, border-color 120ms ease;
  }}
  button.play {{ background: #0B4F9C; border-color: #0B4F9C; color: #FFFFFF; min-width: 82px; }}
  button.play:hover {{ background: #093F7D; }}
  button:hover {{ border-color: #0B4F9C; }}
  input[type="range"] {{ flex: 1; accent-color: #0B4F9C; cursor: pointer; }}
  .step-lbl {{
    font-size: 12px; color: #647084; font-variant-numeric: tabular-nums; min-width: 68px; text-align: right;
  }}
</style>
</head>
<body>
  <div class="head">
    <span class="title" id="race-title"></span>
    <span class="date-badge" id="race-date"></span>
  </div>
  <div class="stage" id="race-stage"></div>
  <div class="controls">
    <button type="button" class="play" id="btn-play">&#9654; Play</button>
    <button type="button" id="btn-reset">&#8634; Restart</button>
    <input type="range" id="race-slider" min="0" value="0" step="1" aria-label="Medal race date">
    <span class="step-lbl" id="race-step"></span>
  </div>
<script>
(() => {{
  const DATA = {payload_json};
  const frames = DATA.frames;
  const maxVal = Math.max(1, DATA.maxVal);
  const rowH = DATA.rowH;
  const stage = document.getElementById("race-stage");
  const titleEl = document.getElementById("race-title");
  const dateEl = document.getElementById("race-date");
  const stepEl = document.getElementById("race-step");
  const slider = document.getElementById("race-slider");
  const btnPlay = document.getElementById("btn-play");
  const btnReset = document.getElementById("btn-reset");

  titleEl.textContent = DATA.title;
  slider.max = String(Math.max(0, frames.length - 1));

  const rowEls = {{}};
  DATA.countries.forEach((c, i) => {{
    const row = document.createElement("div");
    row.className = "bar-row";
    row.style.transform = `translateY(${{i * rowH}}px)`;
    const lbl = document.createElement("div");
    lbl.className = "cname";
    lbl.textContent = c;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.background = DATA.colors[c] || "#0B4F9C";
    fill.style.width = "0%";
    track.appendChild(fill);
    const val = document.createElement("div");
    val.className = "cval";
    val.textContent = "0";
    row.appendChild(lbl);
    row.appendChild(track);
    row.appendChild(val);
    stage.appendChild(row);
    rowEls[c] = {{ row, fill, val }};
  }});

  let idx = 0;
  let timer = null;

  function renderFrame(i) {{
    idx = Math.max(0, Math.min(frames.length - 1, i));
    const f = frames[idx];
    dateEl.textContent = f.date;
    stepEl.textContent = `Day ${{idx + 1}}/${{frames.length}}`;
    slider.value = String(idx);
    f.rows.forEach((item, rank) => {{
      const el = rowEls[item.country];
      if (!el) return;
      el.row.style.transform = `translateY(${{rank * rowH}}px)`;
      const pct = Math.max(0, (item.value / maxVal) * 100);
      el.fill.style.width = `${{pct.toFixed(2)}}%`;
      el.val.textContent = item.value.toLocaleString();
    }});
  }}

  function stop() {{
    if (timer !== null) {{
      clearInterval(timer);
      timer = null;
    }}
    btnPlay.innerHTML = "&#9654; Play";
  }}

  function play() {{
    if (timer !== null) {{ stop(); return; }}
    if (idx >= frames.length - 1) idx = 0;
    renderFrame(idx);
    btnPlay.innerHTML = "&#10074;&#10074; Pause";
    timer = setInterval(() => {{
      if (idx >= frames.length - 1) {{
        stop();
        return;
      }}
      renderFrame(idx + 1);
    }}, 520);
  }}

  btnPlay.addEventListener("click", play);
  btnReset.addEventListener("click", () => {{ stop(); renderFrame(0); }});
  slider.addEventListener("input", () => {{ stop(); renderFrame(parseInt(slider.value, 10) || 0); }});

  renderFrame(0);
}})();
</script>
</body>
</html>"""

    escaped = html.escape(srcdoc, quote=True)
    return (
        f'<div style="border:1px solid #E2E0D8;border-radius:6px;overflow:hidden;background:#FFFFFF;">'
        f'<iframe srcdoc="{escaped}" title="Daily Cumulative Medal Race" '
        f'style="width:100%;height:{iframe_h}px;border:0;display:block;background:#FFFFFF;" '
        f'sandbox="allow-scripts"></iframe></div>'
    )
