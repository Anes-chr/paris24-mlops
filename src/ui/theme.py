"""Editorial theme tokens and stylesheet for the Paris 2024 dashboard."""

from __future__ import annotations

import gradio as gr

PALETTE = {
    "bg": "#F7F6F2",
    "surface": "#FFFFFF",
    "surface_subtle": "#F0EFE9",
    "border": "#E2E0D8",
    "border_strong": "#CBC7BA",
    "ink": "#172033",
    "ink_muted": "#4B5568",
    "ink_subtle": "#647084",
    "cobalt": "#0B4F9C",
    "cobalt_hover": "#093F7D",
    "cobalt_soft": "#E9F0F8",
    "gold": "#C99A2E",
    "gold_soft": "#FAF3DF",
    "silver": "#8D99AE",
    "silver_soft": "#EFF1F5",
    "bronze": "#A96B3D",
    "bronze_soft": "#F6ECE4",
    "healthy": "#1B6B4A",
    "healthy_bg": "#E7F4EE",
    "warning": "#9A6208",
    "warning_bg": "#FBF1DE",
    "drifted": "#9E2A2B",
    "drifted_bg": "#FBEAEA",
}

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

HEAD_HTML = """
<meta name="color-scheme" content="light only">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<script>
(function () {
  function enforceLight() {
    if (document.documentElement) {
      document.documentElement.classList.remove("dark");
      document.documentElement.style.colorScheme = "light";
    }
    if (document.body) {
      document.body.classList.remove("dark");
      document.body.style.colorScheme = "light";
    }
  }
  enforceLight();
  document.addEventListener("DOMContentLoaded", enforceLight);
  var observer = new MutationObserver(function () {
    if (
      (document.documentElement && document.documentElement.classList.contains("dark")) ||
      (document.body && document.body.classList.contains("dark"))
    ) {
      enforceLight();
    }
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"], subtree: true });
  document.addEventListener("click", function (e) {
    var target = e.target;
    if (!target || !target.closest) return;
    if (target.closest("input") || target.closest(".token") || target.closest(".token-remove")) return;
    var trigger = target.closest(".gradio-container .wrap-inner .icon-wrap, .gradio-container .wrap-inner .secondary-wrap, .gradio-container .wrap-inner");
    if (!trigger) return;
    var wrapInner = trigger.closest(".wrap-inner");
    var input = wrapInner && wrapInner.querySelector("input[role='combobox']");
    if (input) {
      input.focus();
      input.click();
    }
  });
})();
</script>
"""


def build_theme() -> gr.Theme:
    """Create a light editorial Gradio 6 theme locked against dark-mode bleed."""
    return gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#EFF4FA",
            c100="#DDE8F5",
            c200="#BBD1EB",
            c300="#8FB2DD",
            c400="#5385C4",
            c500="#0B4F9C",
            c600="#094284",
            c700="#07356B",
            c800="#062852",
            c900="#041C3A",
            c950="#031328",
        ),
        neutral_hue=gr.themes.Color(
            c50="#F7F6F2",
            c100="#F0EFE9",
            c200="#E2E0D8",
            c300="#CBC7BA",
            c400="#9CA3AF",
            c500="#647084",
            c600="#4B5568",
            c700="#323C4F",
            c800="#222B3F",
            c900="#172033",
            c950="#0F1522",
        ),
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_md,
    ).set(
        background_fill_primary=PALETTE["surface"],
        background_fill_primary_dark=PALETTE["surface"],
        background_fill_secondary=PALETTE["bg"],
        background_fill_secondary_dark=PALETTE["bg"],
        body_background_fill=PALETTE["bg"],
        body_background_fill_dark=PALETTE["bg"],
        body_text_color=PALETTE["ink"],
        body_text_color_dark=PALETTE["ink"],
        body_text_color_subdued=PALETTE["ink_muted"],
        body_text_color_subdued_dark=PALETTE["ink_muted"],
        block_background_fill=PALETTE["surface"],
        block_background_fill_dark=PALETTE["surface"],
        block_border_color=PALETTE["border"],
        block_border_color_dark=PALETTE["border"],
        block_border_width="1px",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill=PALETTE["surface"],
        block_label_background_fill_dark=PALETTE["surface"],
        block_label_text_color=PALETTE["ink_muted"],
        block_label_text_color_dark=PALETTE["ink_muted"],
        block_label_text_size="12px",
        block_label_text_weight="600",
        block_title_background_fill=PALETTE["surface"],
        block_title_background_fill_dark=PALETTE["surface"],
        block_title_text_color=PALETTE["ink"],
        block_title_text_color_dark=PALETTE["ink"],
        block_info_text_color=PALETTE["ink_subtle"],
        block_info_text_color_dark=PALETTE["ink_subtle"],
        panel_background_fill=PALETTE["surface"],
        panel_background_fill_dark=PALETTE["surface"],
        panel_border_color=PALETTE["border"],
        panel_border_color_dark=PALETTE["border"],
        border_color_primary=PALETTE["border"],
        border_color_primary_dark=PALETTE["border"],
        border_color_accent=PALETTE["cobalt"],
        border_color_accent_dark=PALETTE["cobalt"],
        input_background_fill=PALETTE["surface"],
        input_background_fill_dark=PALETTE["surface"],
        input_background_fill_focus=PALETTE["surface"],
        input_background_fill_focus_dark=PALETTE["surface"],
        input_border_color=PALETTE["border_strong"],
        input_border_color_dark=PALETTE["border_strong"],
        input_border_color_focus=PALETTE["cobalt"],
        input_border_color_focus_dark=PALETTE["cobalt"],
        input_placeholder_color=PALETTE["ink_subtle"],
        input_placeholder_color_dark=PALETTE["ink_subtle"],
        input_text_size="14px",
        button_primary_background_fill=PALETTE["cobalt"],
        button_primary_background_fill_dark=PALETTE["cobalt"],
        button_primary_background_fill_hover=PALETTE["cobalt_hover"],
        button_primary_background_fill_hover_dark=PALETTE["cobalt_hover"],
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill=PALETTE["surface"],
        button_secondary_background_fill_dark=PALETTE["surface"],
        button_secondary_background_fill_hover=PALETTE["surface_subtle"],
        button_secondary_background_fill_hover_dark=PALETTE["surface_subtle"],
        button_secondary_border_color=PALETTE["border_strong"],
        button_secondary_border_color_dark=PALETTE["border_strong"],
        button_secondary_text_color=PALETTE["ink"],
        button_secondary_text_color_dark=PALETTE["ink"],
        table_even_background_fill=PALETTE["surface"],
        table_even_background_fill_dark=PALETTE["surface"],
        table_odd_background_fill=PALETTE["bg"],
        table_odd_background_fill_dark=PALETTE["bg"],
        table_border_color=PALETTE["border"],
        table_border_color_dark=PALETTE["border"],
        table_row_focus=PALETTE["cobalt_soft"],
        table_row_focus_dark=PALETTE["cobalt_soft"],
        table_text_color=PALETTE["ink"],
        table_text_color_dark=PALETTE["ink"],
        checkbox_background_color=PALETTE["surface"],
        checkbox_background_color_dark=PALETTE["surface"],
        checkbox_background_color_hover=PALETTE["surface_subtle"],
        checkbox_background_color_hover_dark=PALETTE["surface_subtle"],
        checkbox_background_color_selected=PALETTE["cobalt"],
        checkbox_background_color_selected_dark=PALETTE["cobalt"],
        checkbox_border_color=PALETTE["border_strong"],
        checkbox_border_color_dark=PALETTE["border_strong"],
        checkbox_border_color_selected=PALETTE["cobalt"],
        checkbox_border_color_selected_dark=PALETTE["cobalt"],
        checkbox_label_background_fill=PALETTE["surface_subtle"],
        checkbox_label_background_fill_dark=PALETTE["surface_subtle"],
        checkbox_label_background_fill_hover=PALETTE["cobalt_soft"],
        checkbox_label_background_fill_hover_dark=PALETTE["cobalt_soft"],
        checkbox_label_background_fill_selected=PALETTE["cobalt_soft"],
        checkbox_label_background_fill_selected_dark=PALETTE["cobalt_soft"],
        checkbox_label_border_color=PALETTE["border_strong"],
        checkbox_label_border_color_dark=PALETTE["border_strong"],
        checkbox_label_border_color_selected=PALETTE["cobalt"],
        checkbox_label_border_color_selected_dark=PALETTE["cobalt"],
        checkbox_label_text_color=PALETTE["ink"],
        checkbox_label_text_color_dark=PALETTE["ink"],
        checkbox_label_text_color_selected=PALETTE["cobalt"],
        checkbox_label_text_color_selected_dark=PALETTE["cobalt"],
        slider_color=PALETTE["cobalt"],
        slider_color_dark=PALETTE["cobalt"],
        color_accent=PALETTE["cobalt"],
        color_accent_soft=PALETTE["cobalt_soft"],
        color_accent_soft_dark=PALETTE["cobalt_soft"],
        shadow_drop="none",
        shadow_drop_lg="none",
        shadow_spread="0px",
        shadow_spread_dark="0px",
    )


CUSTOM_CSS = f"""
:root {{
    --p24-bg: {PALETTE["bg"]};
    --p24-surface: {PALETTE["surface"]};
    --p24-subtle: {PALETTE["surface_subtle"]};
    --p24-border: {PALETTE["border"]};
    --p24-border-strong: {PALETTE["border_strong"]};
    --p24-ink: {PALETTE["ink"]};
    --p24-muted: {PALETTE["ink_muted"]};
    --p24-subtle-ink: {PALETTE["ink_subtle"]};
    --p24-cobalt: {PALETTE["cobalt"]};
    --p24-cobalt-soft: {PALETTE["cobalt_soft"]};
    --p24-gold: {PALETTE["gold"]};
    --p24-gold-soft: {PALETTE["gold_soft"]};
    --p24-silver: {PALETTE["silver"]};
    --p24-silver-soft: {PALETTE["silver_soft"]};
    --p24-bronze: {PALETTE["bronze"]};
    --p24-bronze-soft: {PALETTE["bronze_soft"]};
    --p24-healthy: {PALETTE["healthy"]};
    --p24-healthy-bg: {PALETTE["healthy_bg"]};
    --p24-warning: {PALETTE["warning"]};
    --p24-warning-bg: {PALETTE["warning_bg"]};
    --p24-drifted: {PALETTE["drifted"]};
    --p24-drifted-bg: {PALETTE["drifted_bg"]};
}}

::selection {{
    background: var(--p24-cobalt-soft);
    color: var(--p24-ink);
}}

html, body, .gradio-container, html.dark, body.dark, .dark .gradio-container {{
    color-scheme: light !important;
    background: var(--p24-bg) !important;
    color: var(--p24-ink) !important;
    font-family: {FONT_STACK} !important;
    -webkit-font-smoothing: antialiased;
}}

/* Lock Gradio 6 form controls, dropdowns, checkboxes, and dataframes to light colors */
:root, .dark, html.dark, body.dark, .gradio-container {{
    --body-background-fill: {PALETTE["bg"]} !important;
    --background-fill-primary: {PALETTE["surface"]} !important;
    --background-fill-secondary: {PALETTE["bg"]} !important;
    --block-background-fill: {PALETTE["surface"]} !important;
    --block-label-background-fill: {PALETTE["surface"]} !important;
    --block-label-text-color: {PALETTE["ink_muted"]} !important;
    --block-title-background-fill: {PALETTE["surface"]} !important;
    --block-title-text-color: {PALETTE["ink"]} !important;
    --body-text-color: {PALETTE["ink"]} !important;
    --body-text-color-subdued: {PALETTE["ink_muted"]} !important;
    --border-color-primary: {PALETTE["border"]} !important;
    --border-color-accent: {PALETTE["cobalt"]} !important;
    --input-background-fill: {PALETTE["surface"]} !important;
    --input-border-color: {PALETTE["border_strong"]} !important;
    --input-placeholder-color: {PALETTE["ink_subtle"]} !important;
    --panel-background-fill: {PALETTE["surface"]} !important;
    --panel-border-color: {PALETTE["border"]} !important;
    --table-even-background-fill: {PALETTE["surface"]} !important;
    --table-odd-background-fill: {PALETTE["bg"]} !important;
    --table-border-color: {PALETTE["border"]} !important;
    --table-text-color: {PALETTE["ink"]} !important;
    --table-row-focus: {PALETTE["cobalt_soft"]} !important;
    --checkbox-background-color: {PALETTE["surface"]} !important;
    --checkbox-border-color: {PALETTE["border_strong"]} !important;
    --checkbox-label-background-fill: {PALETTE["surface_subtle"]} !important;
    --checkbox-label-background-fill-selected: {PALETTE["cobalt_soft"]} !important;
    --checkbox-label-border-color: {PALETTE["border_strong"]} !important;
    --checkbox-label-border-color-selected: {PALETTE["cobalt"]} !important;
    --checkbox-label-text-color: {PALETTE["ink"]} !important;
    --checkbox-label-text-color-selected: {PALETTE["cobalt"]} !important;
    --button-secondary-background-fill: {PALETTE["surface"]} !important;
    --button-secondary-border-color: {PALETTE["border_strong"]} !important;
    --button-secondary-text-color: {PALETTE["ink"]} !important;
}}

/* Dropdown popup list */
.gradio-container ul.options,
.gradio-container .options,
.gradio-container [role="listbox"],
.dark ul.options,
.dark [role="listbox"] {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border: 1px solid var(--p24-border-strong) !important;
    box-shadow: 0 6px 20px rgba(23, 32, 51, 0.08) !important;
}}

.gradio-container ul.options li,
.gradio-container .options .item,
.gradio-container [role="option"],
.dark ul.options li,
.dark [role="option"] {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
}}

.gradio-container ul.options li:hover,
.gradio-container ul.options li.selected,
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"] {{
    background: var(--p24-cobalt-soft) !important;
    color: var(--p24-cobalt) !important;
}}

/* Labels and inputs inside filter bar & forms */
.gradio-container label span,
.gradio-container .block-label,
.gradio-container span[data-testid="block-info"],
.p24-filters-row label > span {{
    color: var(--p24-muted) !important;
}}

.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container input[type="search"],
.gradio-container textarea,
.gradio-container select {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border-color: var(--p24-border-strong) !important;
}}

/* Dropdown boxes across all tabs: crisp outer border + clean focus ring + clickable arrow */
.gradio-container .wrap-inner {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border: 1px solid var(--p24-border-strong) !important;
    border-radius: 5px !important;
    min-height: 40px !important;
    padding: 4px 10px !important;
    cursor: pointer !important;
    transition: border-color 140ms ease, box-shadow 140ms ease;
}}

.gradio-container .wrap-inner:hover {{
    border-color: var(--p24-cobalt) !important;
}}

.gradio-container .wrap-inner:focus-within {{
    border-color: var(--p24-cobalt) !important;
    box-shadow: 0 0 0 2px rgba(11, 79, 156, 0.14) !important;
}}

.gradio-container .wrap-inner .secondary-wrap {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
}}

.gradio-container .wrap-inner input,
.gradio-container .wrap-inner input:focus,
.gradio-container .wrap-inner input:focus-visible {{
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    color: var(--p24-ink) !important;
    cursor: pointer !important;
    flex: 1 1 auto !important;
    min-width: 0 !important;
}}

.gradio-container .wrap-inner .icon-wrap {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 24px !important;
    height: 24px !important;
    margin-left: 4px !important;
    cursor: pointer !important;
    color: var(--p24-muted) !important;
    flex-shrink: 0 !important;
}}

.gradio-container .wrap-inner .icon-wrap svg {{
    fill: var(--p24-muted) !important;
    width: 18px !important;
    height: 18px !important;
}}

/* Remove redundant nested form border inside global filter bar */
.p24-filters-row .form,
.p24-filters-row .block {{
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}}

.p24-filters-row .block {{
    padding: 4px 8px !important;
}}

/* Checkbox & Radio pills (Gold/Silver/Bronze etc.) */
.gradio-container label.selected,
.p24-filters-row .wrap label {{
    background: var(--p24-subtle) !important;
    color: var(--p24-ink) !important;
    border: 1px solid var(--p24-border-strong) !important;
}}

.p24-filters-row .wrap label.selected,
.p24-filters-row .wrap label:has(input:checked) {{
    background: var(--p24-cobalt-soft) !important;
    color: var(--p24-cobalt) !important;
    border-color: var(--p24-cobalt) !important;
}}

.p24-filters-row .wrap label span {{
    color: inherit !important;
}}

/* Gradio Dataframe component (Leading Delegations, Roster, Schedule, etc.) */
.gradio-container .table-wrap,
.gradio-container .svelte-table,
.gradio-container table,
.gradio-container thead,
.gradio-container tbody,
.gradio-container .cell-wrap,
.gradio-container .table-container,
.gradio-container .gr-dataframe,
.dark table,
.dark thead,
.dark tbody {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border-color: var(--p24-border) !important;
}}

.gradio-container table th,
.gradio-container thead th,
.gradio-container thead tr {{
    background: var(--p24-subtle) !important;
    color: var(--p24-ink) !important;
    border-color: var(--p24-border) !important;
}}

.gradio-container table tbody tr:nth-child(even) td {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
}}

.gradio-container table tbody tr:nth-child(odd) td {{
    background: var(--p24-bg) !important;
    color: var(--p24-ink) !important;
}}

.gradio-container table td,
.gradio-container table td *,
.gradio-container table th * {{
    color: var(--p24-ink) !important;
    border-color: var(--p24-border) !important;
}}

.gradio-container .dataframe .search-input,
.gradio-container .table-header input,
.gradio-container [data-testid="dataframe"] input {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border: 1px solid var(--p24-border-strong) !important;
}}

.gradio-container .multiselect .token {{
    background: var(--p24-cobalt-soft) !important;
    color: var(--p24-cobalt) !important;
    border: 1px solid #C2D4EB !important;
}}

.gradio-container .multiselect .token span {{
    color: var(--p24-cobalt) !important;
}}

.gradio-container {{
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: 20px 24px 40px 24px !important;
}}

* {{
    scrollbar-width: thin;
    scrollbar-color: var(--p24-border-strong) var(--p24-bg);
}}

*::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}

*::-webkit-scrollbar-track {{
    background: var(--p24-bg);
}}

*::-webkit-scrollbar-thumb {{
    background: var(--p24-border-strong);
    border-radius: 4px;
}}

button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {{
    outline: 2px solid var(--p24-cobalt) !important;
    outline-offset: 2px !important;
}}

.gradio-container .wrap-inner input:focus-visible {{
    outline: none !important;
    outline-offset: 0 !important;
}}

/* Masthead */
.p24-masthead {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    padding: 4px 0 18px 0;
    border-bottom: 1px solid var(--p24-border);
    margin-bottom: 16px;
}}

.p24-masthead-title {{
    margin: 0;
    font-size: 28px;
    line-height: 1.15;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--p24-ink);
}}

.p24-masthead-sub {{
    margin: 6px 0 0 0;
    font-size: 14px;
    line-height: 1.45;
    color: var(--p24-muted);
    max-width: 68ch;
}}

.p24-masthead-meta {{
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 12px;
    color: var(--p24-muted);
    font-variant-numeric: tabular-nums;
}}

.p24-ring-bar {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
}}

.p24-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}}

/* Global filters bar */
.p24-filters-row {{
    background: var(--p24-surface) !important;
    border: 1px solid var(--p24-border) !important;
    border-radius: 6px !important;
    padding: 12px 16px !important;
    margin-bottom: 16px !important;
    align-items: flex-end !important;
}}

/* Hide outer Gradio container chrome around pure HTML blocks */
.p24-bare-html {{
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    box-shadow: none !important;
}}

.p24-bare-html > .html-container,
.p24-bare-html .prose {{
    padding: 0 !important;
    margin: 0 !important;
}}

/* Tabs navigation */
.tabs > .tab-nav {{
    border-bottom: 1px solid var(--p24-border) !important;
    gap: 4px !important;
    margin-bottom: 18px !important;
    background: transparent !important;
}}

.tabs > .tab-nav button {{
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--p24-muted) !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 10px 14px !important;
    background: transparent !important;
    transition: color 140ms ease, border-color 140ms ease;
}}

.tabs > .tab-nav button:hover {{
    color: var(--p24-ink) !important;
}}

.tabs > .tab-nav button.selected {{
    color: var(--p24-cobalt) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--p24-cobalt) !important;
    background: transparent !important;
}}

/* Section headings */
.p24-section-head {{
    margin: 18px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--p24-border);
}}

.p24-section-head h2, .p24-section-head h3 {{
    margin: 0;
    font-size: 16px;
    font-weight: 650;
    letter-spacing: -0.01em;
    color: var(--p24-ink);
}}

.p24-section-head p {{
    margin: 3px 0 0 0;
    font-size: 13px;
    color: var(--p24-muted);
}}

/* KPI strip */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin: 0 0 16px 0;
}}

.kpi-grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 0 0 16px 0;
}}

.kpi-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 0 0 16px 0;
}}

.kpi-card {{
    background: var(--p24-surface);
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    padding: 14px 16px;
    min-width: 0;
}}

.kpi-label {{
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--p24-subtle-ink);
    margin: 0 0 6px 0;
}}

.kpi-value {{
    font-size: 28px;
    line-height: 1.1;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--p24-ink);
    font-variant-numeric: tabular-nums;
    margin: 0;
}}

.kpi-value-accent {{
    color: var(--p24-cobalt);
}}

.kpi-sub {{
    font-size: 12px;
    color: var(--p24-muted);
    margin: 6px 0 0 0;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

/* Athlete card */
.athlete-card-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
}}

.athlete-card {{
    background: var(--p24-surface);
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
}}

.athlete-card-header {{
    display: flex;
    gap: 14px;
    align-items: center;
}}

.athlete-avatar {{
    width: 64px;
    height: 64px;
    border-radius: 6px;
    object-fit: cover;
    border: 1px solid var(--p24-border);
    background: var(--p24-subtle);
    flex-shrink: 0;
}}

.athlete-identity {{
    min-width: 0;
    flex: 1;
}}

.athlete-name {{
    margin: 0;
    font-size: 16px;
    font-weight: 650;
    line-height: 1.25;
    color: var(--p24-ink);
    overflow-wrap: anywhere;
}}

.athlete-origin {{
    margin: 3px 0 0 0;
    font-size: 13px;
    color: var(--p24-muted);
}}

.athlete-noc {{
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 3px;
    background: var(--p24-cobalt-soft);
    color: var(--p24-cobalt);
    margin-right: 6px;
}}

.athlete-stats {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    padding: 10px 0;
    border-top: 1px solid var(--p24-border);
    border-bottom: 1px solid var(--p24-border);
}}

.athlete-stat-label {{
    font-size: 11px;
    font-weight: 500;
    color: var(--p24-subtle-ink);
    text-transform: uppercase;
    letter-spacing: 0.03em;
}}

.athlete-stat-val {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p24-ink);
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
}}

.athlete-stat-missing {{
    color: var(--p24-subtle-ink);
    font-weight: 500;
}}

.athlete-meta-list {{
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 12.5px;
    color: var(--p24-muted);
    line-height: 1.4;
}}

.athlete-meta-list strong {{
    color: var(--p24-ink);
    font-weight: 600;
}}

.medal-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 2px;
}}

.medal-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 4px;
    font-variant-numeric: tabular-nums;
    border: 1px solid transparent;
}}

.medal-pill-gold {{
    background: var(--p24-gold-soft);
    color: #7D5C12;
    border-color: #E8D29B;
}}

.medal-pill-silver {{
    background: var(--p24-silver-soft);
    color: #425066;
    border-color: #D2D9E3;
}}

.medal-pill-bronze {{
    background: var(--p24-bronze-soft);
    color: #734220;
    border-color: #E3C3AB;
}}

.medal-pill-none {{
    background: var(--p24-subtle);
    color: var(--p24-subtle-ink);
    border-color: var(--p24-border);
    font-weight: 500;
}}

/* Status badges */
.status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 4px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    border: 1px solid transparent;
    white-space: nowrap;
}}

.status-badge-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
}}

.status-healthy {{
    background: var(--p24-healthy-bg);
    color: var(--p24-healthy);
    border-color: #BEDECF;
}}

.status-warning {{
    background: var(--p24-warning-bg);
    color: var(--p24-warning);
    border-color: #EAD29E;
}}

.status-drifted {{
    background: var(--p24-drifted-bg);
    color: var(--p24-drifted);
    border-color: #E8BFBF;
}}

/* Sport family probabilities */
.prob-list {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: var(--p24-surface);
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    padding: 14px 16px;
}}

.prob-row {{
    display: flex;
    flex-direction: column;
    gap: 4px;
}}

.prob-head {{
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 600;
    color: var(--p24-ink);
    font-variant-numeric: tabular-nums;
}}

.prob-track {{
    width: 100%;
    height: 8px;
    background: var(--p24-subtle);
    border-radius: 4px;
    overflow: hidden;
}}

.prob-fill {{
    height: 100%;
    background: var(--p24-cobalt);
    border-radius: 4px;
}}

.prob-fill-muted {{
    background: var(--p24-silver);
}}

/* Notes and tables inside HTML panels */
.p24-callout {{
    background: var(--p24-surface);
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    padding: 12px 16px;
    font-size: 13px;
    color: var(--p24-muted);
    line-height: 1.5;
}}

.p24-callout strong {{
    color: var(--p24-ink);
}}

.p24-link-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}}

.p24-ext-link {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 8px 14px;
    border-radius: 5px;
    border: 1px solid var(--p24-border-strong);
    background: var(--p24-surface);
    color: var(--p24-cobalt) !important;
    text-decoration: none !important;
    font-size: 13px;
    font-weight: 600;
}}

.p24-ext-link:hover {{
    background: var(--p24-cobalt-soft);
    border-color: var(--p24-cobalt);
}}

/* Explicit secondary/primary button borders for Gradio 6 */
button.secondary {{
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border: 1px solid var(--p24-border-strong) !important;
    border-radius: 5px !important;
    padding: 8px 14px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}}

button.secondary:hover {{
    background: var(--p24-subtle) !important;
    border-color: var(--p24-ink) !important;
}}

button.primary {{
    border-radius: 5px !important;
    font-weight: 600 !important;
}}

.p24-feedback-box {{
    background: var(--p24-surface) !important;
    border: 1px solid var(--p24-border) !important;
    border-radius: 6px !important;
    padding: 14px 16px !important;
    margin-top: 14px !important;
    gap: 10px !important;
}}

.p24-feedback-box > .gr-row,
.p24-feedback-box .form,
.p24-feedback-box .block,
.p24-feedback-box .styler {{
    background: var(--p24-surface) !important;
    box-shadow: none !important;
}}

.p24-feedback-box .block {{
    border-color: var(--p24-border) !important;
}}

.p24-feedback-box button.secondary {{
    border: 1px solid var(--p24-border-strong) !important;
    background: var(--p24-surface) !important;
    color: var(--p24-ink) !important;
    border-radius: 5px !important;
    padding: 10px 16px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
    align-self: flex-end !important;
}}

.p24-feedback-box button.secondary:hover {{
    background: var(--p24-cobalt-soft) !important;
    border-color: var(--p24-cobalt) !important;
    color: var(--p24-cobalt) !important;
}}

.p24-feedback-box .p24-bare-html {{
    background: transparent !important;
    border: none !important;
}}

.p24-footer {{
    margin-top: 28px;
    padding-top: 14px;
    border-top: 1px solid var(--p24-border);
    font-size: 12px;
    color: var(--p24-subtle-ink);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
}}

.p24-table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    background: var(--p24-surface);
}}

.p24-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
}}

.p24-table th {{
    text-align: left;
    padding: 9px 12px;
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--p24-subtle-ink);
    background: var(--p24-subtle);
    border-bottom: 1px solid var(--p24-border);
}}

.p24-table td {{
    padding: 9px 12px;
    border-bottom: 1px solid var(--p24-border);
    color: var(--p24-ink);
}}

.p24-table tr:last-child td {{
    border-bottom: none;
}}

.p24-empty-card {{
    background: var(--p24-surface);
    border: 1px solid var(--p24-border);
    border-radius: 6px;
    padding: 28px 20px;
    text-align: center;
    color: var(--p24-muted);
    font-size: 13.5px;
}}

@media (max-width: 1100px) {{
    .kpi-grid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .athlete-card-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 720px) {{
    .gradio-container {{
        padding: 12px 14px 28px 14px !important;
    }}
    .kpi-grid, .kpi-grid-4, .kpi-grid-3, .athlete-card-grid {{
        grid-template-columns: 1fr;
    }}
}}
"""
