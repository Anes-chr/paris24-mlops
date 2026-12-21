"""Tab 6: MLOps health, data quality audit, live telemetry, and drift checks."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import make_drift_psi_bar
from src.ui.components import (
    render_html_table,
    render_metric_cards,
    render_section_head,
    render_status_badge,
)

WANDB_PROJECT_URL = "https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops"
GITHUB_REPO_URL = "https://github.com/Anes-chr/paris24-mlops"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_telemetry_html(logger: Any | None) -> str:
    if logger is None:
        return render_metric_cards([
            ("Predictions Logged", "0", "Logger offline"),
            ("p50 Latency", "N/A", ""),
            ("p95 Latency", "N/A", ""),
            ("Helpful Rate", "N/A", "0 feedback items"),
        ], columns=4)
    try:
        summary = logger.get_summary()
    except Exception:
        summary = {}
    total = int(summary.get("total_predictions", 0) or 0)
    p50 = summary.get("p50_latency_ms")
    p95 = summary.get("p95_latency_ms")
    fb_rate = summary.get("positive_feedback_rate")
    fb_count = int(summary.get("feedback_count", 0) or 0)
    p50_txt = f"{float(p50):.1f} ms" if (total > 0 and p50 is not None) else "N/A"
    p95_txt = f"{float(p95):.1f} ms" if (total > 0 and p95 is not None) else "N/A"
    fb_txt = f"{float(fb_rate) * 100:.0f}%" if (fb_count > 0 and fb_rate is not None) else "N/A"
    return render_metric_cards([
        ("Predictions Logged", f"{total:,}", "Live JSONL + W&B"),
        ("p50 Latency", p50_txt, "Median inference time"),
        ("p95 Latency", p95_txt, "Tail inference time"),
        ("Helpful Rate", fb_txt, f"{fb_count} feedback ratings"),
    ], columns=4)


def _data_quality_html(dq: dict[str, Any]) -> str:
    if not dq:
        return '<div class="p24-empty-card">reports/data_quality.json not found. Run the data pipeline to populate this audit.</div>'

    audit = dq.get("preprocess_audit") or {}
    checks = dq.get("checks") or {}
    iso_cov = checks.get("noc_iso3_coverage") or {}
    dup_chk = checks.get("unique_athlete_codes") or {}
    nulls = (dq.get("null_rates_pct") or {}).get("athletes") or {}
    ref_chk = checks.get("referential_integrity") or {}
    discrep = audit.get("medal_total_csv_discrepancies") or {}

    rows: list[list[Any]] = [
        ["Overall Validation", "PASS" if dq.get("overall_passed") else "FAIL"],
        [
            "height == 0 replaced with NaN",
            f"{int(audit.get('height_zero_replaced', 0)):,} ({nulls.get('height_cm', 'N/A')}% missing after cleaning)",
        ],
        [
            "weight == 0 replaced with NaN",
            f"{int(audit.get('weight_zero_replaced', 0)):,} ({nulls.get('weight_kg', 'N/A')}% missing after cleaning)",
        ],
        [
            "Paris 2024 H & W both positive",
            f"{int(audit.get('both_height_weight_positive_paris24', 0)):,} rows (Rugby Sevens)",
        ],
        [
            "Non-medallist rows excluded",
            f"{int(audit.get('medallists_is_medallist_false_excluded', 0)):,} (is_medallist == False)",
        ],
        [
            "Raw medals_total discrepancy",
            ", ".join(
                f"{k}: medals.csv={v.get('medals_csv')} vs csv={v.get('medals_total_csv')}"
                for k, v in discrep.items()
            )
            if isinstance(discrep, dict) and discrep
            else "None",
        ],
        [
            "Schedule venue aliases mapped",
            f"{int(audit.get('schedule_venue_aliases_applied', 0)):,} (orphans: {len(ref_chk.get('orphan_schedule_venues', []))})",
        ],
        [
            "NOC to ISO-3 coverage (all)",
            f"{iso_cov.get('all_nocs_mapped_iso3', 'N/A')}/{iso_cov.get('all_nocs_total', 'N/A')} ({iso_cov.get('all_nocs_iso3_pct', 'N/A')}%)",
        ],
        [
            "NOC to ISO-3 coverage (medalling)",
            f"{iso_cov.get('medalling_nocs_mapped_iso3', 'N/A')}/{iso_cov.get('medalling_nocs_total', 'N/A')} ({iso_cov.get('medalling_nocs_iso3_pct', 'N/A')}%)",
        ],
        [
            "Duplicate athlete codes",
            int(dup_chk.get("duplicates", 0)),
        ],
        [
            "Medals sum integrity",
            f"{ref_chk.get('medals_total_sum', 'N/A')} total vs {ref_chk.get('medals_rows', 'N/A')} rows",
        ],
        [
            "Historical Summer editions",
            "30 editions (1896-2024, incl. 1906); Tokyo 2020 omitted from Kaggle history",
        ],
        [
            "Historical NOC-edition rows",
            "3,016 rows (history_noc_editions.parquet; team medals deduplicated)",
        ],
        [
            "Historical athlete biometrics",
            f"{int(((dq.get('feature_tables') or {}).get('athlete_archetypes') or {}).get('by_source', {}).get('history', 85156)):,} rows (1896-2016, non-zero H & W)",
        ],
    ]
    return render_html_table(["Audit Metric", "Result"], rows)


def _benchmark_table(medals_bundle: dict[str, Any] | None) -> pd.DataFrame:
    cols = ["Model", "cv_mae", "cv_rmse", "cv_spearman", "cv_r2"]
    if not medals_bundle:
        return pd.DataFrame(columns=cols)
    raw = medals_bundle.get("benchmark_results")
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif isinstance(raw, list) and raw:
        df = pd.DataFrame(raw)
    elif isinstance(raw, dict) and raw:
        rows = []
        for name, metrics in raw.items():
            entry = {"Model": str(name)}
            if isinstance(metrics, dict):
                entry.update(metrics)
            rows.append(entry)
        df = pd.DataFrame(rows)
    else:
        return pd.DataFrame(columns=cols)
    if "model_name" in df.columns and "Model" not in df.columns:
        df = df.rename(columns={"model_name": "Model"})
    keep = [c for c in cols if c in df.columns]
    if keep:
        df = df[keep].copy()
    for c in ("cv_mae", "cv_rmse", "cv_spearman", "cv_r2"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    return df


def _run_drift_check(
    medals_bundle: dict[str, Any] | None,
    logger: Any | None,
    simulate_shift: bool = False,
) -> tuple[str, Any]:
    if not medals_bundle or "reference_df" not in medals_bundle:
        return (
            render_status_badge("warning") + ' <span style="margin-left:8px;color:#4B5568;font-size:13px;">Reference dataframe unavailable in medals_bundle.joblib.</span>',
            make_drift_psi_bar(None),
        )
    ref_df = medals_bundle["reference_df"]
    if not isinstance(ref_df, pd.DataFrame) or ref_df.empty:
        return (
            render_status_badge("warning") + ' <span style="margin-left:8px;color:#4B5568;font-size:13px;">Reference dataframe is empty.</span>',
            make_drift_psi_bar(None),
        )
    feature_cols = [c for c in medals_bundle.get("feature_cols", []) if c in ref_df.columns and pd.api.types.is_numeric_dtype(ref_df[c])]
    if not feature_cols:
        feature_cols = [c for c in ref_df.columns if pd.api.types.is_numeric_dtype(ref_df[c])]

    current_df = ref_df.copy()
    source_note = "Baseline reference vs live inference inputs"
    if logger is not None and not simulate_shift:
        try:
            summary = logger.get_summary()
            recent = summary.get("recent_rows", []) or []
            parsed = []
            for item in recent:
                if isinstance(item, dict) and isinstance(item.get("inputs"), dict):
                    parsed.append(item["inputs"])
            if len(parsed) >= 15:
                live = pd.DataFrame(parsed)
                overlap = [c for c in feature_cols if c in live.columns]
                if overlap:
                    current_df = live[overlap].copy()
                    feature_cols = overlap
                    source_note = f"Comparing against {len(current_df)} live inference events"
            else:
                source_note = f"Only {len(parsed)} live events logged; comparing reference sample self-check"
        except Exception:
            pass

    if simulate_shift:
        for col in feature_cols[:3]:
            std = float(current_df[col].std() or 1.0)
            current_df[col] = pd.to_numeric(current_df[col], errors="coerce") + 1.8 * std
        source_note = "Simulated distribution shift applied to top 3 delegation features"

    try:
        from src.monitoring.drift import compute_drift_report

        report = compute_drift_report(ref_df, current_df, feature_cols, psi_warn=0.15, psi_alert=0.25)
    except Exception as exc:
        return (
            render_status_badge("warning") + f' <span style="margin-left:8px;color:#4B5568;font-size:13px;">Drift module error: {html.escape(str(exc))}</span>',
            make_drift_psi_bar(None),
        )

    status = str(report.get("overall_status", "healthy"))
    max_psi = float(report.get("max_psi", 0.0) or 0.0)
    drifted = report.get("drifted_features", []) or []
    detail = f"Max PSI: {max_psi:.4f} | Drifted features: {', '.join(drifted) if drifted else 'None'} | {source_note}"
    banner = (
        f'<div class="p24-callout" style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">'
        f"{render_status_badge(status)}"
        f"<span>{html.escape(detail)}</span></div>"
    )
    return banner, make_drift_psi_bar(report, psi_warn=0.15, psi_alert=0.25)


def _run_dry_retrain(project_root: Path) -> str:
    cmd = [
        sys.executable,
        "-m",
        "src.ml.retrain",
        "--dry-run-email",
        "--simulate-drift",
        "--offline",
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except Exception as exc:
        return f'<div class="p24-callout">Could not start retrain CLI: {html.escape(str(exc))}</div>'

    last_run = _load_json(project_root / "reports" / "retrain_last_run.json")
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "Unknown error").strip()[-400:]
        return f'<div class="p24-callout"><strong>Retrain exit {proc.returncode}:</strong> <code>{html.escape(err_tail)}</code></div>'

    alert_info = last_run.get("alert_result") or last_run.get("alert") or {}
    if not isinstance(alert_info, dict):
        alert_info = {}
    status_txt = str(alert_info.get("status", last_run.get("status", "COMPLETED")))
    artifact = str(alert_info.get("artifact_path", "reports/alerts/"))
    return (
        f'<div class="p24-callout">'
        f"<strong>Dry-run complete.</strong> Alert status: <code>{html.escape(status_txt)}</code> | "
        f"Preview saved at: <code>{html.escape(artifact)}</code> | "
        f"Summary JSON: <code>reports/retrain_last_run.json</code>"
        f"</div>"
    )


def build_mlops_tab(
    project_root: Path,
    medals_bundle: dict[str, Any] | None,
    archetype_bundle: dict[str, Any] | None,
    logger: Any | None,
) -> dict[str, Any]:
    """Mount Tab 6 MLOps health, data quality, drift monitoring, and tracking links."""
    m_name = str(medals_bundle.get("model_name", "N/A")) if medals_bundle else "Not loaded"
    m_ver = str(medals_bundle.get("model_version", "N/A")) if medals_bundle else "N/A"
    m_metrics = (medals_bundle.get("metrics") or {}) if medals_bundle else {}
    mae_txt = f"{float(m_metrics['cv_mae']):.2f}" if "cv_mae" in m_metrics else "N/A"
    spearman_txt = f"{float(m_metrics['cv_spearman']):.3f}" if "cv_spearman" in m_metrics else "N/A"
    a_metrics = (archetype_bundle.get("metrics") or {}) if archetype_bundle else {}
    top3_txt = f"{float(a_metrics['top3_accuracy']) * 100:.1f}%" if "top3_accuracy" in a_metrics else "N/A"
    p24_sanity = a_metrics.get("paris2024_sanity") or {}
    p24_sub = (
        f"Rio 2016 holdout (Paris 7s: {float(p24_sanity['top3_accuracy']) * 100:.1f}%)"
        if "top3_accuracy" in p24_sanity
        else "Rio 2016 temporal holdout"
    )

    gr.HTML(
        value=render_section_head(
            "Active Production Models",
            "Loaded from local joblib bundles produced and versioned via W&B Artifacts.",
        ),
        elem_classes=["p24-bare-html"],
    )
    gr.HTML(
        value=render_metric_cards([
            ("Medal Forecaster", f"{m_name}", f"Alias: production / {m_ver}"),
            ("CV MAE", mae_txt, "5-fold stratified"),
            ("CV Spearman", spearman_txt, "Medal rank correlation"),
            ("Sport DNA Top-3 Acc", top3_txt, p24_sub),
        ], columns=4),
        elem_classes=["p24-bare-html"],
    )

    with gr.Row():
        with gr.Column(scale=6):
            gr.HTML(value=render_section_head("Medal Model Benchmark"), elem_classes=["p24-bare-html"])
            gr.Dataframe(
                value=_benchmark_table(medals_bundle),
                interactive=False,
                wrap=False,
                buttons=["copy"],
            )
        with gr.Column(scale=6):
            gr.HTML(
                value=render_section_head(
                    "Data Quality Audit",
                    "Highlights zero height/weight replacements and ISO-3 mapping coverage.",
                ),
                elem_classes=["p24-bare-html"],
            )
            dq_data = _load_json(project_root / "reports" / "data_quality.json")
            gr.HTML(value=_data_quality_html(dq_data), elem_classes=["p24-bare-html"])

    gr.HTML(
        value=render_section_head(
            "Live Inference Telemetry",
            "Reads the thread-safe JSONL event log written by AI Studio predictions.",
        ),
        elem_classes=["p24-bare-html"],
    )
    telemetry_html = gr.HTML(value=_build_telemetry_html(logger), elem_classes=["p24-bare-html"])
    refresh_tel_btn = gr.Button("Refresh Telemetry", variant="secondary", size="sm")

    gr.HTML(
        value=render_section_head(
            "Feature Drift & Automated Retrain Preview",
            "PSI warning threshold: 0.15 | Alert threshold: 0.25",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        check_drift_btn = gr.Button("Run Live Drift Check", variant="primary", scale=3)
        sim_drift_btn = gr.Button("Simulate Shifted Batch", variant="secondary", scale=3)
        retrain_btn = gr.Button("Run Dry-Run Retrain & Email Preview", variant="secondary", scale=4)

    init_banner, init_fig = _run_drift_check(medals_bundle, logger, simulate_shift=False)
    drift_banner = gr.HTML(value=init_banner, elem_classes=["p24-bare-html"])
    drift_plot = gr.Plot(value=init_fig, show_label=False)
    retrain_status = gr.HTML(value="", elem_classes=["p24-bare-html"])

    gr.HTML(
        value=render_section_head("Experiment Tracking & Source"),
        elem_classes=["p24-bare-html"],
    )
    sweep_url = str(medals_bundle.get("sweep_url", "")) if medals_bundle else ""
    medals_run_url = str(medals_bundle.get("wandb_url", "")) if medals_bundle else ""
    arch_run_url = str(archetype_bundle.get("wandb_url", "")) if archetype_bundle else ""
    links = [
        f'<a class="p24-ext-link" href="{WANDB_PROJECT_URL}" target="_blank" rel="noopener noreferrer">Open W&amp;B Project (paris24-mlops)</a>'
    ]
    if sweep_url:
        links.append(f'<a class="p24-ext-link" href="{html.escape(sweep_url, quote=True)}" target="_blank" rel="noopener noreferrer">Medal Model Sweep</a>')
    if medals_run_url:
        links.append(f'<a class="p24-ext-link" href="{html.escape(medals_run_url, quote=True)}" target="_blank" rel="noopener noreferrer">Medal Run</a>')
    if arch_run_url:
        links.append(f'<a class="p24-ext-link" href="{html.escape(arch_run_url, quote=True)}" target="_blank" rel="noopener noreferrer">Sport DNA Run</a>')
    links.append(f'<a class="p24-ext-link" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repository</a>')
    gr.HTML(
        value=f'<div class="p24-link-row">{"".join(links)}</div>',
        elem_classes=["p24-bare-html"],
    )

    refresh_tel_btn.click(fn=lambda: _build_telemetry_html(logger), outputs=[telemetry_html])
    check_drift_btn.click(
        fn=lambda: _run_drift_check(medals_bundle, logger, simulate_shift=False),
        outputs=[drift_banner, drift_plot],
    )
    sim_drift_btn.click(
        fn=lambda: _run_drift_check(medals_bundle, logger, simulate_shift=True),
        outputs=[drift_banner, drift_plot],
    )
    retrain_btn.click(
        fn=lambda: _run_dry_retrain(project_root),
        outputs=[retrain_status],
    )

    return {
        "telemetry_html": telemetry_html,
        "refresh_telemetry_fn": lambda: _build_telemetry_html(logger),
        "drift_banner": drift_banner,
        "drift_plot": drift_plot,
        "retrain_status": retrain_status,
    }
