# 6-Minute Video Demo Script

Target runtime: **~6:00** (1080p, 1440x900 browser window, clean desktop, no personal notifications or `.env` visible).

## Pre-Recording Checklist

- `app.py` running locally on `http://127.0.0.1:7860` (or live hosted Space: `https://anes-chr-paris24-mlops.hf.space`).
- Browser tabs ready:
  1. Gradio Dashboard (`https://anes-chr-paris24-mlops.hf.space` or `http://127.0.0.1:7860`)
  2. GitHub Repository (`https://github.com/Anes-chr/paris24-mlops`)
  3. W&B Project (`https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops`)
  4. VS Code / terminal ready in `Mini_project/` with `reports/alerts/` openable.
- Test run of `python -m src.ml.retrain --dry-run-email --simulate-drift --offline` completed once beforehand (or run live at 05:00).

---

## Segment 1: Hook & Architecture (0:00 - 0:40)

- **On screen:** README architecture Mermaid diagram or `app.py` landing screen (Tab 1).
- **Voiceover:**
  > "This is my Paris 2024 Olympics analytics and MLOps platform, built with Gradio 6.28, Plotly, scikit-learn/LightGBM, and Weights & Biases. It combines four interactive analytical views with three ML workflows and a closed-loop monitoring pipeline that checks for drift, gates retraining, and builds SMTP incident alerts."

## Segment 2: Global Filters & Tab 1 - Overview (0:40 - 1:30)

- **Actions:**
  - Point to the 5 KPI cards (`11,113` athletes, `206` countries, `329` events, `1,044` medals), Medal Donut, Top 10 Standings bar chart (`Gold`, `Silver`, `Bronze`), and Daily Cumulative Medal Race.
  - Select `FRA - France` and `ALG - Algeria` in the global Country (NOC) filter. Pause briefly so KPIs update to `647` athletes, `2` countries, `63` events, and `67` medals (`G 18 / S 26 / B 23`).
  - Click Reset to restore the full Games.
- **Voiceover:**
  > "The top filter bar updates all four analytical tabs reactively. Overview tracks athletes, countries, sports, 329 deduplicated events, and 1,044 medals. Filtering to France and Algeria recalculates every KPI and chart down to 647 athletes and 67 medals, and Reset restores the full dataset."

## Segment 3: Tab 2 - Global & Continental (1:30 - 2:10)

- **Actions:**
  - Switch to Tab 2.
  - Toggle the choropleth metric (`total`, `gold`, `medals_per_10_athletes`).
  - Switch the hierarchy chart between Sunburst and Treemap and click into a continent.
- **Voiceover:**
  > "Tab 2 handles geography. I built an explicit IOC-to-ISO3 table mapping 204 of 206 NOCs and 90 of 92 medalling countries, so nations like Germany, Netherlands, Switzerland, and Algeria render accurately instead of dropping off the map. Only AIN and EOR have no ISO-3 code. You can toggle raw totals, gold, and medals per 10 athletes, then drill down Continent to Country to Sport."

## Segment 4: Tab 3 - Athletes & Data Quality Fix (2:10 - 2:55)

- **Actions:**
  - Switch to Tab 3.
  - Search for one athlete with reported measurements and one athlete showing `Not reported`.
  - Hover over the Age violin plot and Gender parity bar chart.
- **Voiceover:**
  > "In the raw Paris 2024 CSV, missing height and weight were stored as zero: 6,032 height zeros and 10,792 weight zeros. Leaving zeros skews age and BMI plots. Preprocessing converts them to NaN and records the exact counts in `reports/data_quality.json`, so cards print `Not reported` and fall back to monogram SVGs when remote photos fail."

## Segment 5: Tab 4 - Schedule & Venue Map (2:55 - 3:35)

- **Actions:**
  - Switch to Tab 4.
  - Filter the Gantt timeline by sport or date.
  - Toggle the Paris venue map zoom (`Paris Metro`, `Ile-de-France`, `All France + Tahiti`).
- **Voiceover:**
  > "Tab 4 shows competition schedules via an interactive Gantt timeline and all 35 venues using Plotly `scatter_map` with OpenStreetMap tiles, requiring no Mapbox token. Switching the zone filter zooms between central Paris, Ile-de-France, and regional venues all the way out to surfing in Tahiti."

## Segment 6: Tab 5 - AI Studio & Feedback Logging (3:35 - 4:45)

- **Actions:**
  - **Sub-tab A (NOC Medal Forecaster):** Pick `FRA` preset, raise `n_athletes` or `n_events_entered`, click Predict. Point at predicted count, 90% interval (`q05` to `q95`), expected rank, SHAP waterfall, and overperformance chart (`USA +15.6`, `NED +10.0`, `FRA +8.4`, `GER -17.2`).
  - **Sub-tab B (Sport DNA & Twins):** Enter sample inputs (`age=24, height_cm=192, weight_kg=88, sex=M`), run prediction. Show top 3 sport families, radar comparison, SHAP plot, and 3 Paris 2024 Rugby Sevens twin cards (explicitly noting the 316-athlete scope!).
  - **Sub-tab C (Delegation Clusters):** Show the PCA scatter (`k=3`, silhouette `0.265`) and rounded cluster summary table.
  - Click **Helpful** in the feedback panel and submit a short comment (`"Intervals match expected range"`).
- **Voiceover:**
  > "Tab 5 houses three ML workflows. First, the Medal Forecaster uses Ridge with alpha 10, which beat boosted trees with MAE 1.45 and R2 0.96 because trees cannot extrapolate USA's 126 medals on 206 countries. Second, Sport DNA was evaluated on a Rio 2016 temporal holdout across 10 sport families with 65% top-3 accuracy, because all 316 Paris 2024 athletes with both height and weight are Rugby Sevens. Third, KMeans groups delegations into three clusters. Submitting feedback links your rating to the prediction's event ID through the non-blocking logger."

## Segment 7: Tab 6 - MLOps Health, W&B & Email Alert (4:45 - 6:00)

- **Actions:**
  - Switch to Tab 6. Point at active model metrics (`Ridge` MAE `1.451`, Rio 2016 Sport DNA `65.0%`, Paris 7s `63.3%`), zero-height/weight data audit, latency percentiles, feedback rate, and PSI chart.
  - Click **Run Live Drift Check** (or switch to terminal and run `python -m src.ml.retrain --dry-run-email --simulate-drift --offline`).
  - Open the generated `.html` alert preview from `reports/alerts/` showing challenger rejection (`LGBMRegressor_challenger` MAE `2.00` vs production `Ridge` `1.45`).
  - Switch to the **W&B** browser tab (`paris24-mlops`): show sweep `03rri15h`, dataset/model artifacts (`production`, `v1`), and drift run `lk0md2yf`.
- **Voiceover:**
  > "Tab 6 shows operational health: active metrics, the zero-height/weight audit, latency percentiles, feedback rate, and PSI plus KS drift tests. When simulated drift pushes max PSI to 9.23 across 11 features, the retrain script trains a challenger, runs the promotion gate, rejects the worse LightGBM candidate so Ridge stays in production, and writes an incident report via stdlib SMTP. Without SMTP secrets, it saves the exact `.eml` and `.html` preview instead of faking delivery. Everything ties back to Weights & Biases for dataset lineage, sweeps, and model versioning. Thank you for watching."
