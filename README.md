# Olympics Analytics & MLOps (1896-2024)

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0B4F9C)
![Data Scope](https://img.shields.io/badge/Olympic%20History-1896--2024-C99A2E)
![Live App](https://img.shields.io/badge/Live%20App-Railway-0B4F9C)
![W&B Public](https://img.shields.io/badge/W%26B-Public%20Project-123456)
![Tests](https://img.shields.io/badge/pytest-33%20passed-2ea44f)
![Lint](https://img.shields.io/badge/ruff-passed-2ea44f)
![SMTP](https://img.shields.io/badge/SMTP%20Alerts-Verified-2ea44f)

End-to-end descriptive analytics dashboard, explainable machine learning suite, and closed-loop MLOps monitoring platform spanning **128 years of Summer Olympic history (1896-2024)**. Rather than plotting a single raw CSV, the platform merges audited **Paris 2024** operational data (`piterfm/paris-2024-olympic-summer-games`, `11,113` athletes) with **120 Years of Olympic History** (`heesoo37/120-years-of-olympic-history-athletes-and-results`, `85,156` complete historical biometric records through Rio 2016).

Submitted for the **Software Engineering for Data Science (SEDS)** module, **2CS IASD (Group 4)**, Ecole Superieure en Informatique de Sidi Bel Abbes (ESI-SBA), 2026-2027.

| Field | Details |
| --- | --- |
| Author | Chouari Mohammed Anes (2CS IASD, Group 4) |
| Email | `ma.chouari@esi-sba.dz` |
| Repository | https://github.com/Anes-chr/paris24-mlops |
| Live Gradio App (Railway, Primary) | https://paris24-mlops-production.up.railway.app |
| Hugging Face Space (Static Portal wrapping Railway) | https://huggingface.co/spaces/anes-chr/paris24-mlops |
| W&B Project (Public) | https://wandb.ai/chanmed002-esi-sba/paris24-mlops |
| W&B Sweep (Medal Forecaster) | https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/sweeps/03rri15h |
| Technical Report (PDF) | [report/Paris24_MLOps_Report.pdf](report/Paris24_MLOps_Report.pdf) |

## What Sets This Project Apart

| Dimension | Typical Single-Dataset Dashboard | This Platform (1896-2024) |
| --- | --- | --- |
| **Data Scope** | Single Paris 2024 snapshot CSV | **128-year multi-source pipeline**: Paris 2024 (`11,113` athletes) + 1896-2024 aggregated history (`30` editions, `3,016` NOC-edition rows, `85,156` complete historical biometric rows) |
| **Data Quality** | Raw plots with silent zeros and duplicates | Programmatic audit fixing 5 defects (`0 -> NaN` height/weight, `47` false medallists, `INA` medal mismatch, `288 -> 329` events, `2,039` venue aliases) |
| **Model Selection** | Single default tree model | 6 regressors + Bayesian W&B sweep + 3 classifiers + KMeans silhouette selection; chooses `Ridge` (`MAE 1.451`) because it beats trees on extreme extrapolation |
| **Validation Rigor** | Random split across mixed years | Strict **Rio 2016 temporal holdout** (`74,191` train `<2016`, `10,956` test `2016`) + honest Rugby Sevens biometric scope disclosure |
| **Explainability** | Bare point prediction | Local SHAP waterfalls, 90% quantile prediction bands, and separate OOF residual vs live What-If views |
| **Production MLOps** | Notebook-only demo | Public W&B artifact registry, non-blocking queue logger, PSI/KS drift checks, promotion gate, **live TLS SMTP alerts** (`From: Olympics Analytics & MLOps`), Docker, CI/CD, and `33` passing tests |

## Architecture

```mermaid
flowchart LR
    K["Kaggle Datasets<br/>(Paris 2024 + History)"] --> I["src/data/ingest.py<br/>SHA-256 manifest"]
    I --> P["src/data/preprocess.py<br/>0->NaN fix, ISO3, GPS"]
    P --> V["src/data/validate.py<br/>data_quality.json"]
    P --> F["src/data/features.py & build_history_tables.py<br/>noc_features, archetypes, history_*"]
    F --> M["src/ml/<br/>Medals, Sport DNA, Twins, Clusters"]
    M --> W["W&B Artifacts & Sweeps<br/>paris24-mlops (Public)"]
    M --> B["models/*.joblib"]
    F --> U["app.py (Gradio 6)<br/>7 Tabs + Global Filters"]
    B --> U
    U --> L["InferenceLogger<br/>logs/inference_log.jsonl"]
    L --> D["src/monitoring/drift.py<br/>PSI + KS test"]
    D --> R["src/ml/retrain.py<br/>Promotion gate v1 vs v2"]
    R --> A["src/monitoring/alerts.py<br/>SMTP TLS email alerts"]
    R --> W
```

## Platform Overview

1. **Global Reactive Filters (Tabs 1 to 5):** Multiselect filters for Country (NOC), Sport, and Medal Type (`Gold`, `Silver`, `Bronze`) with a Reset control. Verified on `FRA` + `ALG`, updating Paris 2024 KPIs dynamically from `11,113 athletes / 206 countries / 329 events / 1,044 medals` to `647 athletes / 2 countries / 63 events / 67 medals (G: 18, S: 26, B: 23)` and Historical Trends all-time totals to `854` medals.
2. **Overview and KPIs:** Total athletes, countries, sports, events (deduplicated on `discipline` + `event` = 329), and medals; compact reactive `1896-2024` historical context strip; medal distribution donut; top 10 standings; and inline JS `Daily Medal Progression` bar race (pre-rendered Frame 0, zero iframe blanking, Play/Pause/slider controls).
3. **Global and Continental View:** `Dataset Scope` toggle switching choropleth and comparison bars between `Paris 2024` and `All-Time (1896-2024)` (`17,096` team-deduplicated medals across 30 editions), ISO-3 choropleth map (`total`, `gold`, `medals_per_10_athletes`), and hierarchy sunburst/treemap (`Continent -> Country -> Sport -> Medals`).
4. **Athletes and Profiles:** Searchable athlete profile cards with safe SVG monogram fallbacks, age distribution plots, gender parity breakdown by sport, and a historical female-share milestone strip (`1896`: `0.0%`, `1960`: `11.5%`, `2000`: `38.2%`, `2016`: `45.0%`, `2024`: `49.1%`). Missing source values (`height == 0`, `weight == 0`) display as `Not reported`.
5. **Schedule and Venues:** Interactive competition Gantt timeline (`px.timeline`) and OpenStreetMap venue map (`px.scatter_map`, zero API key required) covering Paris Metro, Ile-de-France, regional France, and Tahiti.
6. **Historical Trends (1896-2024):** Four KPI cards (`Summer Editions`: `30`, `Games Span`: `1896-2024`, `Female Share Rise`: `0.0% -> 49.1%`, reactive `All-Time Medals`), scope callout noting `1906` Intercalated Games, omitted `Tokyo 2020`, and Paris 2024 discipline count (`45` vs `34` in Rio 2016), growth timeline (Athletes, Events, Countries, Total Medals), 128-year gender parity area chart, NOC medal trajectory (reactive to global NOC filter), sport-family body evolution, and searchable All-Time NOC Leaders table.
7. **AI Studio (3 Sub-Tabs):**
   - **NOC Medal Forecaster and What-If:** Country presets and delegation sliders returning point forecasts, 90% quantile intervals (`q05` to `q95`), expected rank, local SHAP waterfall attribution, and overperformance rankings.
   - **Sport DNA and Olympian Twin Finder:** Age, height, weight, and sex inputs returning top 3 sport family probabilities, radar comparison against medalist medians, local SHAP plot, and `Twin Search Pool` radio switching across `All History 1896-2024` (`85,458` deduplicated rows), `Olympic Medallists` (`13,697` rows), and `Paris 2024` (`316` Rugby Sevens rows) via vectorized numpy Euclidean search (`src/ml/historical_twins.py`).
   - **Delegation Strategy Clusters:** Standardized `KMeans` + 2D PCA segmentation of all 206 NOCs.
   - **User Feedback Logging:** Helpful / Off target buttons with optional comment linked to each prediction via UUID `event_id`.
8. **MLOps and Model Health:** Active model metrics, data quality audit summary (including 3 historical dataset rows), inference count, p50/p95 latency, feedback rate, live PSI drift chart, and drift-check / retrain controls.

## Key Results

### Data Audit (`reports/data_quality.json`, `overall_passed: true`)

| Metric / Defect Remediated | Count / Rate | Handling |
| --- | --- | --- |
| Paris 2024 athletes, medals, schedules, venues | `11,113` / `1,044` / `3,895` / `35` | Typed Parquet tables under `data/processed/` (~3.9 MB) |
| Zero-encoded missing height (`height == 0`) | `6,032` rows (`54.31%` missing) | Replaced `0 -> NaN`; rendered as `Not reported` |
| Zero-encoded missing weight (`weight == 0.0`) | `10,792` rows (`97.16%` missing) | Replaced `0.0 -> NaN`; rendered as `Not reported` |
| Invalid `medallists.csv` rows (`is_medallist == False`) | `47` rows | Excluded prior to profile joins |
| Raw `medals_total.csv` mismatch (`INA`: 2 vs 3) | `1` discrepancy | Recomputed directly from `medals.csv` (sum = `1,044`) |
| Colliding generic event labels (`Men`, `Women`) | `288 -> 329` events | Deduplicated on `["discipline", "event"]` |
| Schedule venue string aliases | `2,039` replacements | Normalized to `35` GPS venues (`0` orphans) |
| NOC to ISO-3 / Continent mapping | `204/206` (`99.03%`) / `100%` | Only `AIN` and `EOR` lack sovereign ISO-3 codes |
| Historical 1896-2024 rollup tables | `30` editions / `3,016` NOC-editions / `249` sport-trend rows | Compact `60.7 KB` Parquet tables via `src/data/build_history_tables.py` (`17,096` medals; Tokyo 2020 omitted in Kaggle source) |

### Model Benchmarks (`reports/ml_metrics.json`)

| Task | Selected Model | Best Alternative | Primary Metrics |
| --- | --- | --- | --- |
| NOC Medal Forecaster (5-fold CV, `n = 206`) | `Ridge` (`alpha=10.0`) | `XGBRegressor` (tuned) MAE `1.840` | MAE `1.451`, RMSE `2.890`, Spearman `0.811`, R2 `0.959` |
| Sport DNA Classifier (Rio 2016 holdout, `n = 10,956`) | `LGBMClassifier` | `CatBoostClassifier` F1 `0.289` | Macro F1 `0.293`, Top-3 Acc `0.650`, Log Loss `1.859` |
| Delegation Clustering (`n = 206`) | `KMeans` (`k = 3`) | `k = 4` silhouette `0.250` | Silhouette `0.265`, 2D PCA variance `0.672` |

`Ridge` outperforms tree ensembles on `n = 206` NOCs because axis-aligned trees cannot extrapolate beyond training-fold maxima (such as `USA = 126`). All `316` Paris 2024 athletes with complete positive height and weight compete in `Rugby Sevens`, so Sport DNA uses the Rio 2016 temporal holdout (`74,191` train `<2016`, `10,956` test `2016`) and reports Paris 2024 separately as a sanity check (`Top-3 = 0.633`).

### Weights & Biases Artifacts (Public Project)

- Project Dashboard: [paris24-mlops](https://wandb.ai/chanmed002-esi-sba/paris24-mlops)
- Data Pipeline (`paris24-raw`, `paris24-processed`): [run y6pqbz0k](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/y6pqbz0k)
- Medal Forecaster Bayesian Sweep (10 trials): [sweep 03rri15h](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/sweeps/03rri15h)
- Medal Forecaster (`paris24-medals-model`, aliases `production`, `v1`): [run 21e7lyq4](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/21e7lyq4)
- Sport DNA (`paris24-archetype-model`, aliases `production`, `v1`): [run d1x3sqqc](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/d1x3sqqc)
- NOC Clusters (`paris24-noc-clusters`, aliases `production`, `v1`): [run 2erbhi0r](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/2erbhi0r)
- Simulated Drift Retrain and Alert: [run lk0md2yf](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/lk0md2yf)

### Verification Summary

| Check | Status | Details |
| --- | --- | --- |
| Lint (`ruff check src app.py tests`) | Passed | Exit code `0`, zero findings |
| Unit and Integration Tests (`pytest tests -q`) | `33 passed` | Data, history tables, twin pools, ML bundles, drift, isolated SMTP alerts, UI charts (`0` skips from `Mini_project/`) |
| Simulated Drift + Retraining Gate | Passed | `max_psi = 9.2349` (11/12 features drifted); worse LightGBM challenger (`1.9995`) rejected vs Ridge (`1.4506`) |
| SMTP Incident Alert Delivery | `SENT` | Verified live via `smtp.gmail.com:587` STARTTLS to `ma.chouari@esi-sba.dz` |
| Live Deployment (Railway) | HTTP 200 | Containerized Gradio app live at `paris24-mlops-production.up.railway.app` (141 components prior to 7-tab update) |
| Gradio UI Smoke Check | HTTP 200 | 7 tabs, inline JS medal race (`Day 1/16 -> Day 5/16`), All-Time toggle, 3 twin pools, zero JS/page errors |
| W&B Public Visibility | Public | Unauthenticated GraphQL returned `USER_READ`; HTTP 200 verified |

## Running the Application

Processed Parquet tables (`data/processed/`) and trained model bundles (`models/`) are included in the repository so the dashboard runs immediately without requiring Kaggle credentials.

### Local Python

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
python app.py
# Dashboard available at http://127.0.0.1:7860
```

### Docker

```bash
docker compose up --build
# Dashboard available at http://localhost:7860
```

### Pipeline Reproduction and Tests

```bash
python -m src.data.pipeline
python -m src.data.build_history_tables
python -m src.ml.train_medals
python -m src.ml.train_archetype
python -m src.ml.cluster_nocs

ruff check src app.py tests
pytest tests -q
python -m src.ml.retrain --dry-run-email --simulate-drift --offline
```

## Monitoring and Alerting Configuration

`src/monitoring/alerts.py` uses Python's standard-library `smtplib` (STARTTLS on port `587` or SSL on port `465`) to deliver plain-text and HTML incident reports with sender display name **`Olympics Analytics & MLOps`** whenever drift triggers retraining. Required runtime variables are documented in [.env.example](.env.example): `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, and `ALERT_TO_EMAIL` (plus `WANDB_API_KEY`, `WANDB_PROJECT`, and `WANDB_ENTITY`, all configured and active on the live Railway deployment). When SMTP variables are omitted in offline environments, rendered `.eml` and `.html` previews are written to `reports/alerts/` with status `SAVED_DRY_RUN`.

## Known Constraints and Hosting Notes

- **Limited to one modern Games edition for medal error bounds (no Tokyo 2020 in source):** The historical Kaggle file ends at Rio 2016 and skips Tokyo 2020, so the medal model trains on `n = 206` NOCs from Paris 2024 with older rolling history. That tight sample makes the 90% interval cover `77.7%` of countries out of fold.
- **Most Paris 2024 athletes lack weight data (source CSV omission):** After replacing zero placeholders with `NaN`, `97.16%` of Paris 2024 athletes have no reported weight, so only `316` Rugby Sevens players report both height and weight. The Twin Finder defaults to `All History 1896-2024` (`85,458` deduplicated rows across all 10 sport families) and also offers `Olympic Medallists` (`13,697`) and `Paris 2024` (`316` Rugby Sevens) pools rather than fabricating imputed values.
- **Local container prediction counter resets on Railway redeploy:** `WANDB_API_KEY` is already configured and active on the live Railway app for durable experiment and artifact tracking, while the on-disk `logs/inference_log.jsonl` file inside the container resets whenever Railway restarts or redeploys the service.
- **Hosting platform (Railway primary, Hugging Face Static portal):** Free-tier Hugging Face CPU/Docker Spaces require a paid PRO plan (HTTP `402`), so the live containerized Gradio app runs primarily on Railway (`https://paris24-mlops-production.up.railway.app`). The Hugging Face Space (`https://huggingface.co/spaces/anes-chr/paris24-mlops`) provides a free Static portal framing the live Railway service.

## Documentation

- [report/Paris24_MLOps_Report.pdf](report/Paris24_MLOps_Report.pdf): Formal ESI-SBA technical report (LaTeX source in `report/Paris24_MLOps_Report.tex`)
- [docs/architecture.md](docs/architecture.md): System design, data lineage, MLOps loop, and engineering tradeoffs
- [docs/model_card.md](docs/model_card.md): Formal model cards, benchmarks, bias audit, and monitoring thresholds
- [SEDS_2026_Team_Project.ipynb](SEDS_2026_Team_Project.ipynb): Course brief and summary verification notebook
