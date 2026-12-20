---
title: Paris 2024 Olympics Analytics & MLOps
emoji: "\U0001F3C5"
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.28.0
app_file: app.py
pinned: false
---

# Paris 2024 Olympics Analytics and MLOps Dashboard

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0B4F9C)
![Gradio 6.28](https://img.shields.io/badge/gradio-6.28-C99A2E)
![W&B](https://img.shields.io/badge/tracking-Weights%20%26%20Biases-172033)
![Tests](https://img.shields.io/badge/pytest-27%20passed-2ea44f)
![Lint](https://img.shields.io/badge/ruff-passed-2ea44f)

Analytics dashboard, predictive modeling suite, and drift-monitoring pipeline built on the Paris 2024 Summer Olympics dataset (`piterfm/paris-2024-olympic-summer-games`) combined with historical Olympic records (`heesoo37/120-years-of-olympic-history-athletes-and-results`, through Rio 2016).

Built for the SEDS 2026 team project (2CS).

## Links

- GitHub Repository: `https://github.com/<your-username>/<your-repo>` (update after push)
- Live App (Hugging Face Spaces): `https://huggingface.co/spaces/<your-hf-username>/<your-space>` (update after deploy)
- W&B Project: https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops
- W&B Sweep (Medal Forecaster): https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/sweeps/03rri15h
- Video Demo: `<add-video-link-after-recording>`

## Team

| Member | Role | Main Areas |
| --- | --- | --- |
| `<Member 1>` | Data & Feature Engineering | Ingestion, validation, `src/data/`, W&B dataset lineage |
| `<Member 2>` | Machine Learning | Medal forecaster, Sport DNA, clustering, SHAP, `src/ml/` |
| `<Member 3>` | MLOps & Deployment | Drift detection, inference logging, SMTP alerts, CI/CD, Docker |
| `<Member 4>` | Analytics & Gradio UI | Dashboard tabs, Plotly charts, theme, `src/ui/`, `app.py` |

## Architecture

```mermaid
flowchart LR
    K["Kaggle Datasets<br/>(Paris 2024 + History)"] --> I["src/data/ingest.py<br/>SHA-256 manifest"]
    I --> P["src/data/preprocess.py<br/>0->NaN fix, ISO3, GPS"]
    P --> V["src/data/validate.py<br/>data_quality.json"]
    P --> F["src/data/features.py<br/>noc_features + archetypes"]
    F --> M["src/ml/<br/>Medals, Sport DNA, Clusters"]
    M --> W["W&B Artifacts & Sweeps<br/>paris24-mlops"]
    M --> B["models/*.joblib"]
    F --> U["app.py (Gradio 6)<br/>6 Tabs + Global Filters"]
    B --> U
    U --> L["InferenceLogger<br/>logs/inference_log.jsonl"]
    L --> D["src/monitoring/drift.py<br/>PSI + KS test"]
    D --> R["src/ml/retrain.py<br/>Promotion gate v1 vs v2"]
    R --> A["src/monitoring/alerts.py<br/>SMTP email + .eml/.html"]
    R --> W
```

## Features

1. **Global Filters (Tabs 1 to 4):** Filter by country (NOC), sport, and medal type (`Gold`, `Silver`, `Bronze`) with a reset control. Verified with `FRA` + `ALG`: updates cleanly from `11,113 athletes / 206 countries / 329 events / 1,044 medals` to `647 athletes / 2 countries / 63 events / 67 medals (G 18, S 26, B 23)`.
2. **Overview & KPIs:** Total athletes, countries, sports, events (deduplicated on `discipline` + `event` = 329), and medals, medal distribution donut, top 10 standings, and cumulative daily medal race.
3. **Global & Continental View:** ISO-3 choropleth map (`total`, `gold`, `medals_per_10_athletes`), hierarchy sunburst/treemap (`Continent -> Country -> Sport -> Medals`), and side-by-side comparison bars.
4. **Athletes & Profiles:** Searchable athlete profile cards with safe SVG monogram fallback, age violin/box plots, and gender parity chart by sport. Raw `height == 0` and `weight == 0` display as `Not reported`.
5. **Schedule & Venues:** Interactive Gantt timeline (`px.timeline`) and Paris 2024 venue map (`px.scatter_map` with OpenStreetMap tiles, no API key required) covering Paris Metro, Ile-de-France, regional France, and Tahiti.
6. **AI Studio (3 sub-tabs):**
   - **NOC Medal Forecaster & What-If:** Country presets and sliders returning point prediction, 90% quantile prediction interval (`q05` to `q95`), expected rank, local SHAP waterfall, and overperformance leaderboard.
   - **Sport DNA & Olympian Twin Finder:** Age, height, weight, and sex inputs returning top 3 sport family probabilities, radar chart against medalist medians, local SHAP plot, and 3 nearest Paris 2024 athlete matches.
   - **Delegation Strategy Clusters:** KMeans + 2D PCA view of NOC delegation profiles.
   - **Feedback Panel:** Helpful / Off target buttons plus optional comment logged via `InferenceLogger`.
7. **MLOps & Model Health:** Active model metrics, data quality audit summary (including zero-height/weight counts), inference count, p50/p95 latency, feedback rate, live PSI drift chart, and manual drift-check / dry-run retrain controls.

## Key Results

### Data Audit (`reports/data_quality.json`, `overall_passed: true`)

- Paris 2024 processed tables: `11,113` athletes, `1,044` medals, `92` medalling NOCs, `3,895` schedule rows, `35` venues (all with GPS coordinates and zone).
- Raw sentinel `height == 0` converted to `NaN`: `6,032` rows (plus `3` raw NaN; `54.31%` missing after cleaning).
- Raw sentinel `weight == 0` converted to `NaN`: `10,792` rows (plus `5` raw NaN; `97.16%` missing after cleaning).
- Athletes with both `height_cm > 0` and `weight_kg > 0` in Paris 2024: `316` rows, all in `Rugby Sevens` (`Ball/Court Team`).
- `medallists.csv` rows with `is_medallist == False` excluded: `47`.
- Raw `medals_total.csv` discrepancy fixed: `INA` listed `2` instead of `3` in `medals.csv`; `medals_total.parquet` is aggregated from `medals.csv` so totals match `1,044`.
- Schedule venue normalization: `2,039` alias replacements applied, `0` orphan venues.
- NOC to ISO-3 coverage: `204/206` all NOCs (`99.03%`), `90/92` medalling NOCs (`97.83%`); only `AIN` and `EOR` lack ISO-3 codes. Continent coverage: `100%`.
- Feature tables: `noc_features.parquet` (`206` rows, `0` NaN targets), `athlete_archetypes.parquet` (`85,472` rows: `85,156` history through 2016 + `316` Paris 2024, zero non-positive biometrics).

### Model Benchmarks (`reports/ml_metrics.json`)

| Task | Selected Model | Best Tree / Baseline | Primary Metrics |
| --- | --- | --- | --- |
| NOC Medal Forecaster (5-fold CV, n=206) | `Ridge` (`alpha=10.0`) | `XGBRegressor(poisson-tuned)` MAE `1.840` / `PoissonRegressor` MAE `2.840` | MAE `1.451`, RMSE `2.890`, Spearman `0.811`, R2 `0.959` |
| Sport DNA Classifier (Rio 2016 holdout, n=10,956) | `LGBMClassifier` | `CatBoostClassifier` F1 `0.289` / `LogisticRegression` F1 `0.237` | Macro F1 `0.293`, Top-3 Acc `0.650`, Log Loss `1.859` |
| Delegation Clustering (n=206) | `KMeans` (`k = 3`) | `k=4` sil `0.250` | Silhouette `0.265`, 2D PCA var `0.672` |

Why `Ridge` beat gradient boosted trees on Medal Forecaster: with only `206` NOCs, tree ensembles cannot extrapolate past training-fold maxima (for example `USA = 126`), whereas regularized linear `Ridge` extrapolates smoothly. On Sport DNA, all `316` Paris 2024 athletes with valid biometrics are Rugby Sevens, so multi-class evaluation uses the Rio 2016 temporal holdout (`74,191` train `<2016`, `10,956` test `2016`) and Paris 2024 is reported separately as a sanity check (`top3_accuracy = 0.633`, `top1_accuracy = 0.092`).

Full benchmark tables, W&B run links, leakage notes, and monitoring thresholds are in [docs/model_card.md](docs/model_card.md).

### W&B Runs & Artifacts (`paris24-mlops`)

- Data pipeline (`paris24-raw`, `paris24-processed`): [y6pqbz0k](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/y6pqbz0k)
- Medal Forecaster sweep (10 Bayes trials): [03rri15h](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/sweeps/03rri15h)
- Medal Forecaster (`paris24-medals-model`, aliases `production`, `v1`): [21e7lyq4](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/21e7lyq4)
- Sport DNA (`paris24-archetype-model`, aliases `production`, `v1`): [d1x3sqqc](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/d1x3sqqc)
- NOC Clusters (`paris24-noc-clusters`, aliases `production`, `v1`): [2erbhi0r](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/2erbhi0r)
- Simulated drift retrain + alert run: [lk0md2yf](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/lk0md2yf)

### Verification Status

- `ruff check src app.py tests`: passed (exit 0)
- `pytest tests -q`: `27 passed` in `14.63s`
- Simulated drift + retrain dry-run (`python -m src.ml.retrain --dry-run-email --simulate-drift --offline`): exit 0, `status: drifted`, `max_psi: 9.234888` (11/12 numeric features drifted; `is_host` stayed `0.0`), challenger `LGBMRegressor_challenger` (`cv_mae = 1.9995`) rejected vs production `Ridge` (`cv_mae = 1.4506`, `delta = +0.5489`), `alert_result.status: SAVED_DRY_RUN` with `.eml` and `.html` written under `reports/alerts/`.
- Live Gradio smoke test (port `7865`): HTTP 200, zero JS console, page, or DOM errors; 9 Playwright screenshots verified across all 6 tabs and global filters.

## Quickstart (Local)

```bash
python -m venv --system-site-packages .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
```

Processed Parquet files (`data/processed/`) and trained bundles (`models/`) are included in the repository, so you can launch directly:

```bash
python app.py
# Opens on http://127.0.0.1:7860
```

To rebuild from raw Kaggle data and retrain models:

```bash
# 1. Data pipeline (orchestrator or individual stages)
python -m src.data.pipeline

# 2. Train models and save bundles under models/
python -m src.ml.train_medals
python -m src.ml.train_archetype
python -m src.ml.cluster_nocs
```

Run checks and simulated drift retraining:

```bash
ruff check src app.py tests
pytest tests -q
python -m src.ml.retrain --dry-run-email --simulate-drift --offline
```

## Quickstart (Docker)

```bash
cp .env.example .env
docker compose up --build
```

The container serves Gradio on `http://localhost:7860`.

## Deployment to Hugging Face Spaces

Set `HF_TOKEN` (write access) and `HF_SPACE_REPO` (`username/space-name`) in `.env` or your shell, then run:

```bash
# Preview which files will be uploaded without making network calls
python scripts/deploy_hf.py --space-id username/space-name --dry-run

# Create (if needed) and upload to a Gradio SDK Space
python scripts/deploy_hf.py --space-id username/space-name
```

Automated sync on push to `main` is configured in `.github/workflows/deploy_hf.yml` and activates when the `HF_TOKEN` secret and `HF_SPACE_REPO` variable are set in GitHub.

## SMTP Alerts Setup and Limitations

`src/monitoring/alerts.py` uses Python's stdlib `smtplib` (STARTTLS on port 587 or SSL on port 465) and `email.message.EmailMessage` to send plain-text and HTML incident reports when drift triggers retraining.

Required environment variables (see `.env.example`):

- `SMTP_HOST` (for example `smtp.gmail.com`)
- `SMTP_PORT` (`587` or `465`)
- `SMTP_USER`
- `SMTP_PASSWORD` (use an app password, not a primary account password)
- `ALERT_TO_EMAIL`

Honest notes on current limits:

- Without SMTP credentials configured, the script does **not** report `SENT`. It saves the rendered `.eml` and `.html` files under `reports/alerts/` and returns `SAVED_DRY_RUN`.
- Paris 2024 athlete CSVs encode missing height/weight as `0` (`54.31%` height and `97.16%` weight missing after cleaning). Only `316` Rugby Sevens athletes report both measurements, so Twin Finder matches come strictly from Rugby Sevens.
- Medal forecasting trains on a single post-pandemic Summer Games (`n = 206` NOCs) with historical features rolled through 2016 (omitting Tokyo 2020). Out-of-fold 90% quantile interval coverage is `77.7%` (below nominal `90%`) due to small sample size and skewed medal counts.
- Local inference logs (`logs/inference_log.jsonl`) live on disk inside the running instance. On ephemeral free-tier Spaces, logs reset on container restart; W&B stores durable run and artifact records when `WANDB_API_KEY` is provided.

## Documentation

- [docs/architecture.md](docs/architecture.md): data flow, ML pipeline, MLOps loop, design tradeoffs
- [docs/model_card.md](docs/model_card.md): formal model cards, zero-height/weight audit, limitations
- [docs/defense_guide.md](docs/defense_guide.md): concise oral defense notes and trap Q&A
- [scripts/demo_script.md](scripts/demo_script.md): timed 6-minute demo walkthrough and voiceover
- [SEDS_2026_Team_Project.ipynb](SEDS_2026_Team_Project.ipynb): original course brief plus summary runner notebook (original copy backed up at `SEDS_2026_Team_Project_backup.ipynb`)
