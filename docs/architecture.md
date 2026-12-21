# System Architecture

This document covers how data moves through `paris24-mlops`, how the ML bundles are built, how the closed-loop monitoring cycle works, and the main engineering tradeoffs behind each choice.

## 1. Repository Layout

```text
Mini_project/
├── app.py                        # Gradio 6.28 entrypoint (7 tabs + global filters)
├── configs/config.yaml           # Paths, W&B project, drift thresholds, SMTP defaults
├── pyproject.toml                # Ruff and pytest settings
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Dev dependencies (pytest, ruff)
├── Dockerfile                    # python:3.10-slim, non-root appuser, port 7860
├── docker-compose.yml            # One-command local launch
├── src/
│   ├── data/                     # ingest, preprocess, validate, features, pipeline, build_history_tables
│   ├── ml/                       # train_medals, train_archetype, cluster_nocs, historical_twins, explain, registry, retrain
│   ├── monitoring/               # drift (PSI/KS), logger (JSONL + W&B), alerts (SMTP)
│   └── ui/                       # theme, components, charts, tabs/* (incl. history.py)
├── data/
│   ├── raw/                      # Ignored by git; SHA-256 recorded in manifest.json
│   └── processed/                # Parquet tables shared by ML and UI
├── models/                       # Serialized joblib bundles loaded once by app.py
├── reports/                      # data_quality.json, ml_metrics.json, PNGs, alerts/
├── tests/                        # 33 pytest tests (data, history, ML, drift, alerts, UI charts)
├── docs/                         # architecture.md, model_card.md
├── report/                       # Paris24_MLOps_Report.tex, .pdf, figures/
├── scripts/                      # deploy_hf.py
└── .github/workflows/            # ci.yml, deploy_hf.yml, monitor_and_retrain.yml
```

## 2. Data Flow

Orchestrated by `src/data/pipeline.py`:

1. **Ingestion (`src/data/ingest.py`):** Pulls `piterfm/paris-2024-olympic-summer-games` via `kagglehub` into `data/raw/paris2024/`, copies `athlete_events.csv` and `noc_regions.csv` (120 years of history) into `data/raw/history/`, and writes `data/raw/manifest.json` with SHA-256 checksums and row counts.
2. **Preprocessing (`src/data/preprocess.py`):**
   - Converts sentinel `height == 0` (`6,032` rows) and `weight == 0.0` (`10,792` rows) to `NaN` and records exact replacement counts before mutation.
   - Computes exact age at the Opening Ceremony (`2024-07-26`).
   - Parses list-encoded disciplines and events safely with `ast.literal_eval`.
   - Joins coaches and medallists (filtering out `47` rows in `medallists.csv` where `is_medallist == False`).
   - Recomputes `medals_total.parquet` directly from `medals.csv` after catching a 1-medal discrepancy for `INA` (`2` in raw `medals_total.csv` vs `3` in `medals.csv`), keeping total medals consistent at `1,044`.
   - Resolves NOC codes to ISO-3 and continent using an explicit override dictionary (`GER->DEU`, `NED->NLD`, `SUI->CHE`, `ALG->DZA`, `RSA->ZAF`, `CRO->HRV`, `GRE->GRC`, `POR->PRT`, `MAS->MYS`, `PHI->PHL`, `CHI->CHL`, `DEN->DNK`, `BUL->BGR`, `LAT->LVA`, `SLO->SVN`, plus `TPE`, `AIN`, `EOR`, `KOS`). Coverage: `204/206` all NOCs (`99.03%`), `90/92` medalling NOCs (`97.83%`), `100%` continents.
   - Applies `2,039` schedule venue alias replacements (`0` orphan venues) and maps all `35` venues to verified GPS coordinates and zone (`Paris Metro`, `Ile-de-France`, `Regional France`, `Tahiti`).
   - Writes `athletes.parquet` (`11,113`), `medals.parquet` (`1,044`), `medals_total.parquet` (`92`), `schedules.parquet` (`3,895`), and `venues.parquet` (`35`).
3. **Validation (`src/data/validate.py`):** Checks schemas, null rates, duplicate athlete codes (`0`), numeric/date ranges (`0` out-of-range), zero-sentinel removal (`0` remaining), and referential integrity. Writes `reports/data_quality.json` (`overall_passed: true`).
4. **Feature Engineering (`src/data/features.py`):**
   - `noc_features.parquet` (`206` rows, `0` NaN targets): pre-event delegation features (`n_athletes`, `n_events_entered`, `n_disciplines`, `n_coaches`, `coach_athlete_ratio`, `female_share`, `mean_age`, `is_host`, `continent`) plus historical rolling aggregates computed strictly through 2016 (`hist_medals_last3_avg`, `hist_gold_share`, `hist_appearances`, `hist_events_avg`) and medal targets (`total_medals`, `gold_medals`, `silver_medals`, `bronze_medals`).
   - `athlete_archetypes.parquet` (`85,472` rows: `85,156` historical through 2016 + `316` Paris 2024): strictly positive biometric rows mapped to 10 `sport_family` groups.
5. **Aggregated Historical Rollups (`src/data/build_history_tables.py`):**
   - Built separately so Railway serves 128 years of Olympic trends from `60.7 KB` of pre-aggregated Parquet files instead of loading the full raw `athlete_events.csv` (222,552 Summer rows) into RAM.
   - `history_editions.parquet` (`30` rows, `7.6 KB`): `1896-2016` (including `1906` Intercalated Games) plus `2024`, deduplicating athletes on `(Year, ID)` and medals on `(Year, Event, NOC, Medal)` (`17,096` total medals; Paris 2024 matches `11,113` athletes, `1,044` medals, `45` separately counted disciplines vs `34` grouped sports in 2016).
   - `history_noc_editions.parquet` (`3,016` rows, `42.1 KB`): country-by-edition athletes, sports, female share, and G/S/B/total medals (reusing `preprocess.py` ISO-3/continent mappings; `51` defunct/neutral team rows have `iso3=None`, only `UNK` has `continent="Unknown"`).
   - `history_sport_trends.parquet` (`249` rows, `11.1 KB`): yearly sport-family counts, female share, mean age, height, and weight from `athlete_archetypes.parquet` (`2024` has 1 row: `Ball/Court Team`, `316` Rugby Sevens athletes).
   - **Tokyo 2020 omission:** The underlying Kaggle historical dataset stops at Rio 2016, so `2020` is absent and explicitly annotated on the Historical Trends timeline.

## 3. ML Pipeline

- **NOC Medal Forecaster (`src/ml/train_medals.py`):**
  - Benchmarks 4 model families (6 variants including W&B Bayesian-tuned XGBoost Poisson, CatBoost, LightGBM, default XGBoost Poisson, Ridge, PoissonRegressor) using 5-fold CV stratified on medal tier (`0`, `1-2`, `3-9`, `10+`).
  - Winner: `Ridge` (`alpha=10.0`, `cv_mae = 1.451`, `cv_rmse = 2.890`, `cv_spearman = 0.811`, `cv_r2 = 0.959`), because tree ensembles cannot extrapolate above training-fold maxima (such as `USA = 126`) on `n = 206` NOCs.
  - Fits separate LightGBM quantile models (`alpha=0.05`, `alpha=0.95`) for 90% intervals (`0 <= q05 <= q50 <= q95`; OOF coverage `77.7%`, mean width `7.32`).
  - Saves `reference_stats` (12 numeric features), `reference_df` (`206 x 12`), `overperformance_df`, `noc_table_lookup`, and `reports/medals_shap_summary.png` inside `models/medals_bundle.joblib`.
- **Sport DNA Classifier (`src/ml/train_archetype.py`):**
  - All `316` Paris 2024 athletes with reported height and weight belong to `Rugby Sevens` (`Ball/Court Team`). Multi-class evaluation therefore uses a **Rio 2016 temporal holdout** (`74,191` train `<2016`; `10,956` test `2016`, 10 classes), refitting the deployed `LGBMClassifier` on all `85,147` historical records `<= 2016`.
  - Features: `age`, `height_cm`, `weight_kg`, `bmi`, `ponderal_index`, `sex`.
  - Builds a standardized `NearestNeighbors` index (`k = 3`) over the `316` Paris 2024 athletes with reported biometrics inside `models/archetype_bundle.joblib`.
- **Historical Twin Finder (`src/ml/historical_twins.py`):**
  - Thread-safe lazy-cached numpy Euclidean search over standardized `float32` feature matrices (`~2.39 MB` total in RAM; average warm query `0.34 ms` to `3.10 ms`, zero sklearn/CatBoost/LightGBM imports at query time).
  - Exposes `find_twins_by_pool(age, height_cm, weight_kg, sex, pool="all_history", k=3)` supporting 3 pools: `all_history` (`85,458` rows deduplicated on `(name, year, sport_family)` across 10 sport families, 1896-2024), `medallists` (`13,697` rows), and `paris2024` (`316` Rugby Sevens rows).
- **Delegation Clustering (`src/ml/cluster_nocs.py`):**
  - Standardizes 10 delegation features, runs `KMeans` for `k` in `3..6`, selects `k = 3` by silhouette score (`0.265`), projects to 2D PCA (`0.672` variance explained: `PC1 = 0.561`, `PC2 = 0.110`), and labels clusters directly from centroid medians.
- **Explainability (`src/ml/explain.py`) & Registry (`src/ml/registry.py`):**
  - Supports CatBoost, LightGBM, XGBoost 3.1 (native `pred_contribs=True`), Ridge, PoissonRegressor, and LogisticRegression, aggregating one-hot SHAP values back to original feature names.
  - Registers W&B artifacts using aliases (`production`, `v1`) instead of deprecated `run.link_artifact`, gated by `evaluate_promotion_gate`.

## 4. Closed-Loop MLOps Architecture

```text
User Query (Gradio Tab 6: AI Studio)
    -> Prediction + Latency + Model Version
    -> InferenceLogger (queue thread, non-blocking)
         -> Append to logs/inference_log.jsonl
         -> Best-effort sync to W&B (skipped silently if offline)
    -> User Feedback (Helpful / Off target + comment)
         -> Linked by event_id UUID

Weekly cron (.github/workflows/monitor_and_retrain.yml) or manual CLI:
    python -m src.ml.retrain [--dry-run-email] [--simulate-drift] [--offline]
    -> Load reference_df from models/medals_bundle.joblib
    -> Compute PSI + two-sample KS test (src/monitoring/drift.py)
       Thresholds: warn = 0.15, alert = 0.25
    -> If drifted (or --simulate-drift):
         -> Train challenger model (models/challenger_medals_bundle.joblib)
         -> Compare v1 vs challenger using evaluate_promotion_gate
         -> Log wandb.Table ("retrain/comparison") and wandb.alert when online
         -> Write reports/retrain_last_run.json
         -> Render .eml + .html and send via SMTP (or SAVED_DRY_RUN)
```

In the simulated drift test (`--simulate-drift --dry-run-email`), `11/12` numeric features drifted (`max_psi = 9.235`; `is_host` stayed `0.0`), the challenger `LGBMRegressor_challenger` (`cv_mae = 1.9995`) lost to production `Ridge` (`cv_mae = 1.4506`, `delta = +0.5489`), so the promotion gate rejected promotion and left `models/medals_bundle.joblib` untouched. Live SMTP delivery was verified via `smtp.gmail.com:587` (STARTTLS), returning `status: SENT` to `ma.chouari@esi-sba.dz`.

## 5. Design Tradeoffs

| Decision | Choice Made | Why |
| --- | --- | --- |
| Historical trend storage | Pre-aggregated `history_*.parquet` (`60.7 KB`) | Serves 128-year views on Railway without loading 222k raw rows into container memory. |
| Multi-pool Twin Finder | Lazy `float32` numpy Euclidean search (`~2.39 MB`) | Fast (`<4 ms`) matching across 85k+ Olympians without duplicating sklearn NearestNeighbors objects in RAM. |
| Daily Medal Progression UI | Inline HTML + `css_template` + `js_on_load` | Eliminates headless Chromium offscreen `<iframe srcdoc>` blank rasterization; `MutationObserver` re-binds controls cleanly on filter updates. |
| Tabs layout | 7 tabs (`Historical Trends` between `Schedule` and `AI Studio`) | Keeps 1896-2024 exploration dedicated while linking global NOC filter reactively into Overview, Global, and History. |
| Storage format | Local Parquet + joblib (`~3.95 MB` + `~10.5 MB`) | Fast cold start inside Gradio, Docker, and Railway with no external database needed. |
| Map rendering | Plotly `scatter_map` (OpenStreetMap) | Zero Mapbox API key dependency; works directly in CI, Docker, and live Railway hosting. |
| Logging durability | Background thread writing local JSONL + optional W&B | UI predictions never block or crash when W&B is slow or offline. |
| Alerting transport | Stdlib `smtplib` + `.eml`/`.html` artifact export | Zero third-party email SDKs; dry-run and missing-env cases remain verifiable without faking delivery. |
| Missing Paris biometrics | Convert `0 -> NaN` instead of imputing mean height/weight | Mean imputation distorts body distributions and feeds fabricated athletes into the Twin Finder. |
| Sport DNA validation | Rio 2016 temporal holdout instead of random split | Prevents era leakage and handles the fact that Paris 2024 only reports H/W for Rugby Sevens. |
| Athlete portrait fallback | Safe HTML `<img>` with `onerror` monogram SVG | Prevents broken image icons when remote headshots fail or are blocked. |
| Event count deduplication | `drop_duplicates(["discipline", "event"])` | Generic event names (`Men`, `Women`) collide across sports; deduplicating recovers all `329` events. |
| Quantile intervals | LightGBM `alpha=0.05` and `0.95` | Captures heteroscedastic variance across small vs large delegations (though coverage is `77.7%` on `n=206`). |
