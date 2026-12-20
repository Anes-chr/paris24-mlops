# Oral Defense Guide

Concise preparation notes for the live presentation and Q&A. Every number below comes from `reports/data_quality.json`, `reports/ml_metrics.json`, and `reports/retrain_last_run.json`.

Author: **Chouari Mohammed Anes** (`2CS IASD Grp 4`, GitHub `@Anes-chr`, `ma.chouari@esi-sba.dz`).
Links: [GitHub](https://github.com/Anes-chr/paris24-mlops) | [HF Space](https://huggingface.co/spaces/anes-chr/paris24-mlops) | [Live App](https://anes-chr-paris24-mlops.hf.space)

## 1. What I Built

- **End-to-end Paris 2024 analytics + MLOps platform** deployed in **Gradio 6.28** (`app.py`) with 6 tabs: Overview & KPIs, Global & Continental, Athletes & Profiles, Schedule & Venues, AI Studio (3 sub-tabs), and MLOps & Model Health.
- **Data pipeline (`src/data/`):** Kaggle ingestion with SHA-256 manifest, preprocessing, validation checks, and feature engineering combining Paris 2024 (`11,113` athletes, `1,044` medals, `329` events) with historical data through 2016 (`85,156` biometric rows).
- **Three ML components (`src/ml/`):**
  - NOC Medal Forecaster: `Ridge` (`alpha=10.0`, `cv_mae=1.451`, `cv_rmse=2.890`, `cv_spearman=0.811`, `cv_r2=0.959`) + LightGBM 90% quantile intervals + local SHAP.
  - Sport DNA Classifier: `LGBMClassifier` (Rio 2016 holdout `macro_f1=0.293`, `top3_accuracy=0.650`) + `NearestNeighbors` Twin Finder (`316` Paris 2024 Rugby Sevens athletes).
  - Delegation Clusters: `KMeans` (`k=3`, `silhouette=0.265`) + 2D PCA (`67.2%` explained variance).
- **Closed-loop monitoring (`src/monitoring/`, `src/ml/retrain.py`):** Non-blocking inference logging + user feedback, PSI and two-sample KS drift detection, promotion gate (`v1` vs challenger), W&B artifact tracking (`paris24-mlops`), and automated SMTP incident email alerts with `.eml`/`.html` previews.

## 2. Real Problems and Traps I Caught

1. **Sentinel zeros in biometrics (`height == 0`, `weight == 0.0`):** `6,032` height zeros (`54.31%` missing after cleaning) and `10,792` weight zeros (`97.16%` missing after cleaning). Leaving them in breaks BMI, distorts age/body plots, and poisons the Twin Finder.
2. **All complete Paris 2024 biometrics are one sport:** Only `316` Paris 2024 athletes report both height and weight, and all `316` are **Rugby Sevens** (`Ball/Court Team`). Evaluating multi-class Sport DNA directly on Paris 2024 would only measure 1 of 10 classes.
3. **Raw `medals_total.csv` mismatch & non-medallist flags:** `medals_total.csv` listed `2` medals for `INA` instead of `3` in `medals.csv`, and `medallists.csv` contained `47` rows with `is_medallist == False`.
4. **Event count collisions:** `medals["event"].nunique()` gave `288` instead of `329` because generic event names (`Men`, `Women`) collide across disciplines.
5. **Tree extrapolation failure on medal counts:** With `n = 206` NOCs, `Ridge` (`MAE=1.451`, `RMSE=2.890`) beat CatBoost (`1.996`), LightGBM (`2.048`), and tuned XGBoost Poisson (`1.840`) because trees cannot extrapolate above training-fold maxima (`USA = 126`).
6. **NOC-to-ISO3 map mismatches:** IOC codes (`GER`, `NED`, `SUI`, `ALG`, `RSA`, `CRO`, `GRE`, `POR`, `DEN`, `TPE`, `AIN`, `EOR`, `KOS`) do not match ISO-3 codes expected by Plotly choropleths.
7. **Fake email alerts in demos:** Many pipelines print "Alert sent" without SMTP credentials. Ours returns `SAVED_DRY_RUN` and writes the actual `.eml` and `.html` files to `reports/alerts/`.

## 3. How I Fixed Them

- Converted `0 -> NaN` before derived calculations, audited exact counts in `reports/data_quality.json`, and displayed `Not reported` in athlete cards.
- Evaluated Sport DNA on a **Rio 2016 temporal holdout** (`74,191` train `<2016`, `10,956` test `2016`, 10 classes), reported Paris 2024 (`316` Rugby Sevens, `top3_accuracy = 0.633`) separately as a sanity check, and disclosed the Rugby Sevens-only Twin Finder scope right in the UI.
- Aggregated `medals_total.parquet` directly from `medals.csv` (matching `1,044`), filtered out the `47` non-medallist rows, and deduplicated Overview events on `["discipline", "event"]` (`329`).
- Kept the simpler linear `Ridge` winner based on CV evidence and let `evaluate_promotion_gate` reject the simulated-drift `LGBMRegressor_challenger` (`cv_mae = 1.9995` vs `1.4506`, `delta = +0.5489`).
- Built an explicit NOC -> ISO-3 -> Continent map (`204/206` NOCs, `90/92` medalling NOCs, `100%` continents; only `AIN` and `EOR` lack ISO-3 codes).
- Used `px.scatter_map` (`open-street-map`, zero API key), HTML-escaped athlete cards with `onerror` monogram SVG fallbacks, queue-backed `InferenceLogger` writing JSONL before W&B sync, and stdlib `smtplib` tested via mocked SMTP (`tests/test_alerts.py`).

## 4. Tools Used

- **Data & ML:** `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `catboost`, `lightgbm`, `xgboost`, `shap`, `joblib`, `kagglehub`, `pycountry-convert`
- **App & Viz:** `gradio` 6.28, `plotly` 6 (`scatter_map`, `timeline`, `choropleth`, `sunburst`, `treemap`)
- **MLOps & Quality:** `wandb` (`paris24-mlops`), `smtplib`, `python-dotenv`, `pytest` (`27 passed`), `ruff` (passed), Docker, GitHub Actions, Hugging Face Spaces

## 5. 30-Second Spoken Script

> "I built an end-to-end Paris 2024 analytics and MLOps platform in Gradio 6 backed by Weights & Biases. Beyond the four interactive analytics tabs, the AI Studio predicts NOC medal counts using Ridge with 90% LightGBM quantile intervals and SHAP waterfalls, classifies sport families with an out-of-sample Rio 2016 holdout, and clusters delegation strategies. During auditing I caught 6,032 zero heights and 10,792 zero weights, found that only 316 Rugby Sevens athletes had full biometrics in Paris 2024, fixed an Indonesia medal discrepancy in the raw CSV, and kept Ridge when boosted trees failed to extrapolate USA's 126 medals. Live predictions and feedback log to JSONL and W&B, and drift checks run PSI/KS tests, gate retraining, and generate SMTP alert emails."

## 6. Trap Q&A (Dr. Khaldi Style)

**Q1: Why did a simple `Ridge` model beat CatBoost, LightGBM, and XGBoost on Medal Forecaster?**
A: Sample size and extrapolation. There are only `206` NOCs with a heavy right tail (`USA = 126`, `CHN = 91`, median `0`). Tree ensembles average values inside training leaves and cannot extrapolate past the highest fold maximum, giving RMSE `5.21`-`5.98` vs `Ridge`'s `2.89` (and MAE `1.84`-`2.05` vs `1.45`). Their Spearman rank scores are close (`0.811` vs `0.822`-`0.828`), so `Ridge` keeps ranking accuracy while cutting count error sharply.

**Q2: Why didn't you test Sport DNA across all 10 sport families on Paris 2024?**
A: Because the raw Paris 2024 CSV leaves `weight` as `0` for `97.16%` of athletes. All `316` rows with both positive height and weight are Rugby Sevens. Testing multi-class F1 on one class would be meaningless, so I held out Rio 2016 (`10,956` athletes, 10 classes) for real evaluation (`top3_accuracy = 0.650`) and reported Paris 2024 separately (`top3_accuracy = 0.633`).

**Q3: Why is `pi90_coverage` only `77.7%` instead of `90%`?**
A: Honest reporting. On `n = 206` NOCs with zero-inflated skewed counts, out-of-fold LightGBM quantile intervals under-cover extreme performers (`USA`, `NED`). I report `77.7%` directly in the model card instead of hiding it or calling it calibrated.

**Q4: Why did you not impute `height == 0` with the sport mean?**
A: Mean imputation invents fake measurements. It distorts violin plots, shifts BMI, and would populate the NearestNeighbors Twin Finder with fabricated athletes. Converting `0 -> NaN` and showing `Not reported` is honest about data availability.

**Q5: Your Medal Forecaster uses `n_athletes` and `n_events_entered`. Isn't that target leakage?**
A: No. Delegation size, entered events, disciplines, coaches, age, gender share, host flag, and pre-2016 historical stats are all known *before* the opening ceremony. None of them uses Paris 2024 results or podiums.

**Q6: Why track both PSI and KS-test for drift?**
A: PSI gives binned magnitude with practical thresholds (`0.15` warning, `0.25` alert) that read clearly across bar charts. Two-sample KS gives a bin-free non-parametric check (`ks_stat` and `p-value`) so shifts inside a bin still surface.

**Q7: What happens when drift triggers retraining and the challenger `v2` is worse?**
A: Promotion is blocked. In the simulated drift test, `LGBMRegressor_challenger` scored `cv_mae = 1.9995` vs production `Ridge` `1.4506` (`delta = +0.5489`), so `evaluate_promotion_gate` rejected it and kept `models/medals_bundle.joblib` unchanged.

**Q8: Did your system actually send an email during CI/testing?**
A: No. Without SMTP secrets (or with `--dry-run-email`), it returns `SAVED_DRY_RUN` and writes the `.eml` and `.html` files to `reports/alerts/`. Real `STARTTLS`/`SSL` sending works when env vars are set and is verified via mocked `smtplib.SMTP` in `tests/test_alerts.py`.

**Q9: Why did Overview show `329` events instead of `288`?**
A: Counting `event` alone merges generic names like `Men` and `Women` across sports. Deduplicating on `["discipline", "event"]` recovers the real Paris 2024 total of `329` events.
