# Model Card

This card documents the two supervised models deployed in `paris24-mlops`: the **NOC Medal Forecaster** and the **Sport DNA Classifier**, plus the supporting **Delegation Strategy Clusters** model. All metrics come directly from `reports/ml_metrics.json` and `reports/data_quality.json`.

---

## 1. NOC Medal Forecaster

### Overview

- **Selected model:** `Ridge` (`alpha=10.0`)
- **Uncertainty model:** LightGBM quantile regressors (`alpha=0.05`, `alpha=0.95`), clipped to `>= 0` and ordered `q05 <= q50 <= q95` via `predict_with_interval`
- **Artifact:** `models/medals_bundle.joblib` (W&B artifact `paris24-medals-model`, aliases `production`, `v1`)
- **W&B sweep (10 Bayes trials):** [03rri15h](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/sweeps/03rri15h)
- **W&B run:** [21e7lyq4](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/21e7lyq4)

### Intended Use

- Interactive scenario analysis ("What-If") showing how delegation size, events entered, disciplines, coaches, gender share, host status, and historical record relate to expected Paris 2024 medal counts.
- Overperformance analysis comparing actual medal totals against model expectations (`actual - predicted`).
- **Out of scope:** Funding allocation, athlete selection, causal claims (adding one coach does not cause extra medals), or real-time betting.

### Training Data and Features

- **Source:** `data/processed/noc_features.parquet` built from Paris 2024 delegation tables and `athlete_events.csv` (through 2016).
- **Rows (NOCs):** `206` (`0` NaN targets, total medals sum = `1,044`).
- **Pre-event features (13):** `n_athletes`, `n_events_entered`, `n_disciplines`, `n_coaches`, `coach_athlete_ratio`, `female_share`, `mean_age`, `is_host`, `hist_medals_last3_avg`, `hist_gold_share`, `hist_appearances`, `hist_events_avg`, `continent`.
- **Target:** `total_medals` (non-negative integer count).
- **Validation scheme:** 5-fold CV stratified on medal tier (`0`, `1-2`, `3-9`, `10+`).

### Full Benchmark Table (5-Fold Stratified CV, n = 206)

| Model | CV MAE | CV RMSE | CV Spearman | CV R2 |
| --- | ---: | ---: | ---: | ---: |
| **Ridge (`alpha=10.0`, selected)** | **1.451** | **2.890** | 0.811 | **0.959** |
| XGBRegressor (poisson-tuned) | 1.840 | 5.209 | 0.822 | 0.865 |
| XGBRegressor (poisson default) | 1.972 | 5.908 | **0.828** | 0.827 |
| CatBoostRegressor | 1.996 | 5.928 | 0.817 | 0.826 |
| LGBMRegressor | 2.048 | 5.980 | 0.823 | 0.823 |
| PoissonRegressor (`alpha=0.5`) | 2.840 | 9.003 | 0.773 | 0.598 |

Why `Ridge` won: with only `206` NOCs and a heavy right tail (`USA = 126`, `CHN = 91`, median = `0`), tree ensembles cannot extrapolate beyond the maximum value seen inside each training fold, producing large RMSE penalties on top nations. Regularized linear `Ridge` extrapolates linearly while achieving similar rank correlation (`0.811` vs `0.822`-`0.828`).

### 90% Prediction Intervals and Notable Residuals

- **OOF interval coverage:** `77.7%` (`0.777`, below nominal `90%`).
- **OOF mean interval width:** `7.32` medals.
- **Top overperformers (`actual - predicted`):** USA (`+15.63`: `126` vs `110.37`), NED (`+9.99`: `34` vs `24.01`, rank `8` vs `13`), FRA (`+8.43`: `64` vs `55.57`), AUS (`+6.08`: `53` vs `46.92`), CHN (`+5.94`: `91` vs `85.06`).
- **Top underperformers:** GER (`-17.22`: `33` vs `50.22`), ESP (`-15.64`: `18` vs `33.64`), UKR (`-7.06`: `12` vs `19.06`), KAZ (`-7.01`: `7` vs `14.01`), POL (`-5.86`: `10` vs `15.86`).

### Limitations and Risks

- Small sample size (one Games edition, `n = 206` NOCs) makes predictions sensitive to host surges (`FRA`) and single-sport surges (`NED`).
- Historical feature rollup ends at Rio 2016 because `athlete_events.csv` omits Tokyo 2020.
- Under-coverage of the quantile interval (`77.7%` vs nominal `90%`) means extreme nations (`USA`, `NED`) fall outside the predicted band.

### Monitoring Thresholds

- `psi_warn`: `0.15`
- `psi_alert`: `0.25`
- `mae_degrade_ratio`: `1.15`
- Promotion rule: Challenger (`v2`) replaces production (`v1`) only when `evaluate_promotion_gate` passes on `cv_mae` (lower is better). Verified on simulated drift: challenger `LGBMRegressor_challenger` (`1.9995`) was rejected against production `Ridge` (`1.4506`, `delta = +0.5489`).

---

## 2. Sport DNA Classifier and Olympian Twin Finder

### Overview

- **Selected model:** `LGBMClassifier` (selected by historical CV `macro_f1 = 0.309`)
- **Similarity index:** Standardized `NearestNeighbors` (`k = 3`) over `316` Paris 2024 athletes with reported biometrics (`nn_feature_cols` uses `sex_num`: `M=1.0`, `F=0.0`)
- **Artifact:** `models/archetype_bundle.joblib` (W&B artifact `paris24-archetype-model`, aliases `production`, `v1`)
- **W&B run:** [d1x3sqqc](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/d1x3sqqc)

### Intended Use

- Educational exploration showing which broad Olympic sport families share similar age, height, weight, BMI, ponderal index, and sex profiles.
- Finding 3 real Paris 2024 athletes closest to a user's inputs.
- **Out of scope:** Medical screening, youth talent exclusion, or athletic aptitude scoring. Physical measurements overlap widely across sport families.

### Training Data and Features

- **Temporal evaluation split (zero leakage):** Train on `74,191` historical Olympic athletes (`year < 2016`); test on `10,956` Rio 2016 athletes (`year == 2016`, 10 classes).
- **Deployed refit:** `85,147` historical athletes (`year <= 2016`).
- **Features:** `age`, `height_cm`, `weight_kg`, `bmi`, `ponderal_index`, `sex`.
- **Target classes (`sport_family`, 10):** `Aquatics`, `Athletics`, `Ball/Court Team`, `Combat`, `Cycling`, `Gymnastics`, `Precision/Target`, `Racket`, `Rowing/Paddling/Sailing`, `Strength/Weightlifting`.

### Full Benchmark Table (Rio 2016 Temporal Holdout, n = 10,956)

| Model | Hist CV Macro F1 | Rio Macro F1 | Weighted F1 | Accuracy | Top-3 Acc | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LGBMClassifier (selected)** | **0.309** | **0.293** | **0.313** | **0.296** | **0.650** | 1.859 |
| CatBoostClassifier | 0.305 | 0.289 | 0.311 | 0.293 | 0.646 | **1.853** |
| LogisticRegression | 0.238 | 0.237 | 0.230 | 0.232 | 0.584 | 2.024 |

### Paris 2024 External Sanity Check (`n = 316`, Rugby Sevens Only)

- **Scope:** All `316` Paris 2024 athletes with both `height_cm > 0` and `weight_kg > 0` play `Rugby Sevens` (`Ball/Court Team`).
- **Metrics:** Top-3 accuracy `0.633` (`63.3%`), Top-1 accuracy `0.092` (`9.2%`), mean true-class probability `0.148`.
- **Interpretation:** Low Top-1 accuracy reflects heavy physical overlap between Rugby Sevens players and Athletics, Combat, or Rowing athletes, while Top-3 accuracy (`63.3%`) aligns closely with Rio 2016 (`65.0%`).

### Data Quality and Bias Audit: `height == 0` / `weight == 0`

In the raw Paris 2024 athletes CSV, missing height and weight values are encoded as `0` and `0.0` rather than empty cells. Leaving them in distorts age/body plots, breaks BMI/ponderal index calculations, and poisons `NearestNeighbors`.

**Measured counts (`reports/data_quality.json`):**

| Field | Total Paris 2024 Rows | Raw Zero Count | Raw NaN Count | Missing Share After Cleaning | Action Taken |
| --- | ---: | ---: | ---: | ---: | --- |
| `height` (`height_cm`) | 11,113 | 6,032 | 3 | 54.31% | Replaced `0 -> NaN`; UI prints `Not reported` |
| `weight` (`weight_kg`) | 11,113 | 10,792 | 5 | 97.16% | Replaced `0.0 -> NaN`; UI prints `Not reported` |

**Resulting selection bias:** Because `weight_kg` is missing for `97.16%` of Paris 2024 athletes, the only complete biometric cohort in Paris 2024 is `Rugby Sevens` (`316` rows). All Twin Finder matches therefore come exclusively from Rugby Sevens, which is disclosed directly inside AI Studio via `twins_scope_note`.

---

## 3. Delegation Strategy Clusters (Unsupervised)

- **Model:** StandardScaler + `KMeans` (`k = 3`, chosen by silhouette score over `k in 3..6`) + 2D `PCA` (`0.672` explained variance: `PC1 = 0.561`, `PC2 = 0.110`)
- **Artifact:** `models/clusters_bundle.joblib` (W&B artifact `paris24-noc-clusters`, aliases `production`, `v1`)
- **W&B run:** [2erbhi0r](https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops/runs/2erbhi0r)
- **Silhouette scores:** `k=3`: **`0.265`**, `k=4`: `0.250`, `k=5`: `0.211`, `k=6`: `0.222`
- **Clusters (assigned from actual centroid medians):**
  - Cluster 0 (`n = 103`): `Small Delegations (median 5 athletes, 3 sports)`
  - Cluster 1 (`n = 64`): `Mid-Size Delegations (median 26 athletes, 9 sports)`
  - Cluster 2 (`n = 39`): `Multi-Sport Powers (median 143 athletes, 10.3 hist medals)`
