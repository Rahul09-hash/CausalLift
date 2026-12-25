# Criteo v2.1 experiment

**Decision**  Keep the naive ranking as the visit-profit baseline. A first holdout suggested an X-learner advantage. The larger independent check reversed its direction.

## Design

The import contains 13,979,592 rows. The initial sample was one million rows drawn uniformly without replacement with seed 2026. Its treatment rate was 84.9792%, visit rate 4.7195% and conversion rate 0.2947%. The largest absolute standardized difference was 0.0466 and the five-fold propensity AUC was 0.5099. These checks cannot establish ignorability on their own.

Train, validation and test sizes were 600,000, 200,000 and 200,000, stratified on assignment and conversion. Validation Qini determined the leaf count. The first test used 1,000 paired stratified bootstrap samples. The C++ reference check on 50,000 generated rows differed from NumPy by 1.04e-17.

## First test

| Outcome | Score | Qini | Net value per 1,000 users at 20% | Paired p for value vs naive |
|---|---|---:|---:|---:|
| Visit | Naive | 0.06728 | 7.494 | — |
| Visit | X | 0.07592 | 8.249 | 0.206 |
| Visit | DR | 0.06044 | 7.867 | 0.597 |
| Conversion | Naive | 0.11311 | 0.592 | — |
| Conversion | X | 0.06608 | 0.436 | 0.290 |
| Conversion | DR | 0.07238 | 0.499 | 0.476 |

These are IPW estimates at unit outcome value and intervention cost 0.001. Neither outcome proved superior X or DR profit. The visit gap by exposure was 37.39 percentage points against 0.84 points by randomized assignment. Substituting exposure would produce a misleading effect estimate.

## Independent visit check

After observing the initial test, the follow-up compared X against naive and T. The script retrains with frozen settings and checks that all three initial test score arrays match within 1e-10 before using any remaining row. It excludes the full first million, shuffles the remaining 12,979,592 rows into 70 disjoint cohorts and targets the top fifth separately within each cohort. Randomization of cohort order matters because consecutive chunks of the original file could have empty outcome cells.

| Comparison | Weighted difference | 95% interval | Two-sided p |
|---|---:|---:|---:|
| X minus naive, value per 1,000 | −0.199 | [−0.353, −0.048] | 0.0082 |
| X minus naive, Qini | −0.00062 | [−0.00322, 0.00195] | 0.633 |
| X minus T, value per 1,000 | −0.007 | [−0.135, 0.118] | 0.921 |
| X minus T, Qini | 0.00354 | [0.00100, 0.00604] | 0.0062 |

X won on net value against naive in 22 of 70 cohorts. Estimates use 10,000 paired cohort resamples and row-count weights. Intervals condition on fitted models and do not cover retraining uncertainty. P-values are unadjusted across comparisons and use a finite-resample correction. The cohort test differs from scoring a single global budget. This is a held-out replication using the rest of the file, not a full-size training run.

## Reproduce from this directory

Use [Criteo’s dataset](https://huggingface.co/datasets/criteo/criteo-uplift), Diemert et al., *A Large Scale Benchmark for Uplift Modeling* (2018). Follow the dataset license. Keep the raw file local.

```powershell
New-Item -ItemType Directory -Force data
curl.exe -fL --retry 3 -o data/criteo.csv.gz https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
.\.venv\Scripts\python.exe main.py --csv data/criteo.csv.gz --sample 1000000
.\.venv\Scripts\python.exe confirm.py
```

Run these commands in order. A demo run overwrites scratch data. See `results/sample_1000000` for both outcomes, paired intervals, calibration plots and policy sweeps. The visit subfolder includes the 70 cohort rows and the replication estimates.
