# Uplift policy simulator

See [EXPERIMENTS.md](EXPERIMENTS.md) for the Criteo run, independent confirmation and reproduction commands.

Who should get an offer if the budget covers at most 20% of users? The experiment ranks users by estimated incremental response and compares the result to targeting people who already have a high chance of converting.

## Run on Windows

In this workspace the local environment is ready. Run the first command from this project's directory. The second command checks the pipeline after the first build.

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe test_pipeline.py
```

## Set up a fresh copy

Use Python 3.11 and MinGW-w64 g++ on PATH. Open PowerShell in this folder. The first setup needs internet access.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The default run uses generated data. See `results/demo` for measured outputs. Real data goes in a separate results folder. Files in `run` are rebuilt, so run only one experiment in this folder at a time.

## Use Criteo v2.1

Download the Criteo Uplift Prediction dataset and extract the CSV. Use the original header with f0 through f11, treatment, exposure, visit and conversion. Keep the source outside version control.

```powershell
.\.venv\Scripts\python.exe main.py --csv "D:\data\criteo-uplift-v2.1.csv" --benchmark
```

The benchmark repeats the OpenMP run at 1, 4 and 8 threads and adds a NumPy reference run. Omit that flag to run at four threads. The default is 1,000 paired resamples. Use `--rounds 50` for a quick check only.

## Follow the experiment

1. `data.py` streams CSV batches to ZSTD Parquet. It checks standardized mean differences and five-fold propensity AUC before fitting outcome models. Inspect `audit.json` before interpreting estimates. A balance warning does not stop execution. The 60/20/20 split uses treatment and conversion together for both outcomes.
2. `models.py` compares seven scoring rules from six LightGBM estimators, plus random targeting. Each estimator tries two leaf counts using validation Qini. X uses the training treatment rate, and X-tuned also searches weights in steps of 0.1. DR nuisance predictions come only from held-out folds.
3. `evaluate.cpp` uses fixed sorted orders, sampling with replacement inside the four treatment/outcome cells. A replicate shares its weights across models. Its seed depends only on the replicate number. Each run checks 50,000 rows against `metrics.py` and checks thread reproducibility.
4. `main.py` writes one report each for visit and conversion under `results/criteo`. The demo uses a deliberately heterogeneous simulated effect and higher event rates.

## Read the results

- `results.csv` reports AUC for the ranking score, normalized Qini, uplift as the difference in response rates, and IPW incremental outcomes. Profit at 20% targets the top fifth with value 1 and cost 0.001. Confidence limits are bootstrap percentiles. Paired p-values use twice the smaller bootstrap sign frequency. A zero means no opposite sign in the sampled replicates.
- Qini uses zero control contribution before the first control. The ideal ordering puts treated positives first, control negatives next, treated negatives next and control positives last. Ties use input order. The random row is one seeded draw.
- `policy.csv` applies the budget as a cap. Effect models stop when estimated benefit falls below cost. Random and naive rankings use the full budget because they have no estimate of incremental benefit.
- `validation.json` compares IPW and DR target variances. In a randomized experiment IPW is unbiased given the design propensity, but rare controls receive large weights. DR can reduce variance with good outcome models. A single S model can ignore weak treatment splits. T fits its control model on fewer examples and may have higher variance.
- `deciles.csv` and `calibration.png` show Wald intervals. A negative estimate alone does not establish harm. `effects.json` compares randomized assignment with actual exposure. Exposure depends on user behavior, so its raw gap can be biased. LATE divides ITT by the first stage and requires random assignment, a nonzero first stage, no defiers and no effect of assignment except through exposure.
- `timing.csv` excludes sorting and records sampled process RSS. The NumPy reference runs inside the Python parent and retains model inputs. Its memory figure includes those inputs. The C++ child starts separately.

Check the observed intervals and p-values before making any claims about gains. The demo cannot establish production performance.
