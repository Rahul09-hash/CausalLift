"""Independent replication of the visit experiment on unused Criteo rows."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier, LGBMRegressor
from data import features, partition
from main import table, save
from metrics import qini, pvalue

root = Path("results/sample_1000000/visit")


def fit_frozen(x, t, y):
    settings = json.loads((root / "validation.json").read_text())["settings"]
    params = dict(n_estimators=120, learning_rate=.08, random_state=42,
                  n_jobs=4, verbosity=-1, min_child_samples=80)
    leaves = settings["X"]["leaves"]
    assert settings["T"]["leaves"] == leaves
    naive = LGBMClassifier(num_leaves=settings["Naive"]["leaves"], **params).fit(x, y)
    a, b = x[t == 0], x[t == 1]
    control = LGBMClassifier(num_leaves=leaves, **params).fit(a, y[t == 0])
    treated = LGBMClassifier(num_leaves=leaves, **params).fit(b, y[t == 1])
    d0 = treated.predict_proba(a)[:, 1] - y[t == 0]
    d1 = y[t == 1] - control.predict_proba(b)[:, 1]
    x0 = LGBMRegressor(num_leaves=leaves, **params).fit(a, d0)
    x1 = LGBMRegressor(num_leaves=leaves, **params).fit(b, d1)
    e = t.mean()

    def predict(data):
        base = naive.predict_proba(data)[:, 1]
        two = treated.predict_proba(data)[:, 1] - control.predict_proba(data)[:, 1]
        effect = e*x0.predict(data) + (1-e)*x1.predict(data)
        return {"Naive": base, "T": two, "X": effect}

    return predict


def main():
    source = pq.ParquetFile("run/criteo.parquet")
    n = source.metadata.num_rows
    assert n == 13979592
    used = np.random.default_rng(2026).choice(n, 1000000, replace=False)
    used.sort()
    selected = np.zeros(n, dtype=bool)
    selected[used] = True
    train_data = []
    start = 0
    for batch in source.iter_batches(batch_size=200000):
        train_data.append(batch.filter(selected[start:start+len(batch)]))
        start += len(batch)
    x = np.concatenate([np.column_stack([b[k].to_numpy() for k in features]) for b in train_data])
    t = np.concatenate([b["treatment"].to_numpy() for b in train_data])
    y = np.concatenate([b["visit"].to_numpy() for b in train_data])
    sales = np.concatenate([b["conversion"].to_numpy() for b in train_data])
    fit, _, check = partition(t, sales)
    predict = fit_frozen(x[fit], t[fit], y[fit])
    e = t[fit].mean()
    prior = np.load("run/visit.npz")
    for name, score in predict(x[check]).items():
        np.testing.assert_allclose(prior[name], score, rtol=0, atol=1e-10)
    print("Frozen scores verified", flush=True)
    outputs = {key: [] for key in ["t", "y", "X", "T", "Naive"]}
    start = 0
    for i, batch in enumerate(source.iter_batches(batch_size=200000)):
        end = start + len(batch)
        batch = batch.filter(~selected[start:end])
        start = end
        x = np.column_stack([batch[k].to_numpy() for k in features])
        outputs["t"].append(batch["treatment"].to_numpy().copy())
        outputs["y"].append(batch["visit"].to_numpy().copy())
        for name, score in predict(x).items():
            outputs[name].append(score)
        if i % 10 == 0:
            print("Scored batch", i, flush=True)
    rows = []
    data = {key: np.concatenate(parts) for key, parts in outputs.items()}
    del outputs
    order = np.random.default_rng(71).permutation(len(data["t"]))
    for i, ids in enumerate(np.array_split(order, 70)):
        t = data["t"][ids]
        y = data["y"][ids]
        assert np.bincount(2*t+y, minlength=4).min() > 0
        gain = y * (t-e) / (e*(1-e))
        k = len(t)//5
        row = dict(block=i, n=len(t))
        for name in ["X", "T", "Naive"]:
            score = data[name][ids]
            top = np.argsort(-score, kind="stable")[:k]
            row[name + "_profit"] = (gain[top].sum() - .001*k)/len(t)
            row[name + "_qini"] = qini(t, y, score)
        rows.append(row)
    table(root / "replication_blocks.csv", rows)
    weights = np.array([row["n"] for row in rows])
    assert weights.sum() == n-len(used)
    draws = np.random.default_rng(217).integers(len(rows), size=(10000, len(rows)))
    stats = {"rows": int(weights.sum()), "blocks": len(rows), "resamples": len(draws)}
    for metric in ["profit", "qini"]:
        for ref in ["Naive", "T"]:
            a = np.array([r["X_"+metric] for r in rows])
            b = np.array([r[ref+"_"+metric] for r in rows])
            deltas = np.average((a-b)[draws], axis=1, weights=weights[draws])
            stats[metric+"_vs_"+ref] = dict(x=np.average(a, weights=weights),
                baseline=np.average(b, weights=weights), difference=np.average(a-b, weights=weights),
                interval=np.quantile(deltas, [.025, .975]).tolist(), p=pvalue(deltas),
                wins=int((a > b).sum()))
    save(root / "replication.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
