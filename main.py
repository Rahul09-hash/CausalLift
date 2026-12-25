import argparse
import csv
import json
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from data import prepare, audit, partition
from metrics import evaluate, verify, pvalue
from models import select


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf8")


def table(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def difference(y, t):
    return y[t == 1].mean() - y[t == 0].mean()


def report(folder, predictions, values, t, y, exposure, e):
    results, policies, deciles = [], [], []
    itt = difference(y, t)
    first = difference(exposure, t)
    save(folder / "effects.json", dict(itt=itt, exposure_gap=difference(y, exposure),
                                      first_stage=first, late=itt / first if first else None))
    names = list(predictions)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    plots = iter(axes.flat)
    for j, (name, scores) in enumerate(predictions.items()):
        point = values[0, j]
        boot = values[1:, j]
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        order = np.argsort(-scores, kind="stable")
        gain = np.cumsum((t * y / e - (1 - t) * y / (1 - e))[order])
        k = len(t) // 5
        row = dict(model=name, auc=roc_auc_score(y, scores), qini=point[0],
                   qini_low=lo[0], qini_high=hi[0], u10=point[1], u20=point[2],
                   u20_low=lo[2], u20_high=hi[2], u30=point[3], u50=point[4],
                   incremental20=gain[k-1], profit20=(gain[k-1] - .001 * k) / len(t))
        np.testing.assert_allclose(row["profit20"], point[5], atol=1e-10)
        row.update(profit_low=lo[5], profit_high=hi[5])
        for ref in ["Naive", "T"]:
            row["p_vs_" + ref] = pvalue(boot[:, 0] - values[1:, names.index(ref), 0])
            row["profit_p_vs_" + ref] = pvalue(boot[:, 5] - values[1:, names.index(ref), 5])
        results.append(row)
        for cost in [.0005, .001, .002, .005]:
            eligible = len(t) if name in ("Random", "Naive") else int((scores > cost).sum())
            for percent in range(5, 101, 5):
                count = min(eligible, len(t) * percent // 100)
                total = gain[count-1] if count else 0
                policies.append(dict(model=name, cost=cost, cap=percent, targeted=count,
                                     value=(total - cost * count) / len(t),
                                     roi=total / (cost * count) - 1 if count else None))
        if name in ("Random", "Naive"):
            continue
        previous = np.inf
        ax = next(plots)
        for i, ids in enumerate(np.array_split(order, 10)):
            a, b = y[ids[t[ids] == 1]], y[ids[t[ids] == 0]]
            actual = a.mean() - b.mean()
            error = 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))
            pred = scores[ids].mean()
            deciles.append(dict(model=name, decile=i+1, predicted=pred, observed=actual,
                                half_width=error, negative=actual < 0, violation=actual > previous))
            previous = actual
            ax.errorbar(pred, actual, yerr=error, fmt="o", color="#096c75")
        ax.axline((0, 0), slope=1, color="gray", linestyle="--")
        ax.set_title(name)
    fig.supxlabel("Predicted uplift")
    fig.supylabel("Observed uplift with 95% intervals")
    fig.savefig(folder / "calibration.png")
    plt.close(fig)
    table(folder / "results.csv", results)
    table(folder / "policy.csv", policies)
    table(folder / "deciles.csv", deciles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    rounds = args.rounds or 1000
    Path("run").mkdir(exist_ok=True)
    subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "evaluate.cpp", "-o", "run/evaluate.exe"], check=True)
    error = verify()
    if args.sample and not args.csv:
        parser.error("--sample requires --csv")
    x, flags = prepare(args.csv, sample=args.sample)
    t = flags["treatment"]
    root = Path("results/criteo" if args.csv else "results/demo")
    if args.sample:
        root = Path(f"results/sample_{args.sample}")
    root.mkdir(exist_ok=True, parents=True)
    balance = audit(x, t)
    save(root / "audit.json", dict(**balance, reference_error=error, rounds=rounds,
                                  visit=flags["visit"].mean(), conversion=flags["conversion"].mean()))
    print(balance, flush=True)
    split = partition(t, flags["conversion"])
    test = split[2]
    for outcome in ["visit", "conversion"]:
        folder = root / outcome
        folder.mkdir(exist_ok=True)
        y = flags[outcome]
        print("Training", outcome, flush=True)
        scores, settings, var = select(x, t, y, split, not args.csv)
        np.savez("run/" + outcome + ".npz", treatment=t[test], outcome=y[test], **scores)
        save(folder / "validation.json", dict(settings=settings, variance=var))
        timings = []
        for threads in ([1, 4, 8] if args.benchmark else [4]):
            values, stats = evaluate(t[test], y[test], scores, rounds, threads, t[split[0]].mean())
            timings.append(stats)
        if args.benchmark:
            from benchmark import reference
            timings.append(reference(t[test], y[test], scores, rounds))
        table(folder / "timing.csv", timings)
        report(folder, scores, values, t[test], y[test], flags["exposure"][test], t[split[0]].mean())
        print(folder, flush=True)


if __name__ == "__main__":
    main()
