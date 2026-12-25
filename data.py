from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

features = [f"f{i}" for i in range(12)]
binary = ["treatment", "exposure", "conversion", "visit"]


def prepare(path, dest=Path("run/criteo.parquet"), sample=None):
    if path:
        types = dict.fromkeys(features, pa.float32())
        types.update(dict.fromkeys(binary, pa.uint8()))
        options = csv.ConvertOptions(column_types=types, include_columns=list(types))
        reader = csv.open_csv(path, read_options=csv.ReadOptions(block_size=8*1024*1024), convert_options=options)
        with pq.ParquetWriter(dest, reader.schema, compression="zstd") as writer:
            for batch in reader:
                writer.write_batch(batch)
    else:
        rng = np.random.default_rng(42)
        n = 60000
        x = rng.normal(size=(12, n)).astype("f")
        t = rng.random(n) < .85
        shown = t & (rng.random(n) < np.where(x[0] > 0, .8, .25))
        effect = shown * np.where(x[1] > .5, .12, -.005)
        visit = rng.random(n) < .025 + .2 * (x[0] > 1) + effect
        sale = visit & (rng.random(n) < .25)
        data = dict(zip(features, x))
        for key, values in zip(binary, [t, shown, sale, visit]):
            data[key] = values.astype("uint8")
        pq.write_table(pa.table(data), dest, compression="zstd")

    if sample:
        with pq.ParquetFile(dest) as source:
            positions = np.random.default_rng(2026).choice(source.metadata.num_rows, sample, replace=False)
            positions.sort()
            batches = []
            start = 0
            for batch in source.iter_batches(batch_size=100000):
                end = start + len(batch)
                lo, hi = positions.searchsorted([start, end])
                batches.append(batch.take(positions[lo:hi] - start))
                start = end
            table = pa.Table.from_batches(batches)
    else:
        table = pq.read_table(dest)
    if any(c.null_count for c in table.columns):
        raise ValueError("Missing values")
    x = np.column_stack([table[k].to_numpy() for k in features])
    flags = {k: table[k].to_numpy() for k in binary}
    if any(a.max() > 1 for a in flags.values()):
        raise ValueError("Expected binary columns")
    return x, flags


def audit(x, t):
    smd = []
    for column in x.T:
        a, b = column[t == 1].astype(float), column[t == 0].astype(float)
        smd.append((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
    pred = np.empty(len(t))
    folds = StratifiedKFold(5, shuffle=True, random_state=7)
    for train, held in folds.split(x, t):
        model = LGBMClassifier(n_estimators=30, n_jobs=4, verbosity=-1, random_state=7)
        model.fit(x[train], t[train])
        pred[held] = model.predict_proba(x[held])[:, 1]
    auc = roc_auc_score(t, pred)
    return dict(rows=len(t), treated=t.mean(), smd=dict(zip(features, smd)),
                auc=auc, balanced=bool(max(map(abs, smd)) < .05 and abs(auc - .5) < .03))


def partition(t, sale):
    key = 2 * t + sale
    train, rest = train_test_split(np.arange(len(t)), test_size=.4, stratify=key, random_state=8)
    valid, test = train_test_split(rest, test_size=.5, stratify=key[rest], random_state=8)
    return train, valid, test
