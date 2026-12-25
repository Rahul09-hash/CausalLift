import subprocess
import time
import numpy as np
import psutil


def area(cell):
    nt = np.cumsum(cell // 2)
    nc = np.arange(1, len(nt) + 1) - nt
    q = np.cumsum(cell == 3) - np.cumsum(cell == 1) * nt / np.maximum(nc, 1)
    return q.sum() - q[-1] * (len(q) + 1) / 2


def qini(t, y, scores):
    cell = 2 * t + y
    ideal = np.repeat([3, 0, 2, 1], np.bincount(cell, minlength=4)[[3, 0, 2, 1]])
    return area(cell[np.argsort(-scores, kind="stable")]) / area(ideal)


def evaluate(t, y, predictions, rounds, threads, e=.85):
    with open("run/input.bin", "wb") as f:
        (2 * t + y).astype("uint8").tofile(f)
        for scores in predictions.values():
            np.argsort(-scores, kind="stable").astype("int32").tofile(f)
    start = time.perf_counter()
    process = subprocess.Popen(["run/evaluate.exe", str(len(t)), str(len(predictions)), str(rounds), str(threads), str(e)])
    monitor = psutil.Process(process.pid)
    peak = 0
    while process.poll() is None:
        try:
            peak = max(peak, monitor.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(.01)
    if process.wait():
        raise RuntimeError("Evaluator failed. Check treatment and outcome counts.")
    stats = dict(threads=threads, seconds=time.perf_counter() - start, peak_mb=peak / 1e6)
    values = np.fromfile("run/metrics.bin").reshape(rounds + 1, len(predictions), 6)
    return values, stats


def verify():
    rng = np.random.default_rng(17)
    t = rng.binomial(1, .85, 50000)
    y = rng.binomial(1, .04, 50000)
    scores = rng.normal(size=len(t))
    values, _ = evaluate(t, y, {"check": scores}, 3, 1)
    error = abs(values[0, 0, 0] - qini(t, y, scores))
    assert error < 1e-9, error
    other, _ = evaluate(t, y, {"check": scores}, 3, 4)
    np.testing.assert_array_equal(values, other)
    return error


def pvalue(diff):
    tail = min(np.sum(diff <= 0), np.sum(diff >= 0))
    return min(1., 2 * (tail + 1) / (len(diff) + 1))
