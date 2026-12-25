import time
import psutil
import numpy as np
from metrics import area


def reference(t, y, scores, rounds):
    rng = np.random.default_rng(87)
    cell = 2 * t + y
    groups = [np.flatnonzero(cell == i) for i in range(4)]
    orders = [np.argsort(-a, kind="stable") for a in scores.values()]
    proc = psutil.Process()
    start = time.perf_counter()
    peak = 0
    best = area(np.repeat([3, 0, 2, 1], np.bincount(cell)[[3, 0, 2, 1]]))
    for _ in range(rounds):
        sample = np.concatenate([rng.choice(g, len(g)) for g in groups])
        weights = np.bincount(sample, minlength=len(t))
        for order in orders:
            ranked = np.repeat(cell[order], weights[order])
            score = area(ranked) / best
            peak = max(peak, proc.memory_info().rss)
    return dict(threads="NumPy", seconds=time.perf_counter()-start, peak_mb=peak/1e6)
