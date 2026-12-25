import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedKFold
from metrics import qini


def fit(x, t, y, leaves, trees):
    params = dict(n_estimators=trees, num_leaves=leaves, learning_rate=.08,
                  random_state=42, n_jobs=4, verbosity=-1, min_child_samples=80)
    e = t.mean()

    def classifier(a, b):
        return LGBMClassifier(**params).fit(a, b)

    def regression(a, b):
        return LGBMRegressor(**params).fit(a, b)

    def outcomes(rows):
        models = []
        for arm in (0, 1):
            ids = rows[t[rows] == arm]
            models.append(classifier(x[ids], y[ids]))
        return models

    def prob(model, a):
        return model.predict_proba(a)[:, 1]

    naive = classifier(x, y)
    single = classifier(np.column_stack([x, t]), y)
    control, treated = outcomes(np.arange(len(t)))
    a, b = x[t == 0], x[t == 1]
    x0 = regression(a, prob(treated, a) - y[t == 0])
    x1 = regression(b, y[t == 1] - prob(control, b))
    del a, b
    z = y * (t - e) / (e * (1 - e))
    ipw = regression(x, z)
    psi = np.empty(len(x))
    folds = StratifiedKFold(5, shuffle=True, random_state=17)
    for train, held in folds.split(x, 2 * t + y):
        m0, m1 = outcomes(train)
        u, v = prob(m0, x[held]), prob(m1, x[held])
        residual = np.where(t[held], (y[held] - v) / e, -(y[held] - u) / (1 - e))
        psi[held] = v - u + residual
    dr = regression(x, psi)

    def predict(a):
        on = np.column_stack([a, np.ones(len(a), dtype="f")])
        off = on.copy()
        off[:, -1] = 0
        yield "Naive", prob(naive, a)
        yield "S", prob(single, on) - prob(single, off)
        yield "T", prob(treated, a) - prob(control, a)
        d0, d1 = x0.predict(a), x1.predict(a)
        yield "X", e * d0 + (1 - e) * d1
        for g in np.linspace(0, 1, 11):
            yield f"X-{g:.1f}", g * d0 + (1 - g) * d1
        yield "IPW", ipw.predict(a)
        yield "DR", dr.predict(a)

    return predict, dict(ipw=z.var(), dr=psi.var())


def select(x, t, y, split, demo):
    train, valid, test = split
    best, chosen, variance = {}, {}, {}
    for leaves in [7, 15]:
        predict, var = fit(x[train], t[train], y[train], leaves, 18 if demo else 120)
        variance[leaves] = var
        for name, scores in predict(x[valid]):
            key = "X-tuned" if name.startswith("X-") else name
            value = qini(t[valid], y[valid], scores)
            if key not in best or value > best[key]["qini"]:
                best[key] = dict(qini=value, leaves=leaves, variant=name)
                chosen[key] = predict
    output = {"Random": np.random.default_rng(42).random(len(test))}
    for predict in set(chosen.values()):
        for name, scores in predict(x[test]):
            key = "X-tuned" if name.startswith("X-") else name
            if chosen[key] is predict and best[key]["variant"] == name:
                output[key] = scores
    return dict(sorted(output.items())), best, variance
