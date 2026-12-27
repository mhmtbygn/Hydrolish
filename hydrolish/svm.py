"""Grouped, nested support vector evaluation with precomputed Gram matrices.

The recording is the unit of every split. All 60 windows of a recording stay on
one side of each inner and outer partition, scaling is refitted on every
training partition, and a setting is scored by the number of correct inner
RECORDING votes.
"""
import numpy as np
from sklearn.svm import SVC

GRID = (("linear", 0.01), ("linear", 0.1), ("linear", 1.0), ("rbf", 1.0), ("rbf", 10.0), ("rbf", 100.0))


def standardise(tr, te):
    mu = tr.mean(0, dtype=np.float64)
    sd = tr.std(0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return ((tr - mu) / sd).astype(np.float32), ((te - mu) / sd).astype(np.float32)


def grams(ztr, zte):
    ktr, kte = ztr @ ztr.T, zte @ ztr.T
    ntr, nte = np.diag(ktr).copy(), (zte ** 2).sum(1)
    gamma = 1.0 / (ztr.shape[1] * float(ztr.var()))
    rtr = np.exp(-gamma * np.maximum(ntr[:, None] + ntr[None] - 2 * ktr, 0))
    rte = np.exp(-gamma * np.maximum(nte[:, None] + ntr[None] - 2 * kte, 0))
    return {"linear": (ktr, kte), "rbf": (rtr, rte)}


def vote(labels, n_classes=5):
    """labels (rec, win) -> winning class (lowest code on a tie) and vote share."""
    counts = np.stack([(labels == k).sum(1) for k in range(n_classes)], 1)
    return counts.argmax(1), counts.max(1) / labels.shape[1], counts


def fit_windows(X, y, tr, te, configs, want_model=False):
    """X (rec, win, feat). Returns {config: window labels (len(te), win)}."""
    W, p = X.shape[1], X.shape[2]
    ztr, zte = standardise(X[tr].reshape(-1, p), X[te].reshape(-1, p))
    G = grams(ztr, zte)
    ytr = np.repeat(y[tr], W)
    out, models = {}, {}
    for k, C in configs:
        m = SVC(kernel="precomputed", C=C, cache_size=1000).fit(G[k][0].astype(np.float64), ytr)
        out[(k, C)] = m.predict(G[k][1].astype(np.float64)).reshape(len(te), W)
        models[(k, C)] = m
    return (out, models, ztr, zte, G) if want_model else out


def inner_scores(X, y, groups, tr, configs=GRID):
    """Correct inner recording votes pooled over inner leave-one-group-out folds."""
    score = {c: 0 for c in configs}
    for g in np.unique(groups[tr]):
        a, b = tr[groups[tr] != g], tr[groups[tr] == g]
        for c, lab in fit_windows(X, y, a, b, configs).items():
            score[c] += int((vote(lab)[0] == y[b]).sum())
    return score


def pick(score):
    """Highest count; ties keep the first (simplest) configuration."""
    best = max(score.values())
    return next(c for c in score if score[c] == best)
