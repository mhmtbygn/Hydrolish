"""Local screening with k verified healthy pairs of the target layout and no leak label.
Score: mean over query windows of the smallest distance to a healthy reference window
(MR code: squared Euclidean symbol distance; slopes: squared Euclidean, dB^2).
Threshold (k >= 2): largest leave-one-out score among the k references."""
from itertools import combinations
from common import *
from sklearn.metrics import roc_auc_score
a = archive(); P = psd05(a); y = a.state; NL = 3; out = {}
for rep in ("sym_4_5", "slopes_1", "slopes_4", "logpsd"):
    F = features(P, rep).reshape(3600, -1).astype(np.float32); n = (F ** 2).sum(1); D = n[:, None] + n[None] - 2 * F @ F.T
    D = D.reshape(60, 60, 60, 60)
    out[rep] = {}
    for k in (1, 2, 3, 5):
        au, se, sp, miss = [], [], [], []
        for lay in data.LAYOUTS:
            H = np.flatnonzero((a.layout == lay) & (y == NL)); L = np.flatnonzero((a.layout == lay) & (y != NL))
            for S in combinations(H, k):
                S = np.array(S); sc = lambda q, R: D[q][:, R].min((1, 2)).mean()
                h = np.array([sc(q, S) for q in H if q not in S]); l = np.array([sc(q, S) for q in L])
                au.append(roc_auc_score([0] * len(h) + [1] * len(l), np.r_[h, l]))
                if k > 1:
                    t = max(sc(q, S[S != q]) for q in S); se.append((l > t).mean()); sp.append((h <= t).mean())
        out[rep][k] = dict(n=len(au), auc=np.mean(au), auc_min=min(au), sens=np.mean(se) if se else None, spec=np.mean(sp) if sp else None)
        print("HEALTHY", rep, k, {q: None if v is None else round(float(v), 3) for q, v in out[rep][k].items()}, flush=True)
dump("healthy.json", out)
