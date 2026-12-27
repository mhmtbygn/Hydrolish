"""Explanation stability of three coding grids under condition holdout: a linear SVM
(C = 0.01) per outer fold; similarity of the explanations between the six fold models.
r_profile: mean pairwise Pearson r of the 32-value margin profile (2 sensors x 16
frequency bins of 250 Hz) averaged over all 60 recordings, each recording explained
by every fold model for the same class pair (true class v nearest rival of that model's mean margin)."""
from itertools import combinations
from common import *
a = archive(); P = psd05(a); y = a.state; out = {}
for rep in ("hyb_64_t1", "hyb_all_t1", "hyb_4_5", "slopes_1"):
    d = REPS.get(rep) or GRIDS.get(rep); X, meta = code.features(P, **d); p = X.shape[-1]
    f = np.array([min(15, int((m[4] + 1) * (4000 / m[1]) // 250)) for m in meta]); ch = np.array([m[3] for m in meta]); bin_ = ch * 16 + f
    prof = []; W = []
    for _, tr, te in protocols.condition_holdout(a):
        F = X[tr].reshape(-1, p); mu = F.mean(0, dtype=float); sd = F.std(0, dtype=float); sd[sd == 0] = 1; Z = (F - mu) / sd
        m = svm.SVC(kernel="linear", C=0.01).fit(Z, np.repeat(y[tr], 60)); c = m.coef_; W.append(c)
        pairs = list(combinations(range(5), 2)); R = np.zeros((60, 4, 32)); zr = ((X.mean(1) - mu) / sd)
        for r in range(60):
            j = 0
            for q, (u, v) in enumerate(pairs):
                if y[r] in (u, v):
                    s = 1 if y[r] == u else -1
                    R[r, j] = np.bincount(bin_, s * c[q] * zr[r], 32); j += 1
        prof.append(R)
    cc = [np.mean([np.corrcoef(prof[i][r, j], prof[k][r, j])[0, 1] for r in range(60) for j in range(4)]) for i, k in combinations(range(6), 2)]
    cw = [np.corrcoef(W[i].ravel(), W[k].ravel())[0, 1] for i, k in combinations(range(6), 2)]
    top = [np.mean([len(set(np.argsort(-np.abs(W[i][q]))[:p // 10]) & set(np.argsort(-np.abs(W[k][q]))[:p // 10])) / (p // 10) for q in range(10)]) for i, k in combinations(range(6), 2)]
    t = []
    for _ in range(8):
        s = time.perf_counter(); code.features(P[0], **d); t.append(1e3 * (time.perf_counter() - s))
    out[rep] = dict(dim=p, r_profile=np.mean(cc), r_profile_min=min(cc), r_weight=np.mean(cw), overlap10=np.mean(top), encode_ms=np.mean(t[3:]))
    print("STAB", rep, {k: round(float(v), 3) for k, v in out[rep].items()}, flush=True)
dump("stability.json", out)
