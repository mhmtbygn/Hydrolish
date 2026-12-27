"""Why the Mahalanobis score ranks leaks below healthy recordings.
Same folds, scaling, 20-component PCA and shrinkage covariance as run_omitted.py.
For each withheld condition: score distributions, explained variance, share of the
energy of each test window outside the PCA subspace, and the AUC of the energy
inside, of the reconstruction error and of the plain distance to the healthy mean.
The direction of the original score is not changed.
usage: run_mahalanobis.py [REP]"""
from common import *
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
rep = sys.argv[1] if len(sys.argv) > 1 else "hyb_4_5"
a = archive(); P = psd05(a); y = a.state; NL = data.STATES.index("NL"); X = features(P, rep); p = X.shape[-1]; leak = y != NL
rows, ev, spread = [], [], []
def view(H, q):
    ztr, zq = svm.standardise(X[H].reshape(-1, p), X[q].reshape(-1, p))
    m = PCA(n_components=20, svd_solver="randomized", random_state=0).fit(ztr); G, Q = m.transform(ztr), m.transform(zq)
    lw = LedoitWolf().fit(G); tot = ((zq - ztr.mean(0)) ** 2).sum(1); ins = (Q ** 2).sum(1); f = lambda v: v.reshape(len(q), 60).mean(1)
    # variance between and within the healthy recordings on the leading component
    g = G[:, 0].reshape(len(H), 60); spread.append(float(g.mean(1).var() / (g.mean(1).var() + g.var(1).mean())))
    return m, dict(mahalanobis=f(np.sqrt(lw.mahalanobis(Q))), inside=f(ins), outside=f(tot - ins), distance=f(tot), outside_share=f((tot - ins) / tot))
for c in data.CONDITIONS:
    H = np.flatnonzero((y == NL) & (a.condition != c)); te = np.flatnonzero(a.condition == c)
    m, v = view(H, te); ev.append(float(m.explained_variance_ratio_.sum()))
    rows += [dict(cond=c, rec=int(r), state=data.STATES[y[r]], layout=str(a.layout[r]), leak=bool(leak[r]), **{k: float(x[i]) for k, x in v.items()}) for i, r in enumerate(te)]
out = dict(explained=ev, between_recording_share_pc1=spread, rows=rows, auc={}, median={})
for k in ("mahalanobis", "inside", "outside", "distance", "outside_share"):
    out["auc"][k] = float(np.mean([roc_auc_score([r["leak"] for r in rows if r["cond"] == c], [r[k] for r in rows if r["cond"] == c]) for c in data.CONDITIONS]))
    out["median"][k] = {s: [float(q) for q in np.percentile([r[k] for r in rows if r["state"] == s], (50, 0, 100))] for s in data.STATES}
    out["median"][k]["leak"] = [float(q) for q in np.percentile([r[k] for r in rows if r["leak"]], (50, 0, 100))]
    print("MAHA", rep, k, "AUC", round(out["auc"][k], 3), {s: [round(q, 2) for q in v] for s, v in out["median"][k].items()})
print("explained variance of 20 components", np.round(ev, 3), "between-recording share of PC1", np.round(spread, 3))
for c in data.CONDITIONS:
    q = [r for r in rows if r["cond"] == c]; print(c, "healthy", [round(r["mahalanobis"], 2) for r in q if not r["leak"]], "leak", sorted(round(r["mahalanobis"], 2) for r in q if r["leak"]))
dump(f"mahalanobis_{rep}.json", out)
