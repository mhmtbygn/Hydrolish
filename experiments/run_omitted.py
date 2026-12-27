"""Omitted leak type AND operating condition, binary leak screening.
(1) supervised linear SVM (LinearSVC, squared hinge, C = 0.01) on leak v healthy;
(2) one-class detectors fitted on the healthy training recordings only.
Threshold of a one-class detector: the largest leave-one-recording-out score of
the healthy training recordings (no leak recording is used).
usage: run_omitted.py REP CHANNELS"""
import warnings
from common import *
from sklearn.svm import LinearSVC, OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
rep, ch = sys.argv[1], sys.argv[2]
a = archive(); P = psd05(a); y = a.state; NL = data.STATES.index("NL")
X = features(P, rep, tuple(int(c) - 1 for c in ch)); p = X.shape[-1]
leak = y != NL


def sup():
    rows = []
    for t in [s for s in range(5) if s != NL]:
        for c in data.CONDITIONS:
            tr = np.flatnonzero((y != t) & (a.condition != c))
            te = np.flatnonzero(((y == t) | (y == NL)) & (a.condition == c))
            ztr, zte = svm.standardise(X[tr].reshape(-1, p), X[te].reshape(-1, p))
            m = LinearSVC(C=0.01, loss="squared_hinge", dual=True, random_state=0, max_iter=20000).fit(ztr, np.repeat(leak[tr].astype(int), 60))
            d = m.decision_function(zte).reshape(len(te), 60)
            for i, r in enumerate(te):
                rows.append(dict(omit=data.STATES[t], cond=c, rec=int(r), leak=bool(leak[r]), layout=str(a.layout[r]),
                                 share=float((d[i] > 0).mean()), margin=float(d[i].mean())))
    return rows


def scorers(Z):
    """Outlier scores (higher = more anomalous) from healthy windows Z (rec, win, feat)."""
    F = Z.reshape(-1, Z.shape[-1]); q = PCA(n_components=20, svd_solver="randomized", random_state=0).fit(F); G = q.transform(F)
    oc = OneClassSVM(nu=0.1, gamma="scale").fit(F)
    iso = IsolationForest(n_estimators=300, random_state=42, n_jobs=1).fit(F)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(F)
    lw = LedoitWolf().fit(G)
    def nn(Q):
        d = (Q ** 2).sum(1)[:, None] + (F ** 2).sum(1)[None] - 2 * Q @ F.T
        return np.sqrt(np.maximum(d.min(1), 0))
    return {"One-class SVM": lambda Q: -oc.decision_function(Q),
            "Isolation forest": lambda Q: -iso.score_samples(Q),
            "Local outlier factor": lambda Q: -lof.score_samples(Q),
            "Mahalanobis distance": lambda Q: np.sqrt(lw.mahalanobis(q.transform(Q))),
            "Nearest healthy window": nn}


def one_class():
    """Fitted per withheld condition: 10 healthy training pairs (5 conditions x 2 layouts).
    No leak label enters, so the omitted leak type is irrelevant and each leak is tested once."""
    rows = []
    for c in data.CONDITIONS:
        H = np.flatnonzero((y == NL) & (a.condition != c)); te = np.flatnonzero(a.condition == c)
        def run(trn, q):
            ztr, zq = svm.standardise(X[trn].reshape(-1, p), X[q].reshape(-1, p))
            S = scorers(ztr.reshape(len(trn), 60, p))
            return {k: f(zq).reshape(len(q), 60).mean(1) for k, f in S.items()}
        loo = {}
        for h in H:
            for k, v in run(H[H != h], np.array([h])).items():
                loo.setdefault(k, []).append(float(v[0]))
        for k, v in run(H, te).items():
            for i, r in enumerate(te):
                rows.append(dict(det=k, cond=c, rec=int(r), state=data.STATES[y[r]], leak=bool(leak[r]), layout=str(a.layout[r]),
                                 score=float(v[i]), thr=max(loo[k])))
    return rows


S = sup(); L = [r for r in S if r["leak"]]; Hh = [r for r in S if not r["leak"]]
det = lambda r: r["share"] > 0.5
print("SUP", rep, ch, "detected", sum(map(det, L)), "/", len(L), {t: sum(det(r) for r in L if r["omit"] == t) for t in ("CC", "LC", "OL", "GL")},
      "BR-GL", sum(det(r) for r in L if r["omit"] == "GL" and r["layout"] == "BR"), "unanimous misses", sum(r["share"] == 0 for r in L), "FA", sum(map(det, Hh)), "/", len(Hh), flush=True)
O = one_class() if len(sys.argv) < 4 else []
for k in dict.fromkeys(r["det"] for r in O):
    R = [r for r in O if r["det"] == k]; l = [r for r in R if r["leak"]]; h = [r for r in R if not r["leak"]]
    au = np.mean([roc_auc_score([r["leak"] for r in R if r["cond"] == c], [r["score"] for r in R if r["cond"] == c]) for c in data.CONDITIONS])
    print(rep, ch, k, "det", sum(r["score"] > r["thr"] for r in l), "/48", {t: sum(r["score"] > r["thr"] for r in l if r["state"] == t) for t in ("CC", "LC", "OL", "GL")},
          "BR-GL", sum(r["score"] > r["thr"] for r in l if r["state"] == "GL" and r["layout"] == "BR"), "FA", sum(r["score"] > r["thr"] for r in h), "/12 AUC(cond)", round(au, 3), flush=True)
dump(f"omitted_{rep}_{ch}.json", dict(supervised=S, one_class=O))
