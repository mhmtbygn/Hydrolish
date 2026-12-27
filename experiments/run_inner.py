"""Does the inner split matter? Recording-grouped inner folds against window-level
stratified three-fold inner folds (windows of one recording on both sides)."""
from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
a = archive(); y = a.state; X = features(psd05(a), "hyb_4_5"); p = X.shape[-1]
J = json.load(open(os.path.join(RES, "svm_hyb_4_5_12.json")))["protocols"]; out = {}
for proto in ("condition", "flow"):
    ok, sel = 0, []
    for f, (_, tr, te) in zip(J[proto]["folds"], protocols.OUTER[proto](a)):
        F = X[tr].reshape(-1, p); t = np.repeat(y[tr], 60); s = {c: 0.0 for c in svm.GRID}
        for i, j in StratifiedKFold(3, shuffle=True, random_state=42).split(F, t):
            Z, Q = svm.standardise(F[i], F[j]); G = svm.grams(Z, Q)
            for c in svm.GRID:
                s[c] += balanced_accuracy_score(t[j], svm.SVC(kernel="precomputed", C=c[1]).fit(G[c[0]][0].astype(float), t[i]).predict(G[c[0]][1].astype(float))) / 3
        c = max(s, key=lambda k: round(s[k], 12)); lab = svm.fit_windows(X, y, tr, te, [c])[c]
        ok += int((svm.vote(lab)[0] == y[te]).sum()); sel.append(c)
        g = dict((tuple(v[:2]), v[2]) for v in f["inner"])
        print(proto, f["fold"], "window-level inner BA %.4f" % s[c], c, "| grouped inner", f["config"], max(g.values()), "/", f["n_inner"], flush=True)
    print("INNER", proto, ok, sel); out[proto] = dict(correct=ok, selected=sel)
dump("inner.json", out)
