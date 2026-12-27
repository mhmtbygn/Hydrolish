"""One-versus-one structure and group contributions of the grouped hybrid SVM."""
from common import *
from itertools import combinations
a = archive(); P = psd05(a); y = a.state
X, meta = code.features(P, use_slopes=True); p = X.shape[-1]
kind = np.array([m[0] for m in meta]); B = np.array([m[1] for m in meta]); chn = np.array([m[3] for m in meta])
J = json.load(open(os.path.join(RES, "svm_hyb_4_5_12.json")))["protocols"]; pairs = list(combinations(range(5), 2))
groups = {"symbols": kind == "symbol", "slopes": kind == "slope", **{f"B={b}": B == b for b in R4},
          **{f"{k}s B={b}": (kind == k) & (B == b) for k in ("symbol", "slope") for b in R4}, "H1": chn == 0, "H2": chn == 1}
res = {}
rng = np.random.default_rng(0)
for proto in ("condition", "flow"):
    st = dict(windows=0, condorcet=0, tie=0, wrongpair=0, linear_windows=0); riv_per_rec = []; pos = {g: 0.0 for g in groups}; tot = 0.0; resid = 0.0
    dele = {g: 0 for g in groups}; rnd = {g: 0 for g in groups}; rec_changed = {g: 0 for g in groups}; conds = []; riv_ok = []
    for f, (_, tr, te) in zip(J[proto]["folds"], protocols.OUTER[proto](a)):
        c = tuple(f["config"]); lab, models, ztr, zte, G = svm.fit_windows(X, y, tr, te, [c], want_model=True); m = models[c]
        assert np.array_equal(lab[c], np.array(f["labels"]))
        m.decision_function_shape = "ovo"; d = m.decision_function(G[c[0]][1].astype(float)); pred = lab[c].ravel(); n = len(pred)
        M = np.full((n, 5, 5), np.inf)
        for q, (i, j) in enumerate(pairs): M[:, i, j] = d[:, q]; M[:, j, i] = -d[:, q]
        V = np.stack([(M[:, k] > 0).sum(1) - 1 for k in range(5)], 1)        # diagonal is inf
        assert (V.argmax(1) == pred).all()
        own = M[np.arange(n), pred]; rival = own.argmin(1); mm = own.min(1)
        st["windows"] += n; st["condorcet"] += int((mm > 0).sum()); st["tie"] += int(((V == V.max(1, keepdims=True)).sum(1) > 1).sum())
        rr = rival.reshape(-1, 60); pr = pred.reshape(-1, 60)
        for k, r in enumerate(te):
            win = np.bincount(pr[k], minlength=5).argmax(); z = rr[k][pr[k] == win]; b = np.bincount(z, minlength=5)
            riv_per_rec.append((int(r), int(win), int((b > 0).sum()), float(b.max() / b.sum())))
        if c[0] != "linear": continue
        st["linear_windows"] += n
        # feature weights of every pair
        nS = np.r_[0, np.cumsum(m.n_support_)]; sv = m.support_; W = np.zeros((10, p))
        for q, (i, j) in enumerate(pairs):
            si, sj = slice(nS[i], nS[i + 1]), slice(nS[j], nS[j + 1])
            W[q] = m.dual_coef_[j - 1, si] @ ztr[sv[si]] + m.dual_coef_[i, sj] @ ztr[sv[sj]]
        b0 = m.intercept_; resid = max(resid, float(np.abs(zte @ W.T + b0 - d).max()))
        pid = {ij: q for q, ij in enumerate(pairs)}
        qi = np.array([pid[(min(u, v), max(u, v))] for u, v in zip(pred, rival)]); sg = np.where(pred < rival, 1.0, -1.0)
        T = zte * W[qi] * sg[:, None]; Tp = np.maximum(T, 0); tot += Tp.sum()
        def relabel(keep):
            dd = (zte * keep) @ W.T + b0; v = np.zeros((n, 5), int)
            for q, (i, j) in enumerate(pairs): v[:, i] += dd[:, q] > 0; v[:, j] += dd[:, q] <= 0
            return v.argmax(1)
        base = svm.vote(pr)[0]
        for g, mk in groups.items():
            pos[g] += Tp[:, mk].sum(); q = relabel(~mk); dele[g] += int((q != pred).sum()); rec_changed[g] += int((svm.vote(q.reshape(-1, 60))[0] != base).sum())
            k = np.ones(p, bool); k[rng.choice(p, mk.sum(), replace=False)] = False; rnd[g] += int((relabel(k) != pred).sum())
    L = st["linear_windows"]
    tab = [dict(group=g, n=int(mk.sum()), feature_share=100 * mk.mean(), margin_share=100 * pos[g] / tot, ratio=pos[g] / tot / mk.mean(), deleted=100 * dele[g] / L, random=100 * rnd[g] / L, recordings_changed=rec_changed[g], recordings=L // 60) for g, mk in groups.items()]
    res[proto] = dict(stats=st, table=tab, rivals=riv_per_rec, residual=resid)
    print(proto, st, "resid", resid, "rec with >1 rival", sum(r[2] > 1 for r in riv_per_rec), "median main-rival share", np.median([r[3] for r in riv_per_rec]))
    for t in tab: print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})
dump("explain_svm.json", res)
