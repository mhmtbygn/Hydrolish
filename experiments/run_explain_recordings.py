"""Explanation of every grouped MRH-SVM decision, one record per test recording.

For each window that carries the recording label, the rival is the class with the
smallest pairwise margin. Linear fold: signed terms per feature, reported by 125-Hz
bin and hydrophone, resolution, threshold and feature type. RBF fold: signed terms
per support vector, reported by the class and by the recording the vector comes from.
Terms are averaged over the supporting windows. The mean terms and the mean bias
add up to the mean margin, and the largest residual is stored.
usage: run_explain_recordings.py [REP]   (default hyb_4_5)"""
from common import *
from itertools import combinations
rep = sys.argv[1] if len(sys.argv) > 1 else "hyb_4_5"
a = archive(); P = psd05(a); y = a.state; X = features(P, rep); p = X.shape[-1]
_, meta = code.features(P[:1], **{**REPS, **GRIDS}[rep])
kind = np.array([m[0] for m in meta]); B = np.array([m[1] for m in meta]); thr = np.array([m[2] if m[2] is not None else -1.0 for m in meta], float)
chn = np.array([m[3] for m in meta]); edge = (np.array([m[4] for m in meta]) + 1) * 4000.0 / B          # frequency of the band boundary
fbin = np.minimum((edge // 125).astype(int), 31)
J = json.load(open(os.path.join(RES, f"svm_{rep}_12.json")))["protocols"]; pairs = list(combinations(range(5), 2)); S5 = data.STATES
out = []; worst = 0.0
for proto in ("condition", "flow", "layout"):
    for f, (name, tr, te) in zip(J[proto]["folds"], protocols.OUTER[proto](a)):
        c = tuple(f["config"]); lab, models, ztr, zte, G = svm.fit_windows(X, y, tr, te, [c], want_model=True); m = models[c]; K = G[c[0]][1].astype(float)
        assert np.array_equal(lab[c], np.array(f["labels"]))
        m.decision_function_shape = "ovo"; d = m.decision_function(K)
        nS = np.r_[0, np.cumsum(m.n_support_)]; sv = m.support_; A = np.zeros((10, len(sv)))
        for q, (i, j) in enumerate(pairs):
            si, sj = slice(nS[i], nS[i + 1]), slice(nS[j], nS[j + 1]); A[q, si] = m.dual_coef_[j - 1, si]; A[q, sj] = m.dual_coef_[i, sj]
        if c[0] == "linear": W = A @ ztr[sv].astype(float)
        M = np.full((len(d), 5, 5), np.inf)
        for q, (i, j) in enumerate(pairs): M[:, i, j] = d[:, q]; M[:, j, i] = -d[:, q]
        win, share, counts = svm.vote(lab[c]); svrec = tr[sv // 60]; svcls = y[svrec]
        for k, r in enumerate(te):
            u = int(win[k]); w = k * 60 + np.flatnonzero(lab[c][k] == u); riv = M[w, u].argmin(1); margin = M[w, u].min(1)
            q = np.array([pairs.index((min(u, v), max(u, v))) for v in riv]); sg = np.where(u < riv, 1.0, -1.0)
            if c[0] == "linear": T = zte[w].astype(float) * W[q] * sg[:, None]
            else: T = K[w][:, sv] * A[q] * sg[:, None]
            bias = m.intercept_[q] * sg; res = float(np.abs(T.sum(1) + bias - margin).max()); worst = max(worst, res); t = T.mean(0)
            e = dict(protocol=proto, fold=str(name), recording=str(a.names[r]), true=S5[y[r]], label=S5[u], kernel=c[0], C=c[1], vote_share=float(share[k]),
                     votes={S5[s]: int(counts[k][s]) for s in range(5)}, supporting_windows=len(w), rivals={S5[s]: int((riv == s).sum()) for s in range(5) if (riv == s).any()},
                     mean_margin=float(margin.mean()), mean_bias=float(bias.mean()), residual=res)
            if c[0] == "linear":
                e["by_frequency_bin_125Hz"] = {f"H{h + 1}": [float(t[(fbin == b) & (chn == h)].sum()) for b in range(32)] for h in (0, 1)}
                e["by_resolution"] = {str(b): float(t[B == b].sum()) for b in sorted(set(B))}
                e["by_type"] = {s: float(t[kind == s].sum()) for s in sorted(set(kind))}
                e["by_threshold_dB"] = {f"{h:g}": float(t[(thr == h) & (kind == "symbol")].sum()) for h in sorted(set(thr[kind == "symbol"]))}
            else:
                e["by_support_vector_class"] = {S5[s]: float(t[svcls == s].sum()) for s in range(5)}
                z = {int(s): float(t[svrec == s].sum()) for s in np.unique(svrec)}; o = sorted(z, key=lambda s: -abs(z[s]))[:5]
                e["largest_reference_recordings"] = [dict(recording=str(a.names[s]), state=S5[y[s]], contribution=z[s]) for s in o]
                i = np.argsort(-np.abs(t))[:5]; e["largest_support_vectors"] = [dict(recording=str(a.names[svrec[s]]), window=int(sv[s] % 60), state=S5[svcls[s]], contribution=float(t[s])) for s in i]
            out.append(e)
        print(proto, name, c, "largest residual", f"{worst:.1e}", flush=True)
dump(f"explain_recordings_{rep}.json", out)
