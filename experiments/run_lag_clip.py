"""Channel-lag and digital-rail sensitivity of the nested grouped SVMs.
usage: run_lag_clip.py REP ZIP"""
from common import *
rep, zp = sys.argv[1], sys.argv[2]
a = archive(); P = psd05(a); y = a.state
arc, _ = data.load(zp); assert arc.names == list(a.names)
X = features(P, rep)
J = json.load(open(os.path.join(RES, f"svm_{rep}_12.json")))["protocols"]
out = dict(lag={}, clip={})
Q = {}
for ms in (-100, -50, -25, 25, 50, 100):
    n = abs(ms) * 8; o = (0, n) if ms > 0 else (n, 0)      # positive: H2 is read later than H1
    x = np.stack([np.stack([arc.full[r][c][o[c]:o[c] + 240000] for c in (0, 1)]) for r in range(60)])
    Q[ms] = features(code.recording_psd(x), rep)
    out["lag"][ms] = dict(changed=float((Q[ms] != X).mean()))
rail = data.rail_counts(code.cut_windows(a.x)).max(-1) > 0           # (rec, win)
print("windows with rail samples", int(rail.sum()), "of", rail.size)
p = X.shape[-1]
for proto in ("condition", "flow"):
    ok = {ms: 0 for ms in Q}; same = {ms: 0 for ms in Q}; pred_masked = np.full(60, -1); share_m = np.zeros(60); left = (~rail).sum(1)
    for f, (_, tr, te) in zip(J[proto]["folds"], protocols.OUTER[proto](a)):
        c = tuple(f["config"]); base = svm.vote(np.array(f["labels"]))[0]
        Z = np.concatenate([X[tr]] + [Q[m][te] for m in Q]); i = np.arange(len(Z))
        lab = svm.fit_windows(Z, np.concatenate([y[tr]] + [y[te]] * len(Q)), i[:len(tr)], i[len(tr):], [c])[c]
        for j, m in enumerate(Q):
            v = svm.vote(lab[j * len(te):(j + 1) * len(te)])[0]
            ok[m] += int((v == y[te]).sum()); same[m] += int((v == base).sum())
        # rail windows removed from training, scaling and voting
        Xt, yt = X[tr][~rail[tr]], np.repeat(y[tr], 60).reshape(-1, 60)[~rail[tr]]
        ztr, zte = svm.standardise(Xt, X[te].reshape(-1, p)); G = svm.grams(ztr, zte)[c[0]]
        L = svm.SVC(kernel="precomputed", C=c[1]).fit(G[0].astype(float), yt).predict(G[1].astype(float)).reshape(len(te), 60)
        for k, r in enumerate(te):
            w = L[k][~rail[r]]
            if len(w): b = np.bincount(w, minlength=5); pred_masked[r] = b.argmax(); share_m[r] = b.max() / len(w)
    for m in Q: out["lag"][m][proto] = dict(correct=ok[m], same=same[m])
    out["clip"][proto] = dict(correct=int((pred_masked == y).sum()), pred=pred_masked, windows_left=left)
    print("LAG", rep, proto, ok, same, "| masked", int((pred_masked == y).sum()), "min windows left", left.min(), flush=True)
print({m: round(v["changed"], 4) for m, v in out["lag"].items()})
dump(f"lagclip_{rep}.json", out)
