"""Nested grouped SVM for one representation under every outer protocol.
usage: run_svm.py REP CHANNELS PROTOCOLS   (CHANNELS: 12, 1 or 2)"""
from common import *
rep, ch, protos = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
a = archive(); P = psd05(a); y = a.state
X = features(P, rep, tuple(int(c) - 1 for c in ch))
out = dict(rep=rep, ch=ch, dim=X.shape[-1], protocols={})
for p in protos:
    t0 = time.time(); g = protocols.inner_groups(a, p); folds = []
    for name, tr, te in protocols.OUTER[p](a):
        sc = svm.inner_scores(X, y, g, tr)
        cfg = svm.pick(sc)
        lab = svm.fit_windows(X, y, tr, te, [cfg])[cfg]
        folds.append(dict(fold=name, test=te, config=cfg, inner=[[*k, v] for k, v in sc.items()], n_inner=len(tr), labels=lab))
    ok = sum(int((svm.vote(f["labels"])[0] == y[f["test"]]).sum()) for f in folds)
    out["protocols"][p] = dict(correct=ok, folds=folds, seconds=time.time() - t0)
    print(rep, ch, X.shape[-1], p, ok, [f["config"] for f in folds], round(time.time() - t0), flush=True)
dump(f"svm_{rep}_{ch}.json", out)
