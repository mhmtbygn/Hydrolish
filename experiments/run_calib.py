"""Local calibration inside one layout with k labelled conditions, all subsets.
Linear SVM, C = 0.01 (fixed). usage: run_calib.py REP CHANNELS"""
from itertools import combinations
from common import *
rep, ch = sys.argv[1], sys.argv[2]
a = archive(); P = psd05(a); y = a.state
X = features(P, rep, tuple(int(c) - 1 for c in ch))
conds = data.CONDITIONS; out = {}
for k in (1, 2, 3, 5):
    acc = []
    for lay in data.LAYOUTS:
        for S in combinations(conds, k):
            tr = np.flatnonzero((a.layout == lay) & np.isin(a.condition, S))
            te = np.flatnonzero((a.layout == lay) & ~np.isin(a.condition, S))
            lab = svm.fit_windows(X, y, tr, te, [("linear", 0.01)])[("linear", 0.01)]
            acc.append(float((svm.vote(lab)[0] == y[te]).mean()))
    out[k] = acc
    print(rep, ch, k, len(acc), f"{np.mean(acc):.4f} {min(acc):.2f}-{max(acc):.2f}", flush=True)
dump(f"calib_{rep}_{ch}.json", out)
