"""Data of one inspection session: the fold that withholds one flow regime.
The review threshold is the smallest vote share on a 0.05 grid (0.50-0.95) at which
every accepted inner validation recording is correct; test pairs do not enter it.
usage: run_session.py [FLOW]"""
from common import *
flow = sys.argv[1] if len(sys.argv) > 1 else "ND"
a = archive(); P = psd05(a); y = a.state; X = features(P, "hyb_4_5"); NL = data.STATES.index("NL")
f = [f for f in json.load(open(os.path.join(RES, "svm_hyb_4_5_12.json")))["protocols"]["flow"]["folds"] if f["fold"] == flow][0]; c = tuple(f["config"])
te = np.array(f["test"]); tr = np.setdiff1d(np.arange(60), te); sh, ok = [], []
for g in np.unique(a.flow[tr]):
    i, j = tr[a.flow[tr] != g], tr[a.flow[tr] == g]; w, s, _ = svm.vote(svm.fit_windows(X, y, i, j, [c])[c]); sh += list(s); ok += list(w == y[j])
sh, ok = np.array(sh), np.array(ok); grid = np.round(np.arange(.5, .951, .05), 2)
good = [t for t in grid if ok[sh >= t - 1e-9].all()]; thr = float(good[0]) if good else float(grid[-1])
lab = np.array(f["labels"]); w, s, n = svm.vote(lab)
pairs = [dict(recording=str(a.names[r]), layout=str(a.layout[r]), true=data.STATES[y[r]], label=data.STATES[w[k]], share=float(s[k]), votes=n[k].tolist(), auto=bool(s[k] >= thr - 1e-9)) for k, r in enumerate(te)]
h = y[te] == NL
out = dict(flow=flow, config=c, threshold=thr, threshold_met=bool(good), inner_correct=int(ok.sum()), inner_n=len(ok), pairs=pairs, healthy_windows=int(h.sum() * 60), healthy_windows_leak=int((lab[h] != NL).sum()))
print({k: v for k, v in out.items() if k != "pairs"}); [print(p) for p in pairs]
dump(f"session_{flow}.json", out)
