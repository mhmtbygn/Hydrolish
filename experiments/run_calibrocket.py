"""MiniROCKET under the local calibration protocol, all subsets."""
from itertools import combinations
from common import *
from hydrolish.rocket import MiniRocketRidge
a = archive(); y = a.state; X = 10 * np.log10(psd05(a)); out = {}
for k in (1, 2, 3, 5):
    acc = []
    for lay in data.LAYOUTS:
        for S in combinations(data.CONDITIONS, k):
            tr = np.flatnonzero((a.layout == lay) & np.isin(a.condition, S)); te = np.flatnonzero((a.layout == lay) & ~np.isin(a.condition, S))
            m = MiniRocketRidge().fit(X[tr].reshape(-1, *X.shape[2:]), np.repeat(y[tr], 60))
            acc.append(float((svm.vote(m.predict(X[te].reshape(-1, *X.shape[2:])).reshape(len(te), 60))[0] == y[te]).mean()))
    out[k] = acc; print("CALROCKET", k, len(acc), f"{np.mean(acc):.4f} {min(acc):.2f}-{max(acc):.2f}", flush=True)
dump("calib_rocket_12.json", out)
