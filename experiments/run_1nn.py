"""Single-scale and temporal 1-NN models: clean holdouts and 10-seed noise tests."""
from common import *
a = archive(); y = a.state; order = np.argsort(np.array([f"{n}" for n in a.names]), kind="stable")
var = a.x.astype(np.float64).var(-1)
def desc(s):
    return np.stack([s[..., :-1], s[..., 1:], s[..., 1:] - s[..., :-1]], -1).reshape(*s.shape[:-2], -1)
def reps(x):
    p30 = code.recording_psd(x, 240000, 4096)[:, 0]; p1 = code.recording_psd(x, 8000, 2048)
    d = code.slopes(p30, 64); s = code.symbols(d, .5).astype(np.int16)
    dt = desc(code.symbols(code.slopes(p1, 64), .5).astype(np.int16)).astype(np.float32)
    return dict(Original=desc(s).astype(np.float32), Ordered=s.reshape(60, -1).astype(np.float32), Slopes=d.reshape(60, -1), Temporal=dt)
def dist(q, r, k):
    if k == "Temporal":
        nq, nr = (q ** 2).sum(-1), (r ** 2).sum(-1); D = np.empty((len(q), len(r)))
        for i in range(len(q)):
            g = nq[i][None, :, None] + nr[:, None, :] - 2 * np.einsum("mf,rnf->rmn", q[i], r, optimize=True)
            D[i] = g.min(2).mean(1)
        return D
    return ((q[:, None] - r[None]) ** 2).sum(-1)
def count(D, folds):
    n = 0
    for _, tr, te in folds:
        o = np.array([i for i in order if i in set(tr)])
        n += int((y[o[D[np.ix_(te, o)].argmin(1)]] == y[te]).sum())
    return n
def one(x):
    return reps(x.astype(np.float64))
C = one(a.x); out = {}
for k in C:
    D = dist(C[k], C[k], k); out[k] = {p: count(D, f(a)) for p, f in protocols.OUTER.items()}
print(out, flush=True)
F = protocols.condition_holdout(a); noise = {}
for snr in [int(s) for s in sys.argv[1].split(",")]:
    for s in range(10):
        e = np.stack([np.random.default_rng([s, r]).normal(size=(2, 240000)) * np.sqrt(var[r] / 10 ** (snr / 10))[:, None] for r in range(60)])
        N = one(a.x + e)
        for k in N:
            if snr != 20: noise.setdefault(f"query {k} {snr}", []).append(count(dist(N[k], C[k], k), F))
            if snr in (60, 40, 20): noise.setdefault(f"matched {k} {snr}", []).append(count(dist(N[k], N[k], k), F))
for k, v in noise.items(): print(k, f"{np.mean(v):.1f} +- {np.std(v, ddof=1):.1f}", v)
dump(f"nn_{sys.argv[1]}.json", dict(clean=out, noise=noise))
