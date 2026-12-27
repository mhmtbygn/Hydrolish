"""1-NN Hydrolish-MR explanation under a stratified random window partition (seed 42, first fold).
Random deletion is repeated 100 times per group with sets of equal size."""
from common import *
from sklearn.model_selection import StratifiedKFold
a = archive(); arc, _ = data.load(sys.argv[1])
F, y = [], []
for r in range(60):
    n = min(len(arc.full[r][0]), len(arc.full[r][1])) // 4000 * 4000
    x = np.stack([c[:n] for c in arc.full[r]])[None]
    f, meta = code.features(code.recording_psd(x)[0]); F.append(f); y.append(np.full(len(f), a.state[r]))
F, y = np.concatenate(F), np.concatenate(y); print("windows", F.shape)
tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42).split(F, y))
B = np.array([m[1] for m in meta]); h = np.array([m[2] for m in meta]); ch = np.array([m[3] for m in meta])
R, ry = F[tr], y[tr]; Q, qy = F[te], y[te]
def D(keep):
    q, r = Q[:, keep], R[:, keep]
    return (q ** 2).sum(1)[:, None] + (r ** 2).sum(1)[None] - 2 * q @ r.T
def nn(d):
    w = d.argmin(1); lab = ry[w]; e = d.copy(); e[lab[:, None] == ry[None]] = np.inf
    return w, lab, e.argmin(1)
d = D(slice(None)); w, lab, c = nn(d)
G = (Q - R[c]) ** 2 - (Q - R[w]) ** 2; mar = G.sum(1); pos = np.maximum(G, 0)
print("accuracy", (lab == qy).mean(), "median margin", np.median(mar), "ident", np.abs(mar - (d[np.arange(len(Q)), c] - d[np.arange(len(Q)), w])).max())
def tab(key, vals, name):
    out = []
    for v in vals:
        m = key == v; share = 100 * pos[:, m].sum() / pos.sum(); share2 = 100 * (pos[:, m].sum(1) / pos.sum(1)).mean(); fs = 100 * m.mean()
        rng = np.random.default_rng(0)
        dele = 100 * (nn(D(~m))[1] != lab).mean(); only = 100 * (nn(D(m))[1] != lab).mean()
        rnd = []
        for _ in range(100):
            k = np.ones(len(m), bool); k[rng.choice(len(m), m.sum(), replace=False)] = False
            rnd.append(100 * (nn(D(k))[1] != lab).mean())
        net = 100 * G[:, m].sum() / G.sum()
        out.append(dict(level=v, n=int(m.sum()), feature_share=fs, margin_share=share, margin_share_mean=share2, net_share=net, per_feature=float(pos[:, m].sum() / m.sum() / len(Q)),
                        ratio=share / fs, deleted=dele, random=float(np.mean(rnd)), random_sd=float(np.std(rnd, ddof=1)), only=only))
        print(name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in out[-1].items()}, flush=True)
    return out
topk = {}
rng = np.random.default_rng(1); order = np.argsort(-G, 1)
for k in (1, 5, 10, 20, 50, 100, 200, 500):
    ch_t = ch_r = 0
    for i in range(len(Q)):
        for z, idx in enumerate((order[i, :k], rng.choice(G.shape[1], k, replace=False))):
            e = d[i] - ((R[:, idx] - Q[i, idx]) ** 2).sum(1); c_ = int(ry[e.argmin()] != lab[i])
            ch_t += c_ * (z == 0); ch_r += c_ * (z == 1)
    topk[k] = (100 * ch_t / len(Q), 100 * ch_r / len(Q))
print("topk", topk, "top-100 share", np.median(np.sort(pos, 1)[:, -100:].sum(1) / pos.sum(1)))
dump("explain_nn.json", dict(resolution=tab(B, R4, "B"), threshold=tab(h, T5, "h"), sensor=tab(ch, (0, 1), "ch"), n=len(Q), topk=topk, median_margin=float(np.median(mar))))
