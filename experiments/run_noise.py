"""White-noise stress test under condition holdout.
usage: run_noise.py MODEL CHANNELS MODE SNR[,SNR] NSEEDS [linear]   MODEL: hyb_4_5|slopes_1|...|rocket|rocketg ; MODE: query|matched
rocket: leave-one-window-out ridge penalty; rocketg: penalty selected on clean data by run_rocket_grouped.py.
linear: the same linear kernel (C = 0.01) in every fold instead of the setting selected on clean data.
Noise variance = variance of the clean 30-s channel / 10^(SNR/10), separately for
each channel and recording. Seed s, recording r: numpy default_rng([s, r]).
query: models fitted on clean windows. matched: noise of the same level on all
recordings, independent realisations, model and scaling refitted."""
from common import *
from hydrolish.rocket import MiniRocketRidge
model, ch, mode, snrs, ns = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")], int(sys.argv[5])
fixed = len(sys.argv) > 6 and sys.argv[6] == "linear"
a = archive(); P = psd05(a); y = a.state; chs = tuple(int(c) - 1 for c in ch)
var = a.x.astype(np.float64).var(-1)
folds = protocols.condition_holdout(a)
rocket = model.startswith("rocket")
if not rocket:
    cfg = [tuple(f["config"]) for f in json.load(open(os.path.join(RES, f"svm_{model}_{ch}.json")))["protocols"]["condition"]["folds"]]
    if fixed: cfg = [("linear", 0.01)] * len(cfg)
    fe = lambda p: features(p, model, chs)
else:
    cfg = [f["alpha"] for f in json.load(open(os.path.join(RES, f"rocketg_{ch}_condition_s42.json")))["folds"]] if model == "rocketg" else [None] * 6
    fe = lambda p: 10 * np.log10(p[:, :, list(chs)])


def noisy(snr, s):
    x = np.empty_like(P)
    for r in range(60):
        e = np.random.default_rng([s, r]).normal(size=(2, 240000)) * np.sqrt(var[r] / 10 ** (snr / 10))[:, None]
        x[r] = code.recording_psd((a.x[r].astype(np.float64) + e)[None])[0]
    return x


def evaluate(Xtr, qs):
    """Correct recordings over the six folds for each query set."""
    n = np.zeros(len(qs), int)
    for i, (_, tr, te) in enumerate(folds):
        if rocket:
            m = MiniRocketRidge(alpha=cfg[i]).fit(Xtr[tr].reshape(-1, *Xtr.shape[2:]), np.repeat(y[tr], 60))
            for j, q in enumerate(qs):
                n[j] += int((svm.vote(m.predict(q[te].reshape(-1, *q.shape[2:])).reshape(len(te), 60))[0] == y[te]).sum())
        else:
            Z = np.concatenate([Xtr[tr]] + [q[te] for q in qs])
            idx = np.arange(len(Z))
            lab = svm.fit_windows(Z, np.concatenate([y[tr]] + [y[te]] * len(qs)), idx[:len(tr)], idx[len(tr):], [cfg[i]])[cfg[i]]
            for j in range(len(qs)):
                n[j] += int((svm.vote(lab[j * len(te):(j + 1) * len(te)])[0] == y[te]).sum())
    return n.tolist()


res = {}
for snr in snrs:
    if mode == "query":
        res[snr] = evaluate(fe(P), [fe(noisy(snr, s)) for s in range(ns)])
    else:
        res[snr] = []
        for s in range(ns):
            X = fe(noisy(snr, s)); res[snr] += evaluate(X, [X])
    print("NOISE", model, ch, mode, snr, "linear" if fixed else "selected", f"{np.mean(res[snr]):.1f} +- {np.std(res[snr], ddof=1):.1f}", res[snr], flush=True)
dump(f"noise{'lin' if fixed else ''}_{model}_{ch}_{mode}_{'-'.join(map(str, snrs))}.json", res)
