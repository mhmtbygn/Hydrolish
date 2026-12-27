"""MiniROCKET under the grouped outer splits. usage: run_rocket.py CHANNELS PROTOCOL"""
from common import *
from hydrolish.rocket import MiniRocketRidge
ch, p = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
a = archive(); P = psd05(a); y = a.state
X = 10 * np.log10(P[:, :, [int(c) - 1 for c in ch]])
folds = []; t0 = time.time()
for name, tr, te in protocols.OUTER[p](a):
    m = MiniRocketRidge(seed).fit(X[tr].reshape(-1, *X.shape[2:]), np.repeat(y[tr], 60))
    lab = m.predict(X[te].reshape(-1, *X.shape[2:])).reshape(len(te), 60)
    folds.append(dict(fold=name, test=te, labels=lab, alpha=m.c.alpha_))
    print(name, time.time() - t0, flush=True)
ok = sum(int((svm.vote(f["labels"])[0] == y[f["test"]]).sum()) for f in folds)
print("ROCKET", ch, p, "seed", seed, ok, round(time.time() - t0))
dump(f"rocket_{ch}_{p}_s{seed}.json", dict(ch=ch, protocol=p, correct=ok, folds=folds))
