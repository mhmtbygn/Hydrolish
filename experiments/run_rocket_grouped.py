"""MiniROCKET with the ridge penalty selected by inner grouped recording votes.
usage: run_rocket_grouped.py CHANNELS PROTOCOL [SEED]"""
from common import *
from hydrolish.rocket import MiniRocketRidge, inner_alpha_scores, pick_alpha
ch, p = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
a = archive(); y = a.state; X = 10 * np.log10(psd05(a)[:, :, [int(c) - 1 for c in ch]])
g = protocols.inner_groups(a, p); folds = []; t0 = time.time()
for name, tr, te in protocols.OUTER[p](a):
    score = inner_alpha_scores(X, y, g, tr, seed); al = pick_alpha(score)
    m = MiniRocketRidge(seed, al).fit(X[tr].reshape(-1, *X.shape[2:]), np.repeat(y[tr], 60))
    lab = m.predict(X[te].reshape(-1, *X.shape[2:])).reshape(len(te), 60)
    folds.append(dict(fold=name, test=te, labels=lab, alpha=al, inner=[[k, v] for k, v in score.items()], n_inner=len(tr)))
    print(name, "alpha", round(al, 4), list(score.values()), "/", len(tr), round(time.time() - t0), flush=True)
ok = sum(int((svm.vote(f["labels"])[0] == y[f["test"]]).sum()) for f in folds)
print("ROCKETG", ch, p, "seed", seed, ok, round(time.time() - t0), flush=True)
dump(f"rocketg_{ch}_{p}_s{seed}.json", dict(ch=ch, protocol=p, correct=ok, folds=folds))
