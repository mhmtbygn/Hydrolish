"""Single-thread timing per 30-s pair on an idle machine. 5 warm-up + 50 timed repeats."""
from common import *
import pickle, tempfile, platform
from hydrolish.rocket import MiniRocketRidge
a = archive(); P = psd05(a); y = a.state; x = a.x; out = {}
tr = np.flatnonzero(a.condition != data.CONDITIONS[0]); q = np.flatnonzero(a.condition == data.CONDITIONS[0])
def T(name, f, n=50, w=5):
    t = []
    for i in range(n + w):
        s = time.perf_counter(); f(i); t.append(1e3 * (time.perf_counter() - s))
    out[name] = [float(np.mean(t[w:])), float(np.std(t[w:], ddof=1))]; print("%-46s %8.2f +- %.2f ms" % (name, *out[name]), flush=True)
r = lambda i: q[i % len(q)]
T("Welch spectra, 60 windows x 2 channels", lambda i: code.recording_psd(x[r(i)][None]))
from sklearn.svm import SVC
class M: pass
for rep in ("hyb_4_5", "slopes_1", "hyb_64_t1", "hyb_all_t1", "logpsd"):
    fe = lambda p: features(p, rep); X = fe(P); p = X.shape[-1]; F = X[tr].reshape(-1, p).astype(float); mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1; Z = (F - mu) / sd; Y = np.repeat(y[tr], 60)
    T(rep + ": encoding", lambda i: fe(P[r(i)]))
    for k, C in (("linear", .01), ("rbf", 1.0)):
        s = time.perf_counter(); m = SVC(kernel=k, C=C).fit(Z, Y); out[f"{rep}: {k} training (s)"] = time.perf_counter() - s
        nsv = len(m.support_); out[f"{rep}: {k} support vectors"] = nsv
        T(f"{rep}: {k} predict + vote (libsvm)", lambda i: svm.vote(m.predict((X[r(i)] - mu) / sd)[None]))
        if k == "linear":
            W, b = m.coef_.astype(np.float32), m.intercept_; a1 = np.array([u for u in range(5) for v in range(u + 1, 5)]); b1 = np.array([v for u in range(5) for v in range(u + 1, 5)])
            def lin(i):
                d = ((X[r(i)] - mu) / sd).astype(np.float32) @ W.T + b; V = np.zeros((60, 5), int)
                for j in range(10): V[np.arange(60), np.where(d[:, j] > 0, a1[j], b1[j])] += 1
                return svm.vote(V.argmax(1)[None])
            T(f"{rep}: linear predict + vote (weights)", lin)
            assert all((lin(i)[0] == svm.vote(m.predict((X[r(i)] - mu) / sd)[None])[0]).all() for i in range(10))
        f = tempfile.NamedTemporaryFile(delete=False); pickle.dump((m, mu, sd), f); f.close(); out[f"{rep}: {k} size (MB)"] = os.path.getsize(f.name) / 1e6
        if rep == "hyb_4_5": T(f"{rep}: {k} model load", lambda i: pickle.load(open(f.name, "rb")), 20)
L = 10 * np.log10(P); s = time.perf_counter(); m = MiniRocketRidge().fit(L[tr].reshape(-1, *L.shape[2:]), np.repeat(y[tr], 60)); out["MiniROCKET: training (s)"] = time.perf_counter() - s
T("MiniROCKET: log spectrum", lambda i: 10 * np.log10(P[r(i)]))
T("MiniROCKET: transform + ridge + vote", lambda i: svm.vote(m.predict(L[r(i)])[None]))
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
out["cpu"] = cpu; out["python"] = platform.python_version(); print({k: v for k, v in out.items() if not isinstance(v, list)}); dump("timing.json", out)
