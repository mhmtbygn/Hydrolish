import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from types import SimpleNamespace
import numpy as np
from hydrolish import code, data, protocols, svm

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
R4, T5 = code.RESOLUTIONS, code.THRESHOLDS


def archive():
    z = np.load(os.path.join(RES, "archive.npz"))
    return SimpleNamespace(**{k: z[k] for k in z.files})


def psd05(a):
    f = os.path.join(RES, "psd05.npy")
    if not os.path.exists(f):
        np.save(f, code.recording_psd(a.x))
    return np.load(f)


REPS = {
    "logpsd": dict(),
    "slopes_1": dict(resolutions=(64,), use_symbols=False, use_slopes=True),
    "slopes_4": dict(use_symbols=False, use_slopes=True),
    "sym_1_1": dict(resolutions=(64,), thresholds=(0.5,)),
    "sym_4_1": dict(thresholds=(0.5,)),
    "sym_4_5": dict(),
    "hyb_4_5": dict(use_slopes=True),
}
GRIDS = {f"hyb_{r}_{t}": dict(resolutions=R, thresholds=T, use_slopes=True)
         for r, R in (("64", (64,)), ("1632", (16, 32)), ("all", R4))
         for t, T in (("t1", (0.5,)), ("t3", (0.5, 1.0, 2.0)), ("t5", T5))}


def features(psd, rep, channels=(0, 1)):
    if rep == "logpsd":
        return code.log_psd(psd, channels)
    return code.features(psd, channels=channels, **{**REPS, **GRIDS}[rep])[0]


def dump(name, obj):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
