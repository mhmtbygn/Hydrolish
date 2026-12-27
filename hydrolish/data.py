"""Reading and auditing the hydrophone recordings (Mendeley Data xw44wv2g88, version 2)."""
import os
import re
import zipfile
from dataclasses import dataclass

import numpy as np

FS = 8000
N_KEEP = 240_000
STATES = ["CC", "GL", "LC", "NL", "OL"]
CONDITIONS = ["0.18_N", "0.47_N", "ND_N", "ND_NN", "Transient_N", "Transient_NN"]
FLOW_OF = {"0.18_N": "0.18", "0.47_N": "0.47", "ND_N": "ND", "ND_NN": "ND",
           "Transient_N": "Transient", "Transient_NN": "Transient"}
LAYOUTS = ["BR", "LO"]
RAIL = (-32768, 32767)


@dataclass
class Archive:
    x: np.ndarray            # (60, 2, 240000) int16 instrument counts
    layout: np.ndarray
    condition: np.ndarray
    flow: np.ndarray
    state: np.ndarray        # integer class code, index into STATES
    names: list
    lengths: np.ndarray      # samples per channel before truncation
    full: list               # untruncated pairs


def parse_name(path):
    base = os.path.basename(path)
    if not base.lower().endswith(".raw"):
        return None
    s = base[:-4].replace("-", "_")
    m = re.match(r"(BR|LO)_(CC|GL|LC|NL|OL)_(.+?)_(NN|N)_(H1|H2|1|2)$", s, re.I)
    if not m:
        return None
    lay, st, cond, noise, ch = m.groups()
    c = cond.lower()
    if "0.18" in c:
        fl = "0.18"
    elif "0.47" in c:
        fl = "0.47"
    elif "tran" in c:
        fl = "Transient"
    elif "nd" in c:
        fl = "ND"
    else:
        return None
    return lay.upper(), st.upper(), f"{fl}_{noise.upper()}", 0 if ch[-1] == "1" else 1


def read_raw(buf):
    """Headerless signed 32-bit little-endian PCM whose low 16 bits are zero."""
    w = np.frombuffer(buf, dtype="<i4")
    if np.any(w & 0xFFFF):
        raise ValueError("low 16 bits are not zero")
    return (w >> 16).astype(np.int16)


def load(zip_path):
    pairs, unparsed = {}, []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if not n.lower().endswith(".raw"):
                continue
            key = parse_name(n)
            if key is None:
                unparsed.append(n)
                continue
            pairs.setdefault(key[:3], {})[key[3]] = read_raw(z.read(n))
    keys = sorted(pairs, key=lambda k: (k[0], CONDITIONS.index(k[2]), STATES.index(k[1])))
    x = np.stack([np.stack([pairs[k][c][:N_KEEP] for c in (0, 1)]) for k in keys])
    return Archive(
        x=x,
        layout=np.array([k[0] for k in keys]),
        condition=np.array([k[2] for k in keys]),
        flow=np.array([FLOW_OF[k[2]] for k in keys]),
        state=np.array([STATES.index(k[1]) for k in keys]),
        names=["_".join((k[0], k[1], k[2])) for k in keys],
        lengths=np.array([[len(pairs[k][c]) for c in (0, 1)] for k in keys]),
        full=[(pairs[k][0], pairs[k][1]) for k in keys],
    ), unparsed


def rail_counts(x):
    return ((x == RAIL[0]) | (x == RAIL[1])).sum(axis=-1)
