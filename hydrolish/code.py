"""Welch band levels, spectral slopes and ternary symbols."""
import numpy as np

RESOLUTIONS = (16, 32, 64, 128)
THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 4.0)


def welch_psd(w, fs=8000, nper=512):
    """One-sided Welch density of the last axis: periodic Hann, 50% overlap,
    constant detrending. The zero-frequency bin is removed."""
    w = np.asarray(w, dtype=np.float64)
    step = nper // 2
    n_seg = (w.shape[-1] - nper) // step + 1
    idx = np.arange(nper)[None] + step * np.arange(n_seg)[:, None]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nper) / nper)
    seg = w[..., idx]
    seg = (seg - seg.mean(-1, keepdims=True)) * win
    p = np.abs(np.fft.rfft(seg, axis=-1)) ** 2
    p = p.mean(-2) / (fs * (win ** 2).sum())
    p[..., 1:-1] *= 2
    return p[..., 1:]


def cut_windows(x, length=4000):
    """(rec, ch, n) -> (rec, win, ch, length), disjoint windows."""
    m = x.shape[-1] // length
    return np.moveaxis(x[..., : m * length].reshape(*x.shape[:-1], m, length), -2, -3)


def recording_psd(x, length=4000, nper=512):
    """(rec, ch, n) counts -> (rec, win, ch, bins), one recording at a time."""
    return np.stack([welch_psd(cut_windows(r[None].astype(np.float64), length)[0], nper=nper) for r in x])


def slopes(psd, bands):
    n = psd.shape[-1]
    lev = 10 * np.log10(psd.reshape(*psd.shape[:-1], bands, n // bands).mean(-1))
    return np.diff(lev, axis=-1)


def symbols(d, h):
    return (d >= -h).astype(np.int8) + (d >= h).astype(np.int8)


def features(psd, resolutions=RESOLUTIONS, thresholds=THRESHOLDS, use_symbols=True, use_slopes=False,
             channels=(0, 1)):
    """Feature matrix and one descriptor row (kind, B, h, channel, boundary) per column.
    psd: (..., 2, bins)."""
    cols, meta = [], []
    for B in resolutions:
        d = slopes(psd, B)
        if use_symbols:
            for h in thresholds:
                s = symbols(d, h)
                for c in channels:
                    cols.append(s[..., c, :].astype(np.float32))
                    meta += [("symbol", B, h, c, b) for b in range(B - 1)]
        if use_slopes:
            for c in channels:
                cols.append(d[..., c, :].astype(np.float32))
                meta += [("slope", B, np.nan, c, b) for b in range(B - 1)]
    return np.concatenate(cols, axis=-1), meta


def log_psd(psd, channels=(0, 1)):
    return np.concatenate([10 * np.log10(psd[..., c, :]) for c in channels], axis=-1).astype(np.float32)
