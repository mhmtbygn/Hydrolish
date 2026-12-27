"""MiniROCKET reference: 2 x 256 log-Welch input, default kernels, ridge classifier.

The ridge penalty is selected in one of two ways. "loo" is the efficient
leave-one-window-out rule of RidgeClassifierCV, in which windows of one recording
lie on both sides of the inner split. "grouped" repeats the inner split of the
support vector models: complete recordings of one group are left out, the
transform and all scaling are fitted again, and a penalty is scored by the
number of correct inner RECORDING votes.
"""
import warnings
import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket
from scipy.linalg import eigh
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from .svm import vote

ALPHAS = np.logspace(-3, 3, 10)


class MiniRocketRidge:
    def __init__(self, seed=42, alpha=None):
        """alpha None: leave-one-window-out selection; otherwise a fixed penalty."""
        self.t = MiniRocket(random_state=seed, n_jobs=1)
        self.alpha = alpha

    def _fit_transform(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd = np.where(self.sd == 0, 1, self.sd)
        F = np.asarray(self.t.fit_transform(((X - self.mu) / self.sd).astype(np.float32)))
        self.s = StandardScaler(with_mean=False).fit(F)
        return self.s.transform(F)

    def _transform(self, X):
        return self.s.transform(np.asarray(self.t.transform(((X - self.mu) / self.sd).astype(np.float32))))

    def fit(self, X, y):
        """X (windows, channels, bins) log spectra."""
        F = self._fit_transform(X)
        self.c = RidgeClassifierCV(alphas=ALPHAS) if self.alpha is None else RidgeClassifier(alpha=self.alpha)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.c.fit(F, y)
        return self

    def scores(self, X):
        return self.c.decision_function(self._transform(X))

    def predict(self, X):
        d = self.scores(X)
        return self.c.classes_[d.argmax(1)] if d.ndim == 2 else self.c.classes_[(d > 0).astype(int)]


def ridge_path(F, y, Q, alphas=ALPHAS):
    """Labels of Q for every penalty from one eigendecomposition of the centred Gram
    matrix; equal to RidgeClassifier(alpha).fit(F, y).predict(Q)."""
    cls = np.unique(y)
    Y = np.where(y[:, None] == cls[None], 1.0, -1.0)
    mu, ym = F.mean(0, dtype=np.float64), Y.mean(0)
    A, B = (F - mu).astype(np.float64), (Q - mu).astype(np.float64)
    w, U = eigh(A @ A.T)
    w = np.maximum(w, 0)
    UY, BU = U.T @ (Y - ym), (B @ A.T) @ U
    return {float(al): cls[(BU @ (UY / (w + al)[:, None]) + ym).argmax(1)] for al in alphas}


def inner_alpha_scores(X, y, groups, tr, seed=42):
    """X (rec, win, ch, bin). Correct inner recording votes for every penalty."""
    score = {float(al): 0 for al in ALPHAS}
    W = X.shape[1]
    for g in np.unique(groups[tr]):
        a, b = tr[groups[tr] != g], tr[groups[tr] == g]
        m = MiniRocketRidge(seed)
        F = m._fit_transform(X[a].reshape(-1, *X.shape[2:]))
        Q = m._transform(X[b].reshape(-1, *X.shape[2:]))
        for al, lab in ridge_path(F, np.repeat(y[a], W), Q).items():
            score[al] += int((vote(lab.reshape(len(b), W))[0] == y[b]).sum())
    return score


def pick_alpha(score):
    """Highest count; ties keep the strongest penalty."""
    best = max(score.values())
    return max(al for al in score if score[al] == best)
