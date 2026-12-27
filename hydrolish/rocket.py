"""MiniROCKET reference: 2 x 256 log-Welch input, default kernels, ridge classifier."""
import warnings
import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler


class MiniRocketRidge:
    def __init__(self, seed=42):
        self.t = MiniRocket(random_state=seed, n_jobs=1)

    def fit(self, X, y):
        """X (windows, channels, bins) log spectra."""
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd = np.where(self.sd == 0, 1, self.sd)
        F = np.asarray(self.t.fit_transform(((X - self.mu) / self.sd).astype(np.float32)))
        self.s = StandardScaler(with_mean=False).fit(F)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.c = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(self.s.transform(F), y)
        return self

    def scores(self, X):
        F = np.asarray(self.t.transform(((X - self.mu) / self.sd).astype(np.float32)))
        return self.c.decision_function(self.s.transform(F))

    def predict(self, X):
        d = self.scores(X)
        return self.c.classes_[d.argmax(1)] if d.ndim == 2 else self.c.classes_[(d > 0).astype(int)]
