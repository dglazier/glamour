import numpy as np


class Float32StandardScaler:
    """
    Lightweight standard scaler (zero mean, unit variance) locked to float32
    to prevent float64 memory spikes on large event matrices.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, weights=None):
        X = np.asarray(X, dtype=np.float32)
        if weights is None:
            self.mean_ = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
            std = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w_sum = np.sum(w)
            mean = np.sum(X.astype(np.float64) * w[:, None], axis=0) / w_sum
            var = np.sum(((X.astype(np.float64) - mean) ** 2) * w[:, None], axis=0) / w_sum
            self.mean_ = mean.astype(np.float32)
            std = np.sqrt(var).astype(np.float32)

        # Guard against zero-variance columns
        self.scale_ = np.where(std > 1e-8, std, 1.0).astype(np.float32)
        return self

    def transform(self, X):
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform.")
        X = np.asarray(X, dtype=np.float32)
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X, weights=None):
        return self.fit(X, weights=weights).transform(X)

    def save(self, path):
        np.savez(path, mean=self.mean_, scale=self.scale_)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        scaler = cls()
        scaler.mean_ = data["mean"].astype(np.float32)
        scaler.scale_ = data["scale"].astype(np.float32)
        return scaler
