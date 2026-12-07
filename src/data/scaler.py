import numpy as np


class Float32StandardScaler:
    """
    Chunked O(chunk_size)-memory standard scaler (zero mean, unit variance) locked to
    float32 so 100M+ event arrays never trigger multi-gigabyte float64 temporary copies,
    with signed-weight variance protection for sWeight / NLO-MC samples.
    """

    def __init__(self, chunk_size: int = 1_048_576):
        self.mean_ = None
        self.scale_ = None
        self.chunk_size = int(chunk_size)

    def fit(self, X, weights=None):
        X_arr = np.asarray(X)
        n = len(X_arr)
        d = X_arr.shape[1] if X_arr.ndim > 1 else 1
        cs = self.chunk_size

        if weights is None:
            sum_x = np.zeros(d, dtype=np.float64)
            for s in range(0, n, cs):
                xb = np.asarray(X_arr[s : s + cs], dtype=np.float64).reshape(-1, d)
                sum_x += xb.sum(axis=0)
            mean = sum_x / max(float(n), 1.0)

            sum_sq = np.zeros(d, dtype=np.float64)
            for s in range(0, n, cs):
                xb = np.asarray(X_arr[s : s + cs], dtype=np.float64).reshape(-1, d)
                diff = xb - mean[None, :]
                sum_sq += (diff * diff).sum(axis=0)
            var = np.maximum(sum_sq / max(float(n), 1.0), 1e-16)
        else:
            w_arr = np.asarray(weights)
            w_sum = 0.0
            sum_wx = np.zeros(d, dtype=np.float64)
            for s in range(0, n, cs):
                xb = np.asarray(X_arr[s : s + cs], dtype=np.float64).reshape(-1, d)
                wb = np.asarray(w_arr[s : s + cs], dtype=np.float64).reshape(-1, 1)
                sum_wx += (xb * wb).sum(axis=0)
                w_sum += float(wb.sum())

            if abs(w_sum) < 1e-12:
                raise ValueError(f"Total weight sum in Float32StandardScaler.fit is near zero ({w_sum}).")
            mean = sum_wx / w_sum

            sum_wsq = np.zeros(d, dtype=np.float64)
            for s in range(0, n, cs):
                xb = np.asarray(X_arr[s : s + cs], dtype=np.float64).reshape(-1, d)
                wb = np.asarray(w_arr[s : s + cs], dtype=np.float64).reshape(-1, 1)
                diff = xb - mean[None, :]
                sum_wsq += ((diff * diff) * wb).sum(axis=0)
            var = sum_wsq / w_sum
            # Fallback to unweighted variance if extreme negative-weight cancellation occurs
            if np.any(var <= 1e-12):
                uw_sq = np.zeros(d, dtype=np.float64)
                for s in range(0, n, cs):
                    xb = np.asarray(X_arr[s : s + cs], dtype=np.float64).reshape(-1, d)
                    diff = xb - mean[None, :]
                    uw_sq += (diff * diff).sum(axis=0)
                uw_var = np.maximum(uw_sq / max(float(n), 1.0), 1e-12)
                var = np.where(var > 1e-12, var, uw_var)

        std = np.sqrt(np.maximum(var, 1e-16)).astype(np.float32)
        self.mean_ = mean.astype(np.float32)
        self.scale_ = np.where(std > 1e-8, std, 1.0).astype(np.float32)
        return self

    def transform(self, X, out=None):
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform.")
        X_arr = np.asarray(X)
        n = len(X_arr)
        cs = self.chunk_size
        if out is None:
            out = np.empty(X_arr.shape, dtype=np.float32)
        for s in range(0, n, cs):
            e = min(s + cs, n)
            xb = np.asarray(X_arr[s:e], dtype=np.float32)
            out[s:e] = (xb - self.mean_) / self.scale_
        return out

    def fit_transform(self, X, weights=None, out=None):
        return self.fit(X, weights=weights).transform(X, out=out)

    def save(self, path):
        np.savez(path, mean=self.mean_, scale=self.scale_)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        scaler = cls()
        scaler.mean_ = data["mean"].astype(np.float32)
        scaler.scale_ = data["scale"].astype(np.float32)
        return scaler
