import numpy as np
import torch
from torch.utils.data import Dataset


class AussieStep1Dataset(Dataset):
    """
    Combines accepted Simulation (y=0) and Real Data (y=1) for Step 1 classification.
    Balances class weights so sum(w_sim) == sum(w_real) and mean(w_all) == 1.0,
    guaranteeing exp(logit(x)) = p_data(x) / p_sim(x).
    """

    def __init__(self, X_sim, X_real, w_sim=None, w_real=None):
        n_sim = len(X_sim)
        n_real = len(X_real)
        total_events = n_sim + n_real

        if w_sim is None:
            w_sim = np.ones(n_sim, dtype=np.float32)
        else:
            w_sim = np.asarray(w_sim, dtype=np.float32).copy()

        if w_real is None:
            w_real = np.ones(n_real, dtype=np.float32)
        else:
            w_real = np.asarray(w_real, dtype=np.float32).copy()

        # Balance classes to equal total weight (0.5 each) and normalize overall mean to 1.0
        w_sim *= (0.5 * total_events) / np.sum(w_sim)
        w_real *= (0.5 * total_events) / np.sum(w_real)

        X_all = np.vstack([X_sim, X_real]).astype(np.float32)
        y_all = np.concatenate([
            np.zeros((n_sim, 1), dtype=np.float32),
            np.ones((n_real, 1), dtype=np.float32),
        ])
        w_all = np.concatenate([w_sim, w_real]).reshape(-1, 1).astype(np.float32)

        self.X = torch.from_numpy(X_all)
        self.y = torch.from_numpy(y_all)
        self.w = torch.from_numpy(w_all)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


class AussieStep2Dataset(Dataset):
    """
    Simulation-only dataset for Step 2 AUSSIE AutoDiff unfolding.
    Pairs scaled reco coordinates (for the frozen Step 1 classifier) with
    scaled conditional dependents and pre-computed JPAC bases (for JPAC2Spin0Net).
    """

    def __init__(self, X_reco_sim, dependents_sim, jpac_bases_dict, sample_weights=None):
        self.X_reco = torch.from_numpy(np.asarray(X_reco_sim, dtype=np.float32))
        self.dependents = torch.from_numpy(np.asarray(dependents_sim, dtype=np.float32))
        self.bases = {
            k: torch.from_numpy(np.asarray(v, dtype=np.float32))
            for k, v in jpac_bases_dict.items()
        }

        if sample_weights is None:
            w = np.ones((len(self.X_reco), 1), dtype=np.float32)
        else:
            w = np.asarray(sample_weights, dtype=np.float32).reshape(-1, 1).copy()
            w /= np.mean(w)
        self.weights = torch.from_numpy(w)

    def __len__(self):
        return len(self.X_reco)

    def __getitem__(self, idx):
        batch_bases = {k: v[idx] for k, v in self.bases.items()}
        return self.X_reco[idx], self.dependents[idx], batch_bases, self.weights[idx]
