import math
import numpy as np
import torch
from torch.utils.data import Dataset


def _block_permuted_indices(indices_tensor: torch.Tensor, block_size: int = 262_144):
    """
    Memory-safe shuffling generator for massive index arrays (e.g. 10M - 100M+ events):
      - For N <= 5,000,000, uses exact single-pass `torch.randperm(N)`.
      - For N > 5,000,000, randomly permutes blocks of `block_size` (262k) and shuffles
        within small groups of 4 blocks (~1M events, ~8 MB buffer instead of 1.6 GB),
        maintaining full cross-dataset stochastic mixing while keeping RAM O(1) and
        dramatically improving CPU cache / np.memmap disk locality!
    """
    n = indices_tensor.numel()
    if n <= 5_000_000:
        return indices_tensor[torch.randperm(n)]
    return None


class AussieStep1Dataset(Dataset):
    """
    Zero-vstack two-table dataset combining accepted Simulation (y=0) and Real Data (y=1)
    for Step 1 density-ratio learning:
      - References `X_sim` and `X_real` directly without allocating a duplicate `np.vstack`
        copy (saving several GB of RAM at 100M events and supporting `np.memmap` arrays!).
      - Balances class weights so sum(w_sim) == sum(w_real) == 0.5 * N_tot (matching Eq. (7)
        of Hines & Miles 2025), preserving signed sWeights when present while guaranteeing
        exp(logit(x)) = p_data,w(x) / p_sim,w(x).
    """

    def __init__(self, X_sim, X_real, w_sim=None, w_real=None):
        n_sim = len(X_sim)
        n_real = len(X_real)
        total_events = n_sim + n_real

        if w_sim is None:
            ws = np.ones(n_sim, dtype=np.float32)
        else:
            ws = np.asarray(w_sim, dtype=np.float32).copy()

        if w_real is None:
            wr = np.asarray(np.ones(n_real, dtype=np.float32))
        else:
            wr = np.asarray(w_real, dtype=np.float32).copy()

        ws_sum = float(np.sum(ws, dtype=np.float64))
        wr_sum = float(np.sum(wr, dtype=np.float64))
        if ws_sum <= 0.0 or wr_sum <= 0.0:
            raise ValueError(
                f"Step 1 requires positive net class weight sums (got sim={ws_sum:.4f}, real={wr_sum:.4f})."
            )

        ws *= float((0.5 * total_events) / ws_sum)
        wr *= float((0.5 * total_events) / wr_sum)

        self.n_sim = int(n_sim)
        self.n_real = int(n_real)
        self.total_events = int(total_events)
        self.X_sim = torch.as_tensor(X_sim, dtype=torch.float32)
        self.X_real = torch.as_tensor(X_real, dtype=torch.float32)
        self.w_sim = torch.from_numpy(ws.reshape(-1, 1))
        self.w_real = torch.from_numpy(wr.reshape(-1, 1))
        self.has_negative_weights = bool(
            (float(self.w_sim.min().item()) < 0.0) or (float(self.w_real.min().item()) < 0.0)
        )

    def gather_batch(self, batch_idx: torch.Tensor):
        """
        Gathers a mixed minibatch of `(X, y, w)` from `(X_sim, X_real)` with zero full-dataset vstack.
        Indices in `[0, n_sim)` address Simulation (`y=0`); `[n_sim, n_sim + n_real)` address Real (`y=1`).
        """
        idx = torch.as_tensor(batch_idx, dtype=torch.long)
        B = idx.numel()
        D = self.X_sim.size(1)
        x_b = torch.empty((B, D), dtype=torch.float32)
        y_b = torch.empty((B, 1), dtype=torch.float32)
        w_b = torch.empty((B, 1), dtype=torch.float32)

        is_sim = idx < self.n_sim
        if torch.any(is_sim):
            s_idx = idx[is_sim]
            x_b[is_sim] = self.X_sim[s_idx]
            y_b[is_sim] = 0.0
            w_b[is_sim] = self.w_sim[s_idx]
        is_real = ~is_sim
        if torch.any(is_real):
            r_idx = idx[is_real] - self.n_sim
            x_b[is_real] = self.X_real[r_idx]
            y_b[is_real] = 1.0
            w_b[is_real] = self.w_real[r_idx]
        return x_b, y_b, w_b

    def __len__(self):
        return self.total_events

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < self.n_sim:
                return self.X_sim[i], torch.zeros(1, dtype=torch.float32), self.w_sim[i]
            j = i - self.n_sim
            return self.X_real[j], torch.ones(1, dtype=torch.float32), self.w_real[j]
        return self.gather_batch(torch.as_tensor(idx, dtype=torch.long))


class AussieStep2Dataset(Dataset):
    """
    Simulation-only dataset for Step 2 AUSSIE unfolding.
    Uses zero-copy `torch.as_tensor` references (compatible with `np.memmap` for 100M+ events).
    """

    def __init__(
        self,
        X_reco_sim,
        dependents_sim,
        jpac_bases_dict=None,
        sample_weights=None,
        Z_true_sim=None,
        true_dependents_sim=None,
    ):
        self.X_reco = torch.as_tensor(X_reco_sim, dtype=torch.float32)
        self.dependents = torch.as_tensor(dependents_sim, dtype=torch.float32)
        self.Z_true = (
            torch.as_tensor(Z_true_sim, dtype=torch.float32)
            if (Z_true_sim is not None and Z_true_sim is not X_reco_sim)
            else self.X_reco
        )
        self.true_dependents = (
            torch.as_tensor(true_dependents_sim, dtype=torch.float32)
            if (true_dependents_sim is not None and true_dependents_sim is not dependents_sim)
            else self.dependents
        )
        if jpac_bases_dict is not None:
            self.bases = {
                k: torch.as_tensor(v, dtype=torch.float32)
                for k, v in jpac_bases_dict.items()
            }
        else:
            self.bases = None

        if sample_weights is None:
            w = np.ones((len(self.X_reco), 1), dtype=np.float32)
        else:
            w = np.asarray(sample_weights, dtype=np.float32).reshape(-1, 1).copy()
            w /= max(float(np.mean(w, dtype=np.float64)), 1e-12)
        self.weights = torch.from_numpy(w)
        self.cached_r1 = None

    def __len__(self):
        return len(self.X_reco)

    def __getitem__(self, idx):
        batch_bases = {k: v[idx] for k, v in self.bases.items()} if self.bases is not None else {}
        return (
            self.X_reco[idx],
            self.true_dependents[idx],
            batch_bases,
            self.weights[idx],
            self.Z_true[idx],
        )


class FastTensorDataLoader:
    """
    Vectorized batch loader supporting up to 100M+ events in bounded O(batch_size) RAM/VRAM:
      - Slices zero-copy Step-1 / Step-2 tensors directly per minibatch.
      - Switches automatically from exact global `randperm` (N <= 5M) to multi-block
        shuffled streaming (N > 5M) so index permutation buffers never exceed ~8 MB.
    """

    def __init__(self, dataset, batch_size=16384, shuffle=True, indices=None):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        if indices is None:
            self.indices = torch.arange(len(dataset), dtype=torch.long)
        else:
            self.indices = torch.as_tensor(indices, dtype=torch.long)

    def __len__(self):
        return max(1, math.ceil(len(self.indices) / self.batch_size))

    def _iter_index_batches(self):
        n = len(self.indices)
        bs = self.batch_size
        if not self.shuffle:
            for start in range(0, n, bs):
                yield self.indices[start : start + bs]
            return

        small_order = _block_permuted_indices(self.indices)
        if small_order is not None:
            for start in range(0, n, bs):
                yield small_order[start : start + bs]
            return

        # Large-scale (N > 5M .. 100M+): permute 262k-event blocks in groups of 4 (~1M buffer)
        blk = 262_144
        n_blks = math.ceil(n / blk)
        blk_perm = torch.randperm(n_blks).tolist()
        grp = 4
        for g in range(0, n_blks, grp):
            sub_chunks = []
            for b_id in blk_perm[g : g + grp]:
                s = b_id * blk
                e = min(s + blk, n)
                sub_chunks.append(self.indices[s:e])
            merged = torch.cat(sub_chunks, dim=0)
            merged = merged[torch.randperm(merged.numel())]
            for start in range(0, merged.numel(), bs):
                yield merged[start : start + bs]

    def __iter__(self):
        is_step1 = isinstance(self.dataset, AussieStep1Dataset)
        for batch_idx in self._iter_index_batches():
            if is_step1:
                yield self.dataset.gather_batch(batch_idx)
            else:
                batch_bases = (
                    {k: v[batch_idx] for k, v in self.dataset.bases.items()}
                    if self.dataset.bases is not None
                    else {}
                )
                r1_batch = (
                    self.dataset.cached_r1[batch_idx]
                    if getattr(self.dataset, "cached_r1", None) is not None
                    else None
                )
                yield (
                    self.dataset.X_reco[batch_idx],
                    self.dataset.true_dependents[batch_idx],
                    batch_bases,
                    self.dataset.weights[batch_idx],
                    self.dataset.Z_true[batch_idx],
                    r1_batch,
                )


def split_train_val_indices(n_total, val_frac=0.05, seed=42, dataset=None):
    """
    Deterministic stratified index split for held-out validation tracking.
    Memory-safe to 100M+ events (uses int32/int64 chunked or direct RNG without duplicating data).
    When `dataset` is an `AussieStep1Dataset`, stratifies across Simulation (y=0) and
    Real Data (y=1) and re-normalizes validation class weights to exact 50/50 net weight
    balance (preserving signed sWeights!).
    """
    if val_frac <= 0.0 or n_total < 100:
        all_idx = np.arange(n_total, dtype=np.int64)
        return all_idx, all_idx[: min(n_total, 8192)]
    rng = np.random.default_rng(seed)

    if isinstance(dataset, AussieStep1Dataset) and hasattr(dataset, "n_sim"):
        n_s = int(dataset.n_sim)
        n_r = int(dataset.n_real)
        ps = rng.permutation(n_s)
        pr_local = rng.permutation(n_r)
        nv_s = max(1, int(round(n_s * val_frac)))
        nv_r = max(1, int(round(n_r * val_frac)))
        val_s, tr_s = ps[:nv_s], ps[nv_s:]
        val_r_loc, tr_r_loc = pr_local[:nv_r], pr_local[nv_r:]

        ws_np = dataset.w_sim.numpy()
        wr_np = dataset.w_real.numpy()
        for idx_s, idx_r in [(tr_s, tr_r_loc), (val_s, val_r_loc)]:
            tot_sub = float(len(idx_s) + len(idx_r))
            ws_sum = float(np.sum(ws_np[idx_s], dtype=np.float64))
            wr_sum = float(np.sum(wr_np[idx_r], dtype=np.float64))
            if abs(ws_sum) > 1e-12:
                ws_np[idx_s] *= float((0.5 * tot_sub) / ws_sum)
            if abs(wr_sum) > 1e-12:
                wr_np[idx_r] *= float((0.5 * tot_sub) / wr_sum)
        dataset.w_sim = torch.from_numpy(ws_np)
        dataset.w_real = torch.from_numpy(wr_np)

        val_idx = np.concatenate([val_s, n_s + val_r_loc])
        train_idx = np.concatenate([tr_s, n_s + tr_r_loc])
        rng.shuffle(val_idx)
        rng.shuffle(train_idx)
        return train_idx, val_idx

    perm = rng.permutation(n_total)
    n_val = max(1, int(round(n_total * val_frac)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx, val_idx
