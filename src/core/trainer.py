from contextlib import contextmanager
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.physics.jpac_basis_2spin0 import angles_to_uv
from src.core.losses import (
    AussieKernelLoss,
    AussieDeconvAutoDiffLoss,
    AussieAutoDiffLoss,
    void_positivity_loss,
)


class EMAWeights:
    """
    Maintains an Exponential Moving Average (Polyak average) of model parameters
    across minibatch updates to suppress stochastic SGD jitter in extracted moments.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.enabled = 0.0 < self.decay < 1.0
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        if not self.enabled:
            return
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def reset_from(self, model: nn.Module):
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    def copy_to(self, model: nn.Module):
        if self.enabled:
            model.load_state_dict(self.shadow)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        if not self.enabled:
            yield
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def compute_adaptive_batch_and_ema(
    n_train: int,
    requested_batch_size: int,
    total_epochs: int,
    requested_ema_decay: float = 0.995,
    min_steps_per_epoch: int = 64,
    min_batch_size: int = 1024,
):
    """
    Sample-size-adaptive minibatch and Polyak EMA scaling:
      - Guarantees at least `min_steps_per_epoch` gradient updates per epoch on low-statistics
        datasets (e.g. 50k-200k events) even when large default/CLI batch sizes (16k-32k) are passed.
      - Scales EMA decay so the averaging window (~1/(1-d) steps) never exceeds ~1/6 of total steps.
    """
    n_tr = max(int(n_train), 1)
    req_bs = max(int(requested_batch_size), 64)
    adaptive_cap = max(int(min_batch_size), n_tr // max(int(min_steps_per_epoch), 1))
    eff_bs = min(req_bs, adaptive_cap)
    steps_per_epoch = max(1, math.ceil(n_tr / eff_bs))
    total_steps = max(1, int(total_epochs) * steps_per_epoch)
    if float(requested_ema_decay) <= 0.0:
        eff_ema = 0.0
    else:
        max_safe_ema = 1.0 - (6.0 / max(float(total_steps), 30.0))
        multi_epoch_ema = min(1.0 - (1.0 / max(2.0 * float(steps_per_epoch), 10.0)), 0.9978)
        target_ema = max(float(requested_ema_decay), multi_epoch_ema)
        eff_ema = min(target_ema, max(0.85, max_safe_ema))
    return eff_bs, eff_ema


def build_warmup_cosine_scheduler(optimizer, total_epochs, warmup_frac=0.1, min_lr_ratio=0.02):
    warmup_epochs = max(1, int(round(total_epochs * warmup_frac)))

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def compute_bregman_step1_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor, loss_type: str = "bce"):
    """
    Unified Bregman-Riesz Empirical Risk for Step-1 Density-Ratio Learning
    (Hines & Miles 2025, arXiv:2510.16127v1, Table 1 & Eq. 6):
      - `bce` (Negative Binomial generator F(t) = t log t - (1+t) log(1+t), F''(t) = 1/[t(1+t)]):
        reciprocally symmetric, variance-optimal across wide density-ratio ranges.
      - `riesz_ls` (Least-Squares Riesz generator F(t) = t^2, F''(t) = 2, domain R):
        R_LS(R) = E_sim[R(x)^2] - 2 E_{data,w}[R(x)]. Because -2 w_i R(x_i) >= 0 whenever
        w_i < 0 and R(x_i) >= 0, this risk is STRICTLY BOUNDED BELOW for signed/negative sWeights!
      - `kl` (Kullback-Leibler / KLIEP generator F(t) = t log t - t, F''(t) = 1/t):
        R_KL(R) = E_sim[R(x) - 1] - E_{data,w}[log R(x)].
    """
    mode = str(loss_type).lower()
    if mode == "riesz_ls":
        lc = torch.clamp(logits, min=-12.0, max=9.0)
        r = torch.exp(lc)
        # Under 50/50 class-balanced weights w (mean(w_sim)=0.5, mean(w_real)=0.5):
        # E_Q[2 w * (0.5 R^2 I_{y=0} - R I_{y=1})] = 0.5 E_sim[R^2] - E_data[R] = 0.5 R_LS(R)
        per_ev = 2.0 * torch.where(y < 0.5, 0.5 * r.square(), -r)
        return torch.mean(w * per_ev)
    if mode == "kl":
        lc = torch.clamp(logits, min=-12.0, max=9.0)
        r = torch.exp(lc)
        per_ev = 2.0 * torch.where(y < 0.5, r - 1.0, -lc)
        return torch.mean(w * per_ev)
    return torch.mean(w * F.binary_cross_entropy_with_logits(logits, y, reduction="none"))


class Step1Trainer:
    def __init__(self, model, optimizer, device, total_epochs=40, ema_decay=0.995, loss_type="bce"):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.loss_type = str(loss_type).lower()
        self.scheduler = build_warmup_cosine_scheduler(
            optimizer, total_epochs=max(total_epochs, 1), warmup_frac=0.1, min_lr_ratio=0.05
        )
        self.ema = EMAWeights(model, decay=ema_decay)

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0

        for batch in dataloader:
            x, y, w = [b.to(self.device, non_blocking=True) for b in batch]
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            data_loss = compute_bregman_step1_loss(logits, y, w, loss_type=self.loss_type)
            reg_loss = (
                self.model.regularization_loss(x[:, : self.model.num_dependents])
                if hasattr(self.model, "regularization_loss")
                else 0.0
            )
            loss = data_loss + reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            self.ema.update(self.model)
            total_loss += float(data_loss.item())

        self.scheduler.step()
        return total_loss / max(len(dataloader), 1)

    @torch.no_grad()
    def evaluate(self, val_loader):
        """
        Memory-safe Step-1 evaluation (caps diagnostic quantile buffer at 512k events so
        100M+ event runs never exceed ~15 MB VRAM or PyTorch's 2^24 quantile() limit).
        """
        self.model.eval()
        total_loss = 0.0
        logits_sim_list, logits_real_list = [], []
        w_sim_list, w_real_list = [], []
        n_sim_acc, n_real_acc = 0, 0
        max_diag_events = 512_000

        with self.ema.average_parameters(self.model):
            for batch in val_loader:
                x, y, w = [b.to(self.device, non_blocking=True) for b in batch]
                logits = self.model(x)
                loss = compute_bregman_step1_loss(logits, y, w, loss_type=self.loss_type)
                total_loss += float(loss.item())

                sim_mask = y.squeeze(-1) < 0.5
                if n_sim_acc < max_diag_events and torch.any(sim_mask):
                    ls = logits[sim_mask].squeeze(-1)
                    ws = w[sim_mask].squeeze(-1)
                    keep_s = min(ls.numel(), max_diag_events - n_sim_acc)
                    logits_sim_list.append(ls[:keep_s].cpu())
                    w_sim_list.append(ws[:keep_s].cpu())
                    n_sim_acc += keep_s
                if n_real_acc < max_diag_events and torch.any(~sim_mask):
                    lr_t = logits[~sim_mask].squeeze(-1)
                    wr_t = w[~sim_mask].squeeze(-1)
                    keep_r = min(lr_t.numel(), max_diag_events - n_real_acc)
                    logits_real_list.append(lr_t[:keep_r].cpu())
                    w_real_list.append(wr_t[:keep_r].cpu())
                    n_real_acc += keep_r

        val_loss = total_loss / max(len(val_loader), 1)

        closure_chi2 = 0.0
        if logits_sim_list and logits_real_list:
            l_sim = torch.cat(logits_sim_list)
            l_real = torch.cat(logits_real_list)
            w_sim = torch.cat(w_sim_list)
            w_real = torch.cat(w_real_list)
            r_sim = torch.exp(torch.clamp(l_sim, min=-15.0, max=15.0))
            w_unfold = w_sim * r_sim
            wr_sum = float(w_real.sum().item())
            wu_sum = float(w_unfold.sum().item())
            if wr_sum > 0.0 and wu_sum > 1e-8:
                w_unfold = w_unfold * (wr_sum / wu_sum)

                lo = float(torch.quantile(l_real, 0.01).item())
                hi = float(torch.quantile(l_real, 0.99).item())
                if hi > lo:
                    num_bins = 25
                    edges = torch.linspace(lo, hi, num_bins + 1)
                    idx_r = torch.bucketize(l_real, edges) - 1
                    idx_s = torch.bucketize(l_sim, edges) - 1
                    chi2_sum, valid_b = 0.0, 0
                    for b in range(num_bins):
                        mr = idx_r == b
                        ms = idx_s == b
                        y_r = float(w_real[mr].sum().item())
                        y_s = float(w_unfold[ms].sum().item())
                        var_tot = float((w_real[mr].square().sum() + w_unfold[ms].square().sum()).item())
                        if abs(y_r) > 5.0 and var_tot > 0.0:
                            chi2_sum += ((y_r - y_s) ** 2) / var_tot
                            valid_b += 1
                    closure_chi2 = chi2_sum / max(valid_b, 1)

        return val_loss, closure_chi2

    def train_residual_stages(self, train_loader, val_loader, args):
        """
        Trains K sequential, shrinkage-damped C^infinity differentiable residual stages
        (Soft Oblivious Decision Trees or Harmonic Bottleneck MLPs) on top of the frozen
        base DNN logits. By default, all `num_stages` requested stages are enforced (since
        Step 2 filters out orthogonal high-frequency leaf variance while retaining L <= L_max
        harmonic bias reductions); pass `--gate_residual_stages` for opt-in validation pruning.

        100M-Event Memory-Safe Design:
          - Never caches the 104-column `z_harm` feature matrix in RAM (saves >80 GB at 100M events!);
            instead computes `harmonic_extractor` on-the-fly on GPU per minibatch (~6 MB VRAM).
          - Caches scalar 1-column `prev_logits` only when `n_tr <= 25,000,000` (<=100 MB RAM),
            and falls back to zero-buffer streaming evaluation for >25M-100M+ event runs!
        """
        num_stages = int(getattr(args, "residual_stages", 0))
        if num_stages <= 0:
            return

        res_epochs = int(getattr(args, "residual_epochs", 12))
        res_lr = float(getattr(args, "residual_lr", 3e-3))
        res_reg = float(getattr(args, "residual_reg_lambda", 1e-3))
        res_type = getattr(args, "residual_type", "soft_trees")
        gate_stages = bool(getattr(args, "gate_residual_stages", False))

        self.model.eval()
        base_params = (
            self.model.base_parameters()
            if hasattr(self.model, "base_parameters")
            else list(self.model.network.parameters())
        )
        for p in base_params:
            p.requires_grad_(False)

        self.model.ensure_harmonic_extractor(self.device)
        nd = self.model.num_dependents

        with torch.no_grad():
            base_val_sum, base_val_n = 0.0, 0
            for batch in val_loader:
                x, y, w = [b.to(self.device, non_blocking=True) for b in batch]
                b_sz = int(x.size(0))
                base_val_sum += b_sz * float(
                    compute_bregman_step1_loss(self.model(x), y, w, loss_type=self.loss_type).item()
                )
                base_val_n += b_sz
            best_val_loss = base_val_sum / max(base_val_n, 1)

        mode_label = "Zero-Detriment Val Gate" if gate_stages else f"Enforced {num_stages} Stages"
        print(
            f">>> Training {num_stages} Differentiable Residual Stages "
            f"({res_type}, {mode_label} | Baseline Val: {best_val_loss:.5f})..."
        )

        n_tr = len(train_loader.indices)
        n_va = len(val_loader.indices)
        bs = train_loader.batch_size
        min_val_gain = max(1e-5, 0.25 / max(float(n_va), 1000.0))
        use_scalar_cache = n_tr <= 25_000_000

        def _extract_z_on_gpu(xb: torch.Tensor) -> torch.Tensor:
            deps = xb[:, :nd]
            u_hat, v_hat = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.model.use_circular_pol else None
            return self.model.harmonic_extractor(deps, u_hat, v_hat, helicity=hel)

        def _compute_base_l_on_gpu(xb: torch.Tensor) -> torch.Tensor:
            deps = xb[:, :nd]
            u_hat, v_hat = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.model.use_circular_pol else None
            if hasattr(self.model, "compute_base_logits"):
                return self.model.compute_base_logits(
                    deps, u_hat, v_hat, helicity=hel, apply_deconv=False, apply_cal=False
                )
            xi = self.model.build_manifold_features(deps, u_hat, v_hat, helicity=hel)
            return self.model.network(xi)

        prev_l_tr = None
        prev_l_va = None
        tr_order = train_loader.indices
        va_order = val_loader.indices
        if use_scalar_cache:
            prev_l_tr = torch.empty((n_tr, 1), dtype=torch.float32)
            with torch.no_grad():
                for s in range(0, n_tr, bs):
                    e = min(s + bs, n_tr)
                    xb, _, _ = train_loader.dataset.gather_batch(tr_order[s:e])
                    prev_l_tr[s:e] = _compute_base_l_on_gpu(xb.to(self.device)).cpu()
            prev_l_va = torch.empty((n_va, 1), dtype=torch.float32)
            with torch.no_grad():
                for s in range(0, n_va, bs):
                    e = min(s + bs, n_va)
                    xb, _, _ = val_loader.dataset.gather_batch(va_order[s:e])
                    prev_l_va[s:e] = _compute_base_l_on_gpu(xb.to(self.device)).cpu()

        for stage_idx in range(1, num_stages + 1):
            new_stage = self.model.create_residual_stage(stage_idx, args, self.device)
            self.model.residual_stages.append(new_stage)

            opt_res = torch.optim.AdamW(new_stage.parameters(), lr=res_lr, weight_decay=res_reg)
            sched_res = build_warmup_cosine_scheduler(
                opt_res, total_epochs=max(res_epochs, 1), warmup_frac=0.2, min_lr_ratio=0.05
            )
            ema_res = EMAWeights(new_stage, decay=0.985)

            best_stage_val = best_val_loss
            best_stage_state = None

            for _ in range(res_epochs):
                new_stage.train()
                if use_scalar_cache:
                    if n_tr <= 5_000_000:
                        perm = torch.randperm(n_tr)
                    else:
                        # Block-shuffled index stream to keep permutation buffer <= 4 MB
                        blk = 262_144
                        n_blks = math.ceil(n_tr / blk)
                        b_perm = torch.randperm(n_blks).tolist()
                        perm_chunks = []
                        for b_id in b_perm:
                            s0 = b_id * blk
                            e0 = min(s0 + blk, n_tr)
                            perm_chunks.append(s0 + torch.randperm(e0 - s0))
                        perm = torch.cat(perm_chunks, dim=0)

                    for s in range(0, n_tr, bs):
                        loc = perm[s : s + bs]
                        xb, yb, wb = train_loader.dataset.gather_batch(tr_order[loc])
                        xb = xb.to(self.device, non_blocking=True)
                        yb = yb.to(self.device, non_blocking=True)
                        wb = wb.to(self.device, non_blocking=True)
                        lb = prev_l_tr[loc].to(self.device, non_blocking=True)
                        with torch.no_grad():
                            zb = _extract_z_on_gpu(xb)

                        opt_res.zero_grad(set_to_none=True)
                        delta_l = self.model.residual_shrinkage * new_stage(zb)
                        if getattr(self.model, "has_negative_weights", False):
                            curr_logits = torch.clamp(lb + delta_l, min=-6.0, max=8.0)
                        else:
                            curr_logits = lb + delta_l
                        l2_leaf = (
                            res_reg * new_stage.leaf_values.square().mean()
                            if hasattr(new_stage, "leaf_values")
                            else 0.0
                        )
                        loss = compute_bregman_step1_loss(curr_logits, yb, wb, loss_type=self.loss_type) + l2_leaf
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(new_stage.parameters(), max_norm=3.0)
                        opt_res.step()
                        ema_res.update(new_stage)
                else:
                    # Out-of-core / >25M-100M+ streaming mode: O(batch_size) RAM & VRAM!
                    prev_stages = list(self.model.residual_stages[:-1])
                    for batch in train_loader:
                        xb, yb, wb = [b.to(self.device, non_blocking=True) for b in batch]
                        with torch.no_grad():
                            zb = _extract_z_on_gpu(xb)
                            lb = _compute_base_l_on_gpu(xb)
                            for ps in prev_stages:
                                lb = lb + self.model.residual_shrinkage * ps(zb)
                        opt_res.zero_grad(set_to_none=True)
                        delta_l = self.model.residual_shrinkage * new_stage(zb)
                        curr_logits = (
                            torch.clamp(lb + delta_l, min=-6.0, max=8.0)
                            if getattr(self.model, "has_negative_weights", False)
                            else (lb + delta_l)
                        )
                        l2_leaf = (
                            res_reg * new_stage.leaf_values.square().mean()
                            if hasattr(new_stage, "leaf_values")
                            else 0.0
                        )
                        loss = compute_bregman_step1_loss(curr_logits, yb, wb, loss_type=self.loss_type) + l2_leaf
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(new_stage.parameters(), max_norm=3.0)
                        opt_res.step()
                        ema_res.update(new_stage)

                sched_res.step()

                new_stage.eval()
                with torch.no_grad(), ema_res.average_parameters(new_stage):
                    v_tot, v_count = 0.0, 0
                    if use_scalar_cache:
                        for s in range(0, n_va, bs):
                            e = min(s + bs, n_va)
                            b_sz = e - s
                            xb, yb, wb = val_loader.dataset.gather_batch(va_order[s:e])
                            xb = xb.to(self.device, non_blocking=True)
                            yb = yb.to(self.device, non_blocking=True)
                            wb = wb.to(self.device, non_blocking=True)
                            lb = prev_l_va[s:e].to(self.device, non_blocking=True)
                            zb = _extract_z_on_gpu(xb)
                            delta_l = self.model.residual_shrinkage * new_stage(zb)
                            cl = (
                                torch.clamp(lb + delta_l, min=-6.0, max=8.0)
                                if getattr(self.model, "has_negative_weights", False)
                                else (lb + delta_l)
                            )
                            v_tot += b_sz * float(
                                compute_bregman_step1_loss(cl, yb, wb, loss_type=self.loss_type).item()
                            )
                            v_count += b_sz
                    else:
                        for batch in val_loader:
                            xb, yb, wb = [b.to(self.device, non_blocking=True) for b in batch]
                            b_sz = int(xb.size(0))
                            cl = self.model(xb)
                            v_tot += b_sz * float(
                                compute_bregman_step1_loss(cl, yb, wb, loss_type=self.loss_type).item()
                            )
                            v_count += b_sz
                    stage_val = v_tot / max(v_count, 1)

                if not gate_stages:
                    best_stage_val = stage_val
                    best_stage_state = {k: v.cpu().clone() for k, v in ema_res.shadow.items()}
                elif stage_val < best_stage_val - min_val_gain:
                    best_stage_val = stage_val
                    best_stage_state = {k: v.cpu().clone() for k, v in ema_res.shadow.items()}

            if best_stage_state is not None:
                new_stage.load_state_dict(best_stage_state)
                for p in new_stage.parameters():
                    p.requires_grad_(False)
                new_stage.eval()
                if use_scalar_cache:
                    with torch.no_grad():
                        for s in range(0, n_tr, bs):
                            e = min(s + bs, n_tr)
                            xb, _, _ = train_loader.dataset.gather_batch(tr_order[s:e])
                            zb = _extract_z_on_gpu(xb.to(self.device))
                            prev_l_tr[s:e] += (self.model.residual_shrinkage * new_stage(zb)).cpu()
                        for s in range(0, n_va, bs):
                            e = min(s + bs, n_va)
                            xb, _, _ = val_loader.dataset.gather_batch(va_order[s:e])
                            zb = _extract_z_on_gpu(xb.to(self.device))
                            prev_l_va[s:e] += (self.model.residual_shrinkage * new_stage(zb)).cpu()
                act_tag = "ACCEPTED" if gate_stages else "APPLIED"
                print(
                    f"    [BOOST] Stage {stage_idx}/{num_stages} {act_tag} | "
                    f"Val Risk: {best_val_loss:.5f} -> {best_stage_val:.5f}"
                )
                best_val_loss = best_stage_val
            else:
                del self.model.residual_stages[-1]
                print(
                    f"    [BOOST] Stage {stage_idx}/{num_stages} REJECTED (no val gain over "
                    f"{best_val_loss:.5f}) -> pruned for zero detriment."
                )
                break

        for p in self.model.parameters():
            p.requires_grad_(True)
        self.ema = EMAWeights(self.model, decay=self.ema.decay)


class Step2AussieTrainer:
    def __init__(
        self,
        classifier,
        unfolder,
        optimizer,
        device,
        loss_type="autodiff",
        kernel_scale=1.0,
        total_epochs=60,
        positivity_weight=0.05,
        ema_decay=0.995,
        has_truth_branches=False,
        mse_eval_space="reco",
    ):
        self.classifier = classifier
        self.unfolder = unfolder
        self.optimizer = optimizer
        self.device = device
        self.loss_type = loss_type.lower()
        self.has_truth_branches = bool(has_truth_branches)
        self.mse_eval_space = str(mse_eval_space).lower()
        self.kernel_scale = kernel_scale
        self.positivity_weight = float(positivity_weight)
        self.lambda_weight = None

        if self.loss_type == "autodiff" and self.has_truth_branches:
            print(
                "      [INFO] Generator truth branches detected (z_true != x_reco) -> "
                "activating full AUSSIE Deconvolving AutoDiff U-Statistic!"
            )
            self.effective_loss_type = "aussie_autodiff"
        elif self.loss_type in ("aussie_autodiff", "aussie_ntk"):
            self.effective_loss_type = "aussie_autodiff"
        elif self.loss_type == "spatial_autodiff":
            self.effective_loss_type = "autodiff"
        else:
            self.effective_loss_type = self.loss_type

        self.scheduler = build_warmup_cosine_scheduler(
            optimizer, total_epochs=max(total_epochs, 1), warmup_frac=0.1, min_lr_ratio=0.02
        )
        self.ema = EMAWeights(unfolder, decay=ema_decay)

        self.kernel_loss_fn = None
        self.aussie_ad_loss_fn = None
        self.legacy_ntk_fn = None

        if self.effective_loss_type in ("gaussian", "imq"):
            self.kernel_loss_fn = AussieKernelLoss(
                kernel_type=self.effective_loss_type, scale=kernel_scale, division_free=True
            )
        elif self.effective_loss_type == "aussie_autodiff":
            self.aussie_ad_loss_fn = AussieDeconvAutoDiffLoss(
                classifier_model=self.classifier,
                unfolder_model=self.unfolder,
                device=self.device,
            )
        elif self.effective_loss_type == "legacy_ntk":
            self.legacy_ntk_fn = AussieAutoDiffLoss(division_free=True)

    @staticmethod
    def _unpack_batch(batch, device):
        x_reco = batch[0].to(device, non_blocking=True)
        true_deps = batch[1].to(device, non_blocking=True)
        batch_bases = batch[2]
        weights = batch[3].to(device, non_blocking=True)
        z_true = batch[4].to(device, non_blocking=True) if len(batch) > 4 else x_reco
        r1_cached = (
            batch[5].to(device, non_blocking=True)
            if (len(batch) > 5 and batch[5] is not None)
            else None
        )
        return x_reco, true_deps, batch_bases, weights, z_true, r1_cached

    @torch.no_grad()
    def _ensure_dataset_r1_cache(self, dataloader):
        """
        Caches 1-column Step-1 ratio `cached_r1` when N_sim <= 25,000,000 (<= 100 MB RAM);
        for massive 25M-100M+ or out-of-core datasets, skips caching so Step 2 runs in
        strictly O(batch_size) RAM!
        """
        ds = getattr(dataloader, "dataset", None)
        if ds is None or getattr(ds, "cached_r1", None) is not None:
            return
        n = len(ds.X_reco)
        if n > 25_000_000:
            return
        self.classifier.eval()
        r1_buf = torch.empty((n, 1), dtype=torch.float32)
        cs = 32768
        for s in range(0, n, cs):
            e = min(s + cs, n)
            xb = ds.X_reco[s:e].to(self.device)
            r1_buf[s:e] = torch.clamp(torch.exp(self.classifier(xb)), max=1e4).cpu()
        ds.cached_r1 = r1_buf

    @staticmethod
    def _project_tangent_grads(g_deps, g_u, g_v, u_hat, v_hat):
        u_det = u_hat.detach()
        v_det = v_hat.detach()
        proj_u = g_u - torch.sum(g_u * u_det, dim=-1, keepdim=True) * u_det
        proj_v = g_v - torch.sum(g_v * v_det, dim=-1, keepdim=True) * v_det
        return torch.cat([g_deps, proj_u, proj_v], dim=-1)

    def _compute_riemannian_autodiff_batch(self, x_reco, weights, compute_grad_r2_graph=True):
        nd = self.unfolder.num_dependents
        use_circ = self.unfolder.use_circular_pol

        if getattr(self.classifier, "use_periodic_embedding", True):
            deps = x_reco[:, :nd].detach().requires_grad_(True)
            cos_th = x_reco[:, nd]
            phi = x_reco[:, nd + 1]
            pol_phi = x_reco[:, nd + 2]
            helicity = x_reco[:, nd + 3].detach() if use_circ else None

            u_raw, v_raw = angles_to_uv(cos_th, phi, pol_phi)
            u_hat = u_raw.detach().requires_grad_(True)
            v_hat = v_raw.detach().requires_grad_(True)

            if hasattr(self.classifier, "compute_base_logits") and len(getattr(self.classifier, "residual_stages", ())) > 0:
                logits_smooth = self.classifier.compute_base_logits(deps, u_hat, v_hat, helicity=helicity)
                with torch.no_grad():
                    logits_full = self.classifier.forward_manifold(
                        deps.detach(), u_hat.detach(), v_hat.detach(), helicity=helicity
                    )
                ratio_1 = torch.clamp(torch.exp(logits_full), max=1e4)
            else:
                logits_smooth = self.classifier.forward_manifold(deps, u_hat, v_hat, helicity=helicity)
                ratio_1 = torch.clamp(torch.exp(logits_smooth.detach()), max=1e4)

            g_deps_1, g_u_1, g_v_1 = torch.autograd.grad(
                outputs=logits_smooth.sum(),
                inputs=[deps, u_hat, v_hat],
                create_graph=False,
                retain_graph=False,
            )
            score_1 = self._project_tangent_grads(g_deps_1, g_u_1, g_v_1, u_hat, v_hat).detach()

            ratio_2, _ = self.unfolder.forward_manifold(deps, u_hat, v_hat, helicity=helicity)
            g_deps_2, g_u_2, g_v_2 = torch.autograd.grad(
                outputs=ratio_2.sum(),
                inputs=[deps, u_hat, v_hat],
                create_graph=compute_grad_r2_graph,
                retain_graph=compute_grad_r2_graph,
            )
            grad_r2 = self._project_tangent_grads(g_deps_2, g_u_2, g_v_2, u_hat, v_hat)
        else:
            x_req = x_reco.detach().requires_grad_(True)
            logits = self.classifier(x_req)
            ratio_1 = torch.clamp(torch.exp(logits.detach()), max=1e4)
            score_1 = torch.autograd.grad(
                outputs=logits.sum(), inputs=x_req, create_graph=False, retain_graph=False
            )[0].detach()
            ratio_2, _ = self.unfolder(x_req)
            grad_r2 = torch.autograd.grad(
                outputs=ratio_2.sum(),
                inputs=x_req,
                create_graph=compute_grad_r2_graph,
                retain_graph=compute_grad_r2_graph,
            )[0]
            deps = x_req[:, :nd]

        weighted_target = ratio_2 * score_1
        diff = grad_r2 - weighted_target
        loss_autodiff = torch.mean(weights * torch.sum(diff ** 2, dim=-1, keepdim=True))
        loss_mse = torch.mean(weights * (ratio_2 - ratio_1) ** 2)

        if self.lambda_weight is None:
            raw_lam = (loss_autodiff.detach() / (loss_mse.detach() + 1e-8)).item()
            self.lambda_weight = float(np.clip(raw_lam, 0.25, 25.0))
            print(f"      [INFO] Dynamic Lambda locked at: {self.lambda_weight:.2f}")

        loss = loss_autodiff + (self.lambda_weight * loss_mse)
        if compute_grad_r2_graph and self.positivity_weight > 0.0:
            loss = loss + self.positivity_weight * void_positivity_loss(self.unfolder, deps)

        return loss, loss_autodiff, loss_mse, score_1, grad_r2, ratio_1, ratio_2

    def train_epoch(self, dataloader, epoch_idx=None):
        if self.effective_loss_type == "aussie_autodiff":
            if not self.aussie_ad_loss_fn.is_fitted:
                self.aussie_ad_loss_fn.fit_whitening(dataloader)
            self._ensure_dataset_r1_cache(dataloader)
        elif self.effective_loss_type == "mse":
            self._ensure_dataset_r1_cache(dataloader)

        self.unfolder.train()
        self.classifier.eval()
        total_loss = 0.0
        n_steps = 0
        nd = self.unfolder.num_dependents

        for batch_idx, batch in enumerate(dataloader):
            x_reco, true_deps, batch_bases, weights, z_true, r1_cached = self._unpack_batch(
                batch, self.device
            )
            if self.effective_loss_type in ("aussie_autodiff", "gaussian", "imq") and x_reco.size(0) < 64:
                continue
            self.optimizer.zero_grad(set_to_none=True)

            if self.effective_loss_type == "autodiff":
                loss, loss_autodiff, loss_mse, score_1, grad_r2, _, ratio_2 = (
                    self._compute_riemannian_autodiff_batch(
                        x_reco, weights, compute_grad_r2_graph=True
                    )
                )

                if epoch_idx is not None and epoch_idx < 5 and batch_idx % 5 == 0:
                    s1_max = score_1.abs().max().item()
                    s2_max = grad_r2.abs().max().item()
                    r2_min = ratio_2.min().item()
                    r2_max = ratio_2.max().item()

                    print(
                        f"      [DEBUG] Ep {epoch_idx:02d} B {batch_idx:03d} | "
                        f"Tot: {loss.item():.2e} | "
                        f"AD: {loss_autodiff.item():.2e} | "
                        f"MSE: {loss_mse.item():.2e} | "
                        f"S1_Max: {s1_max:.2e} | "
                        f"gradR2_Max: {s2_max:.2e} | "
                        f"R2: [{r2_min:.2f}, {r2_max:.2f}]"
                    )

            elif self.effective_loss_type == "aussie_autodiff":
                if batch_bases:
                    dev_bases = {k: v.to(self.device) for k, v in batch_bases.items()}
                    ratio_2, _ = self.unfolder.forward_precomputed(true_deps, dev_bases)
                else:
                    ratio_2, _ = self.unfolder(z_true)

                loss_u, _, _, _, _ = self.aussie_ad_loss_fn(
                    x_reco, ratio_2, weights=weights, r1_cached=r1_cached
                )
                loss = loss_u
                if self.positivity_weight > 0.0:
                    loss = loss + self.positivity_weight * void_positivity_loss(
                        self.unfolder, z_true[:, :nd]
                    )

            elif self.effective_loss_type == "mse":
                if r1_cached is not None:
                    ratio_1 = r1_cached
                else:
                    with torch.no_grad():
                        logits = self.classifier(x_reco)
                        ratio_1 = torch.clamp(torch.exp(logits), max=1e4)
                eval_coords = z_true if self.mse_eval_space == "truth" else x_reco
                if batch_bases and (self.mse_eval_space == "truth" or not self.has_truth_branches):
                    dev_bases = {k: v.to(self.device) for k, v in batch_bases.items()}
                    deps_for_bases = true_deps if self.mse_eval_space == "truth" else x_reco[:, :nd]
                    ratio_2, _ = self.unfolder.forward_precomputed(deps_for_bases, dev_bases)
                else:
                    ratio_2, _ = self.unfolder(eval_coords)
                loss = torch.mean(weights * (ratio_2 - ratio_1) ** 2)
                if self.positivity_weight > 0.0:
                    loss = loss + self.positivity_weight * void_positivity_loss(
                        self.unfolder, eval_coords[:, :nd]
                    )

            elif self.effective_loss_type in ("gaussian", "imq"):
                with torch.no_grad():
                    logits = self.classifier(x_reco)
                if batch_bases:
                    dev_bases = {k: v.to(self.device) for k, v in batch_bases.items()}
                    ratio_2, _ = self.unfolder.forward_precomputed(true_deps, dev_bases)
                else:
                    ratio_2, _ = self.unfolder(z_true)

                u_r, v_r = angles_to_uv(x_reco[:, nd], x_reco[:, nd + 1], x_reco[:, nd + 2])
                xi_reco = self.classifier.build_manifold_features(
                    x_reco[:, :nd],
                    u_r,
                    v_r,
                    helicity=x_reco[:, nd + 3] if self.unfolder.use_circular_pol else None,
                )
                sub_m = 4096
                if x_reco.size(0) > sub_m:
                    n_blk = max(1, int(round(x_reco.size(0) / float(sub_m))))
                    losses_k = []
                    for k in range(n_blk):
                        s = (k * x_reco.size(0)) // n_blk
                        e = ((k + 1) * x_reco.size(0)) // n_blk
                        if e - s < 64:
                            continue
                        losses_k.append(
                            self.kernel_loss_fn(
                                logits[s:e],
                                ratio_2[s:e],
                                xi_reco[s:e],
                                weights=weights[s:e],
                            )
                        )
                    loss = torch.stack(losses_k).mean()
                else:
                    loss = self.kernel_loss_fn(logits, ratio_2, xi_reco, weights=weights)

                if self.positivity_weight > 0.0:
                    loss = loss + self.positivity_weight * void_positivity_loss(
                        self.unfolder, z_true[:, :nd]
                    )

            elif self.effective_loss_type == "legacy_ntk":
                logits = self.classifier(x_reco)
                ratio_2, _ = self.unfolder(z_true)
                loss = self.legacy_ntk_fn(self.classifier, logits, ratio_2, weights=weights)
                if self.positivity_weight > 0.0:
                    loss = loss + self.positivity_weight * void_positivity_loss(
                        self.unfolder, z_true[:, :nd]
                    )
            else:
                raise ValueError(f"Unsupported Step 2 loss type: {self.loss_type}")

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.unfolder.parameters(), max_norm=5.0)
            self.optimizer.step()
            self.ema.update(self.unfolder)
            total_loss += float(loss.item())
            n_steps += 1

        self.scheduler.step()
        return total_loss / max(n_steps, 1)

    def evaluate_validation(self, val_loader, return_s1s2_chi2=False):
        """
        O(1)-Memory Streaming Validation Evaluator (memory-safe to 100M+ events, ~12 KB VRAM):
          - Computes held-out validation loss, standardized KKT harmonic projection z-score,
            and per-sector S1-S2 accepted-support RMS without concatenating per-event tensors.
          - Computes mass-binned truth-free S1-S2 harmonic discrepancy `s1s2_chi2` across 16
            standardized primary-mass bins: strictly non-negative, valid under both acceptance
            holes and detector resolution smearing, and immediately sensitive to Step-2 trunk
            collapse or deconvergence!
        """
        self.unfolder.eval()
        self.classifier.eval()
        total_val_loss = 0.0
        n_batches = 0

        D_tot = self.unfolder.total_moment_nodes
        vmask = self.unfolder.preconditioner.valid_mask > 0.5
        D_act = int(vmask.sum().item())

        sum_p = torch.zeros(D_tot, device=self.device, dtype=torch.float64)
        sum_p2 = torch.zeros(D_tot, device=self.device, dtype=torch.float64)
        n_events = 0

        nd_eval = int(self.unfolder.num_dependents)
        if nd_eval >= 2:
            num_mbins = 12
            num_tbins = 4
            t_edges = torch.linspace(-1.60, 1.60, num_tbins + 1, device=self.device)
        else:
            num_mbins = 16
            num_tbins = 1
            t_edges = None
        num_cells = num_mbins * num_tbins
        m_edges = torch.linspace(-1.80, 1.80, num_mbins + 1, device=self.device)
        bin_sum_p = torch.zeros((num_cells, D_act), device=self.device, dtype=torch.float64)
        bin_w = torch.zeros((num_cells, 1), device=self.device, dtype=torch.float64)
        bin_r1_w = torch.zeros((num_cells, 1), device=self.device, dtype=torch.float64)
        val_pw_mse_sum = 0.0
        val_w_sum = 0.0

        if self.effective_loss_type in ("mse", "aussie_autodiff"):
            self._ensure_dataset_r1_cache(val_loader)

        with self.ema.average_parameters(self.unfolder):
            for batch in val_loader:
                x_reco, _, _, weights, z_true, r1_cached = self._unpack_batch(batch, self.device)

                if self.effective_loss_type == "autodiff":
                    with torch.enable_grad():
                        v_loss, _, _, _, _, ratio_1, ratio_2 = (
                            self._compute_riemannian_autodiff_batch(
                                x_reco, weights, compute_grad_r2_graph=False
                            )
                        )
                    total_val_loss += float(v_loss.item())
                    n_batches += 1
                elif self.effective_loss_type == "aussie_autodiff":
                    with torch.no_grad():
                        ratio_2, _ = self.unfolder(z_true)
                        if x_reco.size(0) >= 64:
                            v_loss_b, ratio_1, _, _, _ = self.aussie_ad_loss_fn(
                                x_reco, ratio_2.detach(), weights=weights, r1_cached=r1_cached
                            )
                            total_val_loss += float(v_loss_b.item())
                            n_batches += 1
                        else:
                            ratio_1 = (
                                r1_cached
                                if r1_cached is not None
                                else torch.clamp(torch.exp(self.classifier(x_reco)), max=1e4)
                            )
                else:
                    with torch.no_grad():
                        if r1_cached is not None:
                            ratio_1 = r1_cached
                        else:
                            logits = self.classifier(x_reco)
                            ratio_1 = torch.clamp(torch.exp(logits), max=1e4)
                        eval_coords = (
                            x_reco
                            if (self.effective_loss_type == "mse" and self.mse_eval_space == "reco")
                            else z_true
                        )
                        ratio_2, _ = self.unfolder(eval_coords)
                        total_val_loss += float(torch.mean(weights * (ratio_2 - ratio_1) ** 2).item())
                        n_batches += 1

                with torch.no_grad():
                    nd = self.unfolder.num_dependents
                    cos_th = x_reco[:, nd]
                    phi = x_reco[:, nd + 1]
                    pol_phi = x_reco[:, nd + 2]
                    hel = x_reco[:, nd + 3] if self.unfolder.use_circular_pol else None
                    bases = self.unfolder.basis_generator(
                        cos_th, phi, pol_phi, hel, self.unfolder.p_lin, self.unfolder.p_circ
                    )
                    dual_cols = [
                        bases["f0"] * torch.sqrt(torch.clamp(self.unfolder.n0, min=0.0)),
                        bases["f1"] * torch.sqrt(torch.clamp(self.unfolder.n1, min=0.0)),
                        bases["f2"] * torch.sqrt(torch.clamp(self.unfolder.n2, min=0.0)),
                    ]
                    if self.unfolder.use_circular_pol:
                        dual_cols.append(
                            bases["f3"] * torch.sqrt(torch.clamp(self.unfolder.n3, min=0.0))
                        )
                    e_hat = torch.cat(dual_cols, dim=1) * self.unfolder.preconditioner.valid_mask
                    diff_r = ratio_2.detach() - ratio_1.detach()
                    res = diff_r * weights
                    p_batch = (res * e_hat).double()

                    sum_p += p_batch.sum(dim=0)
                    sum_p2 += p_batch.square().sum(dim=0)
                    n_events += p_batch.size(0)

                    val_pw_mse_sum += float((weights * diff_r.square()).double().sum().item())
                    val_w_sum += float(weights.double().sum().item())

                    m_idx = torch.clamp(
                        torch.bucketize(x_reco[:, 0].contiguous(), m_edges) - 1, 0, num_mbins - 1
                    )
                    if t_edges is not None:
                        t_idx = torch.clamp(
                            torch.bucketize(x_reco[:, 1].contiguous(), t_edges) - 1, 0, num_tbins - 1
                        )
                        b_idx = m_idx * num_tbins + t_idx
                    else:
                        b_idx = m_idx
                    p_act = p_batch[:, vmask]
                    w_d = weights.double()
                    r1_w_d = (weights * ratio_1.detach()).double()
                    bin_sum_p.index_add_(0, b_idx, p_act)
                    bin_w.index_add_(0, b_idx, w_d)
                    bin_r1_w.index_add_(0, b_idx, r1_w_d)

        val_loss = total_val_loss / max(n_batches, 1)

        kkt_max_z = 0.0
        sector_keys = ("a0", "a1", "a2", "a3") if self.unfolder.use_circular_pol else ("a0", "a1", "a2")
        sector_rms = {k: 0.0 for k in sector_keys}
        s1s2_chi2 = 0.0
        if n_events > 1:
            n_f = float(n_events)
            mean_all = sum_p / n_f
            var_all = torch.clamp((sum_p2 - (sum_p.square() / n_f)) / max(n_f - 1.0, 1.0), min=0.0)
            sz = self.unfolder.num_moments_per_alpha

            for a_idx, a_key in enumerate(sector_keys):
                sl = slice(a_idx * sz, (a_idx + 1) * sz)
                sub_mask = vmask[sl]
                if torch.any(sub_mask):
                    sec_means = mean_all[sl][sub_mask]
                    sector_rms[a_key] = float(torch.sqrt(torch.mean(sec_means.square())).item())

            mean_valid = mean_all[vmask].abs()
            se_valid = torch.sqrt(var_all[vmask] / n_f)
            z_scores = mean_valid / torch.clamp(se_valid, min=1e-6)
            kkt_max_z = float(z_scores.max().item())

            occ = bin_w.squeeze(-1) > 10.0
            if torch.any(occ):
                # Normalize each kinematic cell by its local mean intensity floor so high-t
                # exponentially damped cells (e.g. t=0.75) carry equal moment-closure weight!
                cell_scale = torch.clamp(bin_r1_w[occ], min=0.25 * torch.clamp(bin_w[occ], min=1.0))
                bin_means = bin_sum_p[occ] / cell_scale
                binned_harm_mse = float(torch.mean(bin_means.square()).item())
            else:
                binned_harm_mse = float(torch.mean(mean_all[vmask].square()).item())

            if not self.has_truth_branches:
                pw_mse = val_pw_mse_sum / max(val_w_sum, 1.0)
                s1s2_chi2 = 0.5 * pw_mse + 5.0 * binned_harm_mse
            else:
                s1s2_chi2 = 10.0 * binned_harm_mse + 0.5 * max(float(val_loss), 0.0)

        if return_s1s2_chi2:
            return val_loss, kkt_max_z, sector_rms, s1s2_chi2
        return val_loss, kkt_max_z, sector_rms


class TrainingConvergenceTracker:
    """
    Multi-criteria convergence, best-checkpoint & deconvergence tracker:
      - `snapshot_from_start=True` (used in Step 2): locks onto the best `S1-S2` validation
        checkpoint starting immediately from Epoch 0, while keeping `min_epochs` strictly for
        delaying early-stopping termination!
      - `snapshot_from_start=False` (used in Step 1): waits until `min_epochs` before locking
        `best_state` so early noisy 5% BCE fluctuations cannot beat a converged classifier.
      - Provides `check_deconvergence` and `rollback_to_best` to immediately detect and revert
        Step-2 deconvergence spikes (marked by `S1-S2` chi2 jumps) and damp learning rates.
    """

    def __init__(
        self,
        patience=5,
        tol=1e-4,
        beta=0.85,
        min_epochs=12,
        moment_tol=None,
        kkt_z_tol=None,
        snapshot_from_start=False,
        moment_proj=None,
    ):
        self.patience = patience
        self.tol = tol
        self.beta = beta
        self.min_epochs = min_epochs
        self.moment_tol = moment_tol
        self.kkt_z_tol = kkt_z_tol
        self.snapshot_from_start = bool(snapshot_from_start)
        self.moment_proj = (
            np.asarray(moment_proj, dtype=np.float32) if moment_proj is not None else None
        )

        self.ema_loss = None
        self.initial_scale = None
        self.best_loss = float("inf")
        self.best_epoch = -1
        self.stabilized_count = 0
        self.best_state = None
        self.rel_change = float("inf")
        self.moment_max_delta = float("inf")
        self.moment_raw_max_delta = float("inf")
        self.kkt_max_z = float("inf")
        self._prev_moments = None
        self._step_count = 0

    def __call__(
        self,
        current_loss,
        model,
        val_loss=None,
        ema_helper=None,
        moment_snapshot=None,
        kkt_max_z=None,
        checkpoint_metric=None,
    ):
        self._step_count += 1
        monitored = (
            float(checkpoint_metric)
            if checkpoint_metric is not None
            else (float(val_loss) if val_loss is not None else float(current_loss))
        )
        ckpt_score = float(checkpoint_metric) if checkpoint_metric is not None else monitored

        if kkt_max_z is not None:
            self.kkt_max_z = float(kkt_max_z)

        if moment_snapshot is not None:
            snap = np.asarray(moment_snapshot, dtype=np.float32)
            if self._prev_moments is not None:
                diff = snap - self._prev_moments
                self.moment_raw_max_delta = float(np.max(np.abs(diff)))
                n_b = diff.shape[0]
                edge = n_b // 20 if n_b >= 20 else 0
                diff_in = diff[edge : n_b - edge] if edge > 0 else diff
                if self.moment_proj is not None and diff_in.shape[-1] == self.moment_proj.shape[1]:
                    obs_diff = np.abs(diff_in @ self.moment_proj.T)
                    self.moment_max_delta = float(np.percentile(obs_diff, 98.0))
                else:
                    self.moment_max_delta = float(np.max(np.abs(diff_in)))
            self._prev_moments = snap.copy()

        def _snapshot_weights():
            if ema_helper is not None and ema_helper.enabled:
                return {k: v.cpu().clone() for k, v in ema_helper.shadow.items()}
            return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        can_snapshot = self.snapshot_from_start or (self._step_count >= self.min_epochs)

        if self.ema_loss is None:
            self.ema_loss = monitored
            self.initial_scale = max(abs(monitored), 1e-2)
            self._latest_state = _snapshot_weights()
            if can_snapshot and math.isfinite(ckpt_score):
                self.best_loss = ckpt_score
                self.best_epoch = self._step_count - 1
                self.best_state = self._latest_state
            return False

        if math.isfinite(monitored):
            prev_ema = self.ema_loss
            self.ema_loss = self.beta * self.ema_loss + (1.0 - self.beta) * monitored
            denom = max(abs(prev_ema), 0.25 * self.initial_scale, 1e-3)
            self.rel_change = abs(self.ema_loss - prev_ema) / denom
        self._latest_state = _snapshot_weights()

        if can_snapshot and math.isfinite(ckpt_score) and ckpt_score <= self.best_loss:
            self.best_loss = ckpt_score
            self.best_epoch = self._step_count - 1
            self.best_state = self._latest_state

        if self.patience <= 0 or self._step_count < self.min_epochs:
            return False

        loss_stable = self.rel_change < self.tol
        moment_stable = (
            True
            if (self.moment_tol is None or moment_snapshot is None)
            else (self.moment_max_delta < self.moment_tol)
        )
        kkt_stable = (
            True
            if (self.kkt_z_tol is None or kkt_max_z is None)
            else (self.kkt_max_z < self.kkt_z_tol)
        )

        if loss_stable and moment_stable and kkt_stable:
            self.stabilized_count += 1
            if self.stabilized_count >= self.patience:
                return True
        else:
            self.stabilized_count = 0

        return False

    def check_deconvergence(
        self,
        checkpoint_metric: float,
        train_loss: float,
        factor: float = 3.5,
        abs_margin: float = 2.5e-4,
    ) -> bool:
        if not math.isfinite(checkpoint_metric) or not math.isfinite(train_loss):
            return True
        if self.best_state is None or not math.isfinite(self.best_loss):
            return False
        threshold = max(self.best_loss * float(factor), self.best_loss + float(abs_margin))
        return float(checkpoint_metric) > threshold

    def rollback_to_best(self, model, ema_helper=None, optimizer=None, lr_decay: float = 0.5):
        if self.best_state is None:
            return False
        dev_state = {
            k: v.to(next(model.parameters()).device) for k, v in self.best_state.items()
        }
        model.load_state_dict(dev_state)
        if ema_helper is not None:
            ema_helper.reset_from(model)
        if optimizer is not None:
            optimizer.state.clear()
            for pg in optimizer.param_groups:
                pg["lr"] = max(pg["lr"] * float(lr_decay), 1e-5)
        self.stabilized_count = 0
        return True

    def restore_weights(self, model):
        state = self.best_state if self.best_state is not None else getattr(self, "_latest_state", None)
        if state is not None:
            model.load_state_dict(state)
