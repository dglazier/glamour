import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.physics.jpac_basis_2spin0 import angles_to_uv


class AussieKernelLoss(nn.Module):
    """
    AUSSIE Analytic Kernel U-Statistic Loss (Ore & Plehn 2026).
    Supports both the division-free quadratic stationarity residual (R_2(z) - R_1(x))
    and the MLC ratio residual (1 - R_2(z) / R_1(x)).
    """

    def __init__(self, kernel_type="imq", scale=1.0, division_free=True):
        super().__init__()
        self.kernel_type = kernel_type.lower()
        self.scale = scale
        self.division_free = division_free

    def forward(self, logits_x, r_z_unfolded, features_x, weights=None):
        N = logits_x.size(0)
        if N < 2:
            return torch.zeros((), device=logits_x.device, dtype=logits_x.dtype)

        r_theta = torch.clamp(torch.exp(logits_x.detach()), min=1e-6, max=1e4)
        if self.division_free:
            residual = r_z_unfolded - r_theta
        else:
            residual = 1.0 - (r_z_unfolded / r_theta)

        if weights is not None:
            residual = residual * weights

        dist_sq = torch.cdist(features_x, features_x, p=2.0).square()

        if self.kernel_type == "gaussian":
            K = torch.exp(-dist_sq / (2.0 * (self.scale ** 2)))
        elif self.kernel_type == "imq":
            c, d = 0.1, 0.9
            K = torch.pow(c + dist_sq, -d)
        else:
            raise ValueError(f"Unsupported kernel type: {self.kernel_type}")

        # U-statistic estimator: zero the diagonal to remove self-bias
        K = K - torch.diag_embed(torch.diagonal(K))

        res_flat = residual.view(-1)
        denom = float(N * (N - 1))
        loss = (res_flat @ K @ res_flat) / denom
        return loss


class AussieDeconvAutoDiffLoss(nn.Module):
    """
    Characteristic Multi-Scale Kinematic x ZCA-Whitened AutoDiff-Harmonic AUSSIE U-Statistic Loss.

    Solves the exact Fredholm deconvolution conditional-expectation equation
        E_{(z, x) ~ p_MC}[ R_2(z_true; Theta) - R_1(x_reco) | x_reco ] = 0
    without iterative OmniFold reweighting, without i=j double-smearing bias, and with
    STRICTLY ZERO kinematic nullspace across arbitrary continuous conditionals (m, t, ...):

        L_AUSSIE(Theta) = 1 / (B (B - 1)) sum_{i != j} r_i K_phys(x_i, x_j) r_j,
        K_phys(x_i, x_j) = K_kin(chi_reco,i, chi_reco,j) * (1 + psi_hat(x_i)^T psi_hat(x_j)),

    where:
      - `K_kin` is a strictly positive-definite (Bochner characteristic) multi-scale Gaussian + IMQ
        kernel on standardized reconstructed conditionals chi_reco = (m_reco, t_reco, ...),
        preventing any neural nullspace drift across steep exponential t-profiles or narrow resonances.
      - `psi_hat(x_reco)` ZCA-whitens the reconstructed JPAC dual harmonics e_act(Omega_reco)
        concatenated with the Step-1 AutoDiff Riemannian angular score nabla_{S^2 x S^1} L_1(x_reco)
        (with Tikhonov damping `ridge_reg` on near-null acceptance-hole singular directions to
        prevent semi-convergence noise amplification).
    """

    def __init__(
        self,
        classifier_model,
        unfolder_model,
        device,
        bw_fine=None,
        bw_broad=None,
        ridge_reg=None,
        sub_block_size=4096,
    ):
        super().__init__()
        self.classifier = classifier_model
        self.unfolder = unfolder_model
        self.device = device
        self.nd = unfolder_model.num_dependents
        self.use_circ = unfolder_model.use_circular_pol
        has_tr = bool(getattr(unfolder_model, "has_truth_branches", False))
        if bw_fine is None:
            bw_fine = 0.05 if self.nd == 1 else 0.09
        if bw_broad is None:
            bw_broad = 0.18 if self.nd == 1 else 0.28
        if ridge_reg is None:
            ridge_reg = 5e-3 if has_tr else 1.5e-3
        self.bw_fine = float(bw_fine)
        self.bw_broad = float(bw_broad)
        self.ridge_reg = float(ridge_reg)
        self.sub_block_size = int(sub_block_size)

        valid_mask = unfolder_model.preconditioner.valid_mask > 0.5
        self.register_buffer("active_idx", torch.nonzero(valid_mask, as_tuple=False).squeeze(-1))

        self.W_zca = None
        self.is_fitted = False

    @staticmethod
    def _project_ang_tangent(g_u, g_v, u_hat, v_hat):
        u_det = u_hat.detach()
        v_det = v_hat.detach()
        proj_u = g_u - torch.sum(g_u * u_det, dim=-1, keepdim=True) * u_det
        proj_v = g_v - torch.sum(g_v * v_det, dim=-1, keepdim=True) * v_det
        return torch.cat([proj_u, proj_v], dim=-1)

    def compute_raw_features_and_r1(self, x_reco, r1_cached=None):
        """
        Computes reconstructed AutoDiff-Harmonic feature vector psi_omega(x_reco) in R^{D_act + 5}
        and Step-1 density ratio r_1_x.
        """
        self.classifier.eval()
        nd = self.nd
        use_circ = self.use_circ

        with torch.enable_grad():
            if getattr(self.classifier, "use_periodic_embedding", True):
                deps = x_reco[:, :nd].detach()
                cos_th = x_reco[:, nd]
                phi = x_reco[:, nd + 1]
                pol_phi = x_reco[:, nd + 2]
                hel = x_reco[:, nd + 3].detach() if use_circ else None

                u_raw, v_raw = angles_to_uv(cos_th, phi, pol_phi)
                u_hat = u_raw.detach().requires_grad_(True)
                v_hat = v_raw.detach().requires_grad_(True)

                if hasattr(self.classifier, "compute_base_logits") and len(getattr(self.classifier, "residual_stages", ())) > 0:
                    logits_for_score = self.classifier.compute_base_logits(deps, u_hat, v_hat, helicity=hel)
                    logits = logits_for_score.detach()
                    if r1_cached is None:
                        with torch.no_grad():
                            logits = self.classifier.forward_manifold(deps, u_hat.detach(), v_hat.detach(), helicity=hel)
                else:
                    logits_for_score = self.classifier.forward_manifold(deps, u_hat, v_hat, helicity=hel)
                    logits = logits_for_score

                g_u, g_v = torch.autograd.grad(
                    outputs=logits_for_score.sum(),
                    inputs=[u_hat, v_hat],
                    create_graph=False,
                    retain_graph=False,
                )
                score_ang = self._project_ang_tangent(g_u, g_v, u_hat, v_hat).detach()
                u_det, v_det, hel_det = u_hat.detach(), v_hat.detach(), hel
            else:
                x_req = x_reco.detach().requires_grad_(True)
                logits = self.classifier(x_req)
                g_x = torch.autograd.grad(
                    outputs=logits.sum(), inputs=x_req, create_graph=False, retain_graph=False
                )[0].detach()
                score_ang = g_x[:, nd : nd + 3]
                u_det, v_det = angles_to_uv(x_reco[:, nd], x_reco[:, nd + 1], x_reco[:, nd + 2])
                hel_det = x_reco[:, nd + 3].detach() if use_circ else None

        with torch.no_grad():
            r_1_x = (
                r1_cached
                if r1_cached is not None
                else torch.clamp(torch.exp(logits.detach()), max=1e4)
            )
            bases = self.unfolder.basis_generator.forward_manifold(
                u_det,
                v_det,
                helicity=hel_det,
                p_gamma_lin=self.unfolder.p_lin,
                p_gamma_circ=self.unfolder.p_circ,
            )
            dual_cols = [
                bases["f0"] * torch.sqrt(torch.clamp(self.unfolder.n0, min=0.0)),
                bases["f1"] * torch.sqrt(torch.clamp(self.unfolder.n1, min=0.0)),
                bases["f2"] * torch.sqrt(torch.clamp(self.unfolder.n2, min=0.0)),
            ]
            if use_circ:
                dual_cols.append(bases["f3"] * torch.sqrt(torch.clamp(self.unfolder.n3, min=0.0)))
            e_act = torch.cat(dual_cols, dim=1)[:, self.active_idx]  # (B, D_act)
            psi_omega = torch.cat([e_act, score_ang], dim=1)

        return psi_omega, r_1_x

    def fit_whitening(self, dataloader):
        """
        One-time GPU pass over accepted MC batches (~0.4s) to ZCA-whiten the angular
        AutoDiff+Harmonic feature map with Tikhonov hole damping `ridge_reg`.
        """
        gram = None
        w_sum = 0.0
        for batch in dataloader:
            x_reco = batch[0].to(self.device)
            w = batch[3].to(self.device).view(-1, 1)
            psi_om, _ = self.compute_raw_features_and_r1(x_reco)
            psi_64 = psi_om.double()
            w_64 = w.double()
            w_psi = psi_64 * torch.sqrt(torch.clamp(w_64, min=0.0))
            if gram is None:
                P = psi_64.size(1)
                gram = torch.zeros((P, P), device=self.device, dtype=torch.float64)
            gram += w_psi.T @ w_psi
            w_sum += float(w_64.sum().item())

        gram /= max(w_sum, 1.0)
        col_rms = torch.sqrt(torch.clamp(torch.diagonal(gram), min=1e-12))
        inv_rms = 1.0 / col_rms
        gram_corr = gram * (inv_rms[:, None] * inv_rms[None, :])

        self.n_fitted_events = float(max(w_sum, 1.0))
        eff_ridge = max(self.ridge_reg, 25.0 / max(self.n_fitted_events, 50.0))

        evals, evecs = torch.linalg.eigh(gram_corr)
        keep = evals > 1e-4
        evals_k = evals[keep]
        evecs_k = evecs[:, keep]
        inv_sqrt = 1.0 / torch.sqrt(evals_k + eff_ridge)

        w_zca_64 = inv_rms[:, None] * (evecs_k * inv_sqrt[None, :])
        self.W_zca = w_zca_64.float()
        self.is_fitted = True

        eff_rank = float(torch.sum(evals_k / (evals_k + eff_ridge)).item())
        print(
            f"      [AUSSIE-AD] Characteristic Kernel + ZCA Angular AutoDiff Whitening fitted "
            f"(P_ang={P}, Active Rank={int(keep.sum().item())}, Eff DOF={eff_rank:.1f})"
        )

    def _block_u_stat(self, deps_b, psi_hat_b, res_b):
        B = deps_b.size(0)
        if B < 2:
            return torch.zeros((), device=deps_b.device, dtype=deps_b.dtype)

        n_ref = getattr(self, "n_fitted_events", float(B))
        bw_scale = max(1.0, (25000.0 / max(n_ref, 100.0)) ** 0.20)
        bw_f = self.bw_fine * bw_scale
        bw_b = self.bw_broad * bw_scale

        # Strictly positive-definite multi-scale Gaussian + IMQ kernel on reco kinematics
        dist_sq = torch.cdist(deps_b, deps_b, p=2.0).square()
        k_fine = torch.exp(-dist_sq / (2.0 * (bw_f ** 2)))
        k_broad = 1.0 / (1.0 + dist_sq / (2.0 * (bw_b ** 2)))
        k_kin = 0.65 * k_fine + 0.35 * k_broad

        k_ang = 1.0 + (psi_hat_b @ psi_hat_b.T)
        K = k_kin * k_ang
        K = K - torch.diag_embed(torch.diagonal(K))

        r_flat = res_b.view(-1)
        return (r_flat @ K @ r_flat) / float(B * (B - 1))

    def forward(self, x_reco, r_z_unfolded, weights=None, use_cross_batch_ema=False, r1_cached=None):
        """
        Evaluates the exact diagonal-zeroed U-statistic across balanced sub-blocks of size ~`sub_block_size`.
        """
        _ = use_cross_batch_ema
        if not self.is_fitted or self.W_zca is None:
            raise RuntimeError("Call fit_whitening(dataloader) before AussieDeconvAutoDiffLoss.")

        M = x_reco.size(0)
        psi_om, r_1_x = self.compute_raw_features_and_r1(x_reco, r1_cached=r1_cached)
        if M < 64:
            zero = (r_z_unfolded * 0.0).sum()
            return zero, r_1_x, zero.detach(), zero.detach(), M

        psi_hat = psi_om @ self.W_zca
        deps_reco = x_reco[:, : self.nd].detach()

        res = r_z_unfolded - r_1_x
        if weights is not None:
            res = res * weights

        sb = self.sub_block_size
        if M <= sb:
            loss_u = self._block_u_stat(deps_reco, psi_hat, res)
        else:
            n_blk = max(1, int(round(M / float(sb))))
            block_losses = []
            for k in range(n_blk):
                s = (k * M) // n_blk
                e = ((k + 1) * M) // n_blk
                if e - s < 64:
                    continue
                block_losses.append(
                    self._block_u_stat(deps_reco[s:e], psi_hat[s:e], res[s:e])
                )
            loss_u = torch.stack(block_losses).mean()

        return loss_u, r_1_x, loss_u.detach(), torch.zeros_like(loss_u.detach()), M


class AussieAutoDiffLoss(nn.Module):
    """
    Legacy full-network raw L1 parameter-gradient norm loss (kept for backward comparison).
    """

    def __init__(self, division_free=True):
        super().__init__()
        self.division_free = division_free

    def forward(self, classifier_model, logits_x, r_z_unfolded, weights=None):
        r_theta = torch.exp(torch.clamp(logits_x, min=-15.0, max=15.0))
        if self.division_free:
            per_ev = 0.5 * r_theta.square() - r_z_unfolded * r_theta
        else:
            per_ev = r_theta - r_z_unfolded * logits_x

        loss_reg = torch.mean(weights * per_ev) if weights is not None else per_ev.mean()

        cls_params = [p for p in classifier_model.parameters() if p.requires_grad]
        grads_theta = torch.autograd.grad(
            outputs=loss_reg,
            inputs=cls_params,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )

        loss_gradnorm = torch.zeros((), device=logits_x.device, dtype=logits_x.dtype)
        num_params = 0
        for g in grads_theta:
            if g is not None:
                loss_gradnorm = loss_gradnorm + g.abs().sum()
                num_params += g.numel()

        return (loss_gradnorm / max(num_params, 1)) * 1e3


def void_positivity_loss(unfolder_model, deps_batch, num_samples=2048):
    """
    Evaluates E_{Omega ~ Uniform(S^2 x S^1)} [ ReLU(-R_2(chi, Omega))^2 ]
    to suppress unphysical negative intensities inside acceptance holes
    without introducing void dilution.
    """
    B = min(int(num_samples), deps_batch.size(0))
    device = deps_batch.device
    dtype = deps_batch.dtype

    deps_sub = deps_batch[:B].detach()
    cos_u = torch.empty(B, device=device, dtype=dtype).uniform_(-1.0, 1.0)
    phi_u = torch.empty(B, device=device, dtype=dtype).uniform_(-math.pi, math.pi)
    pol_u = torch.empty(B, device=device, dtype=dtype).uniform_(-math.pi, math.pi)
    u_u, v_u = angles_to_uv(cos_u, phi_u, pol_u)

    hel_u = None
    if getattr(unfolder_model, "use_circular_pol", False):
        hel_u = torch.where(
            torch.rand(B, device=device) > 0.5,
            torch.ones(B, device=device, dtype=dtype),
            -torch.ones(B, device=device, dtype=dtype),
        )

    r2_unif, _ = unfolder_model.forward_manifold(deps_sub, u_u, v_u, helicity=hel_u)
    return torch.mean(F.relu(-r2_unif).square())


def bce_logits_loss(logits, labels, weights=None):
    """
    Standard binary cross-entropy using logits for numerical stability (Step 1).
    """
    loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weights, reduction="none")
    return loss.mean()
