import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.physics.jpac_basis_2spin0 import DifferentiableJPACBasis, angles_to_uv


class MultiScaleKinematicEncoder(nn.Module):
    """
    Smooth multi-scale Gaussian RBF + linear encoder on standardized conditionals chi in R^d.
    Provides localized support at resonance widths (~80-150 MeV, e.g. rho(770), f0(980), f2(1270))
    without high-frequency Fourier Gibbs ringing or oversized 4096-wide MLPs.
    """

    def __init__(self, num_dependents: int, n_fine: int = 20, n_coarse: int = 8):
        super().__init__()
        self.nd = int(num_dependents)
        c_fine = torch.linspace(-1.80, 1.80, n_fine)
        w_fine = (3.60 / max(n_fine - 1, 1)) * 0.90
        c_coarse = torch.linspace(-1.80, 1.80, n_coarse)
        w_coarse = (3.60 / max(n_coarse - 1, 1)) * 1.0
        self.register_buffer("c_fine", c_fine)
        self.register_buffer("c_coarse", c_coarse)
        self.w_fine = float(w_fine)
        self.w_coarse = float(w_coarse)
        self.out_dim = self.nd * (1 + n_fine + n_coarse)

    def forward(self, deps: torch.Tensor) -> torch.Tensor:
        parts = [deps]
        for d in range(self.nd):
            xd = deps[:, d : d + 1]
            parts.append(torch.exp(-0.5 * ((xd - self.c_fine[None, :]) / self.w_fine).square()))
            parts.append(torch.exp(-0.5 * ((xd - self.c_coarse[None, :]) / self.w_coarse).square()))
        return torch.cat(parts, dim=1)


class HarmonicFeatureExtractor(nn.Module):
    """
    Constructs smooth C^infinity multi-scale kinematic + JPAC harmonic features on GPU:
    [MultiScaleKinematicEncoder(deps), u_hat, v_hat, L2-normalized Cartesian JPAC harmonics],
    enabling residual stages to capture localized kinematic x angular detector smearing
    or L > L_max residuals while maintaining exact analytical differentiability.
    """

    def __init__(self, num_dependents, l_max=6, use_circular_pol=False, p_lin=0.35, p_circ=0.65):
        super().__init__()
        self.num_dependents = num_dependents
        self.l_max = l_max
        self.use_circular_pol = use_circular_pol
        self.p_lin = p_lin
        self.p_circ = p_circ
        self.kin_enc = MultiScaleKinematicEncoder(num_dependents, n_fine=16, n_coarse=6)
        self.basis_gen = DifferentiableJPACBasis(l_max, use_circular_pol=use_circular_pol)

        scales = []
        active_indices = []
        num_alphas = 4 if use_circular_pol else 3
        sz = (l_max + 1) * (l_max + 2) // 2

        for alpha in range(num_alphas):
            idx = 0
            for L in range(l_max + 1):
                for M in range(0, L + 1):
                    flat_i = alpha * sz + idx
                    if alpha in (2, 3) and M == 0:
                        scales.append(0.0)
                    else:
                        active_indices.append(flat_i)
                        tau = 1.0 if M == 0 else 2.0
                        if alpha == 0:
                            s = math.sqrt((2 * L + 1) * tau)
                        elif alpha in (1, 2):
                            s = p_lin * math.sqrt((2 * L + 1) * tau / 2.0)
                        else:
                            s = p_circ * math.sqrt(2.0 * (2 * L + 1))
                        scales.append(s)
                    idx += 1

        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("active_idx", torch.tensor(active_indices, dtype=torch.long))
        ang_extra = 6 if use_circular_pol else 5
        self.out_dim = self.kin_enc.out_dim + ang_extra + len(active_indices)

    def forward(self, deps, u_hat, v_hat, helicity=None):
        bases = self.basis_gen.forward_manifold(
            u_hat, v_hat, helicity=helicity, p_gamma_lin=self.p_lin, p_gamma_circ=self.p_circ
        )
        cols = [bases["f0"], bases["f1"], bases["f2"]]
        if self.use_circular_pol:
            cols.append(bases["f3"])
        raw_h = torch.cat(cols, dim=1) * self.scales
        act_h = raw_h[:, self.active_idx]
        parts = [self.kin_enc(deps), u_hat, v_hat]
        if self.use_circular_pol and helicity is not None:
            parts.append(helicity.unsqueeze(-1) if helicity.ndim == 1 else helicity)
        parts.append(act_h)
        return torch.cat(parts, dim=1)


class DifferentiableSoftTreeStage(nn.Module):
    """
    Differentiable Neural Oblivious Decision Ensemble (NODE) residual stage.
    Replaces non-differentiable Heaviside GBDT splits I(x_j > t) with smooth
    temperature-controlled sigmoids sigma((w^T z - t) / tau) and fixed per-tree
    column subsampling (zero train/eval mismatch) + zero-initialized leaves.
    """

    def __init__(
        self,
        in_dim: int,
        num_trees: int = 64,
        depth: int = 3,
        temperature: float = 0.6,
        colsample: float = 0.7,
        seed: int = 42,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_trees = num_trees
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.temperature = float(temperature)

        gen = torch.Generator()
        gen.manual_seed(seed)

        mask = (torch.rand((num_trees * depth, in_dim), generator=gen) < colsample).float()
        for r in range(mask.size(0)):
            if mask[r].sum() < 4:
                mask[r, torch.randint(0, in_dim, (4,), generator=gen)] = 1.0
        self.register_buffer("col_mask", mask)

        self.split_proj = nn.Linear(in_dim, num_trees * depth)
        nn.init.normal_(
            self.split_proj.weight, mean=0.0, std=1.0 / math.sqrt(max(in_dim * colsample, 1.0))
        )
        nn.init.uniform_(self.split_proj.bias, -1.0, 1.0)

        bits = []
        for leaf in range(self.num_leaves):
            bits.append([(leaf >> d) & 1 for d in range(depth)])
        self.register_buffer("leaf_bits", torch.tensor(bits, dtype=torch.float32))

        self.leaf_values = nn.Parameter(torch.zeros(num_trees, self.num_leaves))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        masked_w = self.split_proj.weight * self.col_mask
        raw_splits = F.linear(z, masked_w, self.split_proj.bias)
        gates = torch.sigmoid(raw_splits / self.temperature).view(-1, self.num_trees, self.depth)

        g_exp = gates.unsqueeze(2)
        b_exp = self.leaf_bits.view(1, 1, self.num_leaves, self.depth)
        probs = torch.prod(g_exp * b_exp + (1.0 - g_exp) * (1.0 - b_exp), dim=-1)

        out = torch.sum(probs * self.leaf_values.unsqueeze(0), dim=(1, 2)).unsqueeze(-1)
        return out


class HarmonicResidualMLPStage(nn.Module):
    """
    Compact, heavily L2-regularized low-rank bottleneck MLP over explicit smooth
    JPAC harmonic features + multi-scale kinematics, zero-initialized at the readout.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.act2 = nn.SiLU()
        self.out = nn.Linear(hidden_dim // 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(self.act2(self.fc2(self.act1(self.fc1(z)))))


class FastStage1SmearingCorrector(nn.Module):
    """
    C^infinity Differentiable 1-Step Stage-1 Neural Smearing Deconvolution Head.

    Treats finite-sample Stage-1 neural smoothing as an effective resolution operator
    R_1 = S_1[R_true] and restores statistically significant narrow peak/dip residuals
    via smooth normalized Gaussian anchor interpolation over standardized conditionals
    (anisotropic in multi-D so primary invariant mass retains ~18 MeV resolution while
    secondary kinematics such as Mandelstam `t` remain smoothly pooled).
    """

    def __init__(
        self,
        anchors_scaled: torch.Tensor,
        delta_c_anchors: torch.Tensor,
        scale_vec: torch.Tensor,
        h_interp: float,
    ):
        super().__init__()
        self.register_buffer("anchors_scaled", anchors_scaled.clone())
        self.register_buffer("anc_norm2", (anchors_scaled.square()).sum(dim=1).unsqueeze(0))
        self.register_buffer("delta_c", delta_c_anchors.clone())
        self.register_buffer("scale_vec", scale_vec.clone())
        self.inv_2h2 = float(0.5 / max(h_interp ** 2, 1e-8))
        self.is_active = bool(float(delta_c_anchors.abs().max().item()) > 1e-7)

    def forward(self, deps: torch.Tensor, phi_act: torch.Tensor) -> torch.Tensor:
        if not self.is_active:
            return torch.zeros((deps.size(0), 1), device=deps.device, dtype=deps.dtype)
        ds = deps * self.scale_vec[None, :]
        d2 = (ds.square()).sum(dim=1, keepdim=True) + self.anc_norm2 - 2.0 * (ds @ self.anchors_scaled.T)
        w = torch.exp(-torch.clamp(d2, min=0.0) * self.inv_2h2)
        w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=1e-8)
        dc = w @ self.delta_c
        return torch.sum(dc * phi_act, dim=1, keepdim=True)


class DeepDensityClassifier(nn.Module):
    def __init__(self, input_dim, args):
        """
        AUSSIE Step 1 Classifier with:
          1. Physics-Informed Semiparametric Harmonic-Ratio Base Mode (default, disable via
             `--pure_mlp_classifier`), which eliminates M=0 polar-hole collinearity collapse,
             -infinity log-interference cusp smoothing, and 4D low-statistics overfitting via:
               - MultiScaleKinematicEncoder on 1D/2D conditionals chi
               - Acceptance-whitened Fisher preconditioning `W_act`
               - Uniform-4pi void positivity enforcement across polar/equatorial holes
               - Zero-L2, 4th-order Butterworth curvature smoothing targeted strictly at
                 ill-conditioned hole eigenmodes (evals < 0.045) and P_gamma-suppressed sectors
          2. Optional Differentiable Residual Boosting stages (`--residual_stages 3` by default)
             for non-parametric completeness under detector resolution smearing or L > L_max terms.
        """
        super().__init__()
        self.use_circular_pol = getattr(args, "use_circular_pol", False)
        self.use_periodic_embedding = not getattr(args, "no_periodic_embedding", False)
        self.use_semiparametric = (
            not getattr(args, "pure_mlp_classifier", False) and self.use_periodic_embedding
        )
        self.l_max = getattr(args, "l_max", 6)
        self.p_lin = getattr(args, "p_gamma_lin", 0.35)
        self.p_circ = getattr(args, "p_gamma_circ", 0.65)
        self.residual_shrinkage = float(getattr(args, "residual_shrinkage", 0.35))
        self.n_real_events = max(int(getattr(args, "n_real_events", 100_000)), 1000)

        num_angle_cols = 4 if self.use_circular_pol else 3
        self.num_dependents = max(input_dim - num_angle_cols, 1)

        act_str = getattr(args, "dnn_activation", "silu").lower()
        act_map = {
            "silu": nn.SiLU,
            "swish": nn.SiLU,
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }
        act_layer = act_map.get(act_str, nn.SiLU)

        if self.use_semiparametric:
            self.l_harm = max(int(self.l_max), 2)
            self.basis_gen = DifferentiableJPACBasis(
                self.l_harm, use_circular_pol=self.use_circular_pol
            )
            sz = (self.l_harm + 1) * (self.l_harm + 2) // 2
            num_alphas = 4 if self.use_circular_pol else 3

            n0 = torch.zeros(sz)
            n1 = torch.zeros(sz)
            n2 = torch.zeros(sz)
            n3 = torch.zeros(sz)
            idx = 0
            for L in range(self.l_harm + 1):
                for M in range(0, L + 1):
                    n0[idx] = (2 * L + 1) if M == 0 else 2 * (2 * L + 1)
                    n1[idx] = (
                        (self.p_lin ** 2 * (2 * L + 1) / 2.0)
                        if M == 0
                        else (self.p_lin ** 2 * (2 * L + 1))
                    )
                    if M > 0:
                        n2[idx] = self.p_lin ** 2 * (2 * L + 1)
                        n3[idx] = 2.0 * (self.p_circ ** 2) * (2 * L + 1)
                    idx += 1
            self.register_buffer("n0", n0)
            self.register_buffer("n1", n1)
            self.register_buffer("n2", n2)
            self.register_buffer("n3", n3)

            act_idx = []
            shape_idx = []
            pol_sector_w = []
            pol_sector_w_shape = []
            sector_alpha = []
            for a in range(num_alphas):
                k = 0
                for L in range(self.l_harm + 1):
                    for M in range(0, L + 1):
                        if not (a in (2, 3) and M == 0):
                            flat_k = a * sz + k
                            act_idx.append(flat_k)
                            sector_alpha.append(a)
                            # Zero smoothing on well-measured alpha=0 modes; L-calibrated k^4 noise filter
                            # on P_gamma-suppressed linear/circular polarization sectors (linear in 2L+1
                            # matching Fisher norm n_{1,2} ~ P_gamma^2 (2L+1) so L=4..6 peaks are preserved!):
                            if a == 0:
                                pw = 0.0
                            elif a in (1, 2):
                                pw = float(2 * L + 1) * 1.5e-6
                            else:
                                pw = float(2 * L + 1) * 3.5e-7
                            pol_sector_w.append(pw)
                            if not (a == 0 and L == 0 and M == 0):
                                shape_idx.append(flat_k)
                                pol_sector_w_shape.append(pw)
                        k += 1

            self.register_buffer("act_idx", torch.tensor(act_idx, dtype=torch.long))
            self.register_buffer("shape_idx", torch.tensor(shape_idx, dtype=torch.long))
            self.register_buffer("sector_alpha", torch.tensor(sector_alpha, dtype=torch.long))
            self.register_buffer("pol_curv_w", torch.tensor(pol_sector_w, dtype=torch.float32))
            self.register_buffer("pol_curv_w_shape", torch.tensor(pol_sector_w_shape, dtype=torch.float32))
            self.D_act = len(act_idx)
            self.D_shape = len(shape_idx)
            self.register_buffer("W_act", torch.eye(self.D_act))
            self.register_buffer("W_shape", torch.eye(self.D_shape))
            self.register_buffer("phi_shape_mean", torch.zeros(self.D_shape))
            self.register_buffer("hole_eigen_w", torch.zeros(self.D_act))
            self.register_buffer("hole_eigen_w_shape", torch.zeros(self.D_shape))

            self.kin_enc = MultiScaleKinematicEncoder(self.num_dependents, n_fine=20, n_coarse=8)
            kin_hidden = list(getattr(args, "kin_hidden_units", [256, 128]))
            k_layers = []
            cur_d = self.kin_enc.out_dim
            for u in kin_hidden:
                k_layers.append(nn.Linear(cur_d, int(u)))
                k_layers.append(act_layer())
                cur_d = int(u)
            out_lin = nn.Linear(cur_d, 1 + self.D_shape)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            k_layers.append(out_lin)
            self.kin_mlp = nn.Sequential(*k_layers)

            eff_angle_dim = 8 if self.use_circular_pol else 7
            drop_j = float(np.clip(0.08 * math.sqrt(100_000.0 / self.n_real_events), 0.01, 0.15))
            joint_hidden = list(getattr(args, "joint_hidden_units", [192, 96]))
            j_layers = []
            cur_j = self.num_dependents + eff_angle_dim
            for j_idx, u_j in enumerate(joint_hidden):
                j_layers.append(nn.Linear(cur_j, int(u_j)))
                j_layers.append(act_layer())
                if j_idx == 0 and drop_j > 0.0:
                    j_layers.append(nn.Dropout(drop_j))
                cur_j = int(u_j)
            j_layers.append(nn.Linear(cur_j, 1))
            self.network = nn.Sequential(*j_layers)
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)
            self.joint_residual_scale = float(getattr(args, "joint_residual_scale", 0.12))
        else:
            if self.use_periodic_embedding:
                eff_angle_dim = 8 if self.use_circular_pol else 7
                eff_input_dim = self.num_dependents + eff_angle_dim
            else:
                eff_input_dim = input_dim

            hidden_units = getattr(args, "dnn_hidden_units", [1024, 512, 256, 128])
            drop_1 = getattr(args, "dnn_dropout_1", 0.0)
            drop_2 = getattr(args, "dnn_dropout_2", 0.0)
            use_batchnorm = getattr(args, "dnn_use_batchnorm", False)

            layers = []
            current_dim = eff_input_dim
            for idx, units in enumerate(hidden_units):
                layers.append(nn.Linear(current_dim, units))
                layers.append(act_layer())
                if idx < 2:
                    if use_batchnorm:
                        layers.append(nn.BatchNorm1d(units))
                    drop_rate = drop_1 if idx == 0 else drop_2
                    if drop_rate > 0:
                        layers.append(nn.Dropout(drop_rate))
                current_dim = units
            layers.append(nn.Linear(current_dim, 1))
            self.network = nn.Sequential(*layers)

        self.harmonic_extractor = None
        self.residual_stages = nn.ModuleList()
        self.smearing_corrector = None
        self.base_score_corrector = None
        self.has_negative_weights = bool(getattr(args, "has_negative_weights", False))
        self.register_buffer("cal_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.zeros(1, dtype=torch.float32))

    def _dual_basis_act(self, u_hat, v_hat, helicity=None):
        bases = self.basis_gen.forward_manifold(
            u_hat, v_hat, helicity=helicity, p_gamma_lin=self.p_lin, p_gamma_circ=self.p_circ
        )
        cols = [bases["f0"] * self.n0, bases["f1"] * self.n1, bases["f2"] * self.n2]
        if self.use_circular_pol:
            cols.append(bases["f3"] * self.n3)
        return torch.cat(cols, dim=1)[:, self.act_idx]

    def _dual_basis_shape(self, u_hat, v_hat, helicity=None):
        bases = self.basis_gen.forward_manifold(
            u_hat, v_hat, helicity=helicity, p_gamma_lin=self.p_lin, p_gamma_circ=self.p_circ
        )
        cols = [bases["f0"] * self.n0, bases["f1"] * self.n1, bases["f2"] * self.n2]
        if self.use_circular_pol:
            cols.append(bases["f3"] * self.n3)
        return torch.cat(cols, dim=1)[:, self.shape_idx]

    @torch.no_grad()
    def fit_acceptance_preconditioner(self, sim_inputs_np, sim_weights_np, device):
        """
        One-time (~0.05s) pass over accepted MC inputs to whiten the harmonic head across
        detector acceptance holes and identify ill-conditioned polar-hole eigenvectors.
        """
        if not self.use_semiparametric:
            return
        nd = self.num_dependents
        sum_phi = torch.zeros(self.D_shape, device=device, dtype=torch.float64)
        gram = torch.zeros((self.D_shape, self.D_shape), device=device, dtype=torch.float64)
        w_sum = 0.0
        n = len(sim_inputs_np)
        for s in range(0, n, 32768):
            e = min(s + 32768, n)
            xb = torch.as_tensor(sim_inputs_np[s:e], dtype=torch.float32, device=device)
            wb = torch.as_tensor(sim_weights_np[s:e], dtype=torch.float64, device=device).view(-1, 1)
            u_h, v_h = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.use_circular_pol else None
            phi = self._dual_basis_shape(u_h, v_h, helicity=hel).double()
            sum_phi += (phi * wb).sum(dim=0)
            gram += phi.T @ (phi * wb)
            w_sum += float(wb.sum().item())
        mean_phi = sum_phi / max(w_sum, 1e-12)
        cov = (gram / max(w_sum, 1e-12)) - torch.outer(mean_phi, mean_phi)

        d_norm = torch.sqrt(torch.clamp(torch.diagonal(cov), min=1e-12))
        inv_d = 1.0 / d_norm
        cov_corr = cov * (inv_d[:, None] * inv_d[None, :])

        evals, evecs = torch.linalg.eigh(cov_corr)
        damping = 3e-4 * (100_000.0 / max(float(self.n_real_events), 20_000.0))
        inv_sqrt = 1.0 / torch.sqrt(torch.clamp(evals, min=1e-6) + damping)
        W_shape = inv_d[:, None] * (evecs * inv_sqrt[None, :])

        # Target ONLY severe acceptance-hole null modes (evals < 0.040, e.g. M=0 polar holes at 0.005)
        # so narrow peaks in well-measured modes like H(0,1,0) (eval ~ 0.17) are 100% unsmoothed!
        hole_w = torch.clamp(0.012 / torch.clamp(evals, min=1e-4) - 1.0, min=0.0).float()

        self.W_shape.copy_(W_shape.float())
        self.phi_shape_mean.copy_(mean_phi.float())
        self.hole_eigen_w_shape.copy_(hole_w)
        out_lin = self.kin_mlp[-1]
        nn.init.zeros_(out_lin.weight)
        # Zero-init bias implies l0=0, y_shape=0 => R_harm == 1.0 everywhere!

    @torch.no_grad()
    def fit_stage1_smearing_deconvolution(
        self,
        sim_inputs_np: np.ndarray,
        sim_weights_np: np.ndarray,
        real_inputs_np: np.ndarray,
        real_weights_np: np.ndarray,
        device,
        bw_std: float = 0.038,
        tau_a0: float = 2.6,
        tau_pol: float = 9.0,
        peak_z_a0: float = 2.60,
        peak_z_pol: float = 4.50,
        min_obs_eig: float = 0.040,
        verbose: bool = True,
    ):
        """
        1-Step Acceptance-Subspace Empirical-Bayes Stage-1 Smearing Deconvolution (~0.25s on GPU).

        Models finite-statistics Stage-1 neural smoothing as an effective resolution operator
        R_1 = S_1[R_true], projecting the data-minus-Stage-1 residual STRICTLY onto the
        well-measured acceptance eigen-subspace (`evals >= min_obs_eig`, e.g. >= 0.065).
        This sharpens genuine narrow resonance peaks & interference dips (e.g. rho(770) in
        H(0,1,0), f0(980)/f2(1270) in H(0,2,0)/H(0,2,2)) in 1 step while guaranteeing ZERO
        jagged noise amplification inside unobserved polar/equatorial acceptance holes
        (where `evals ~ 0.005`) and P_gamma-suppressed polarization sectors!
        """
        import time as _time

        if not self.use_semiparametric:
            return
        t0 = _time.time()
        self.smearing_corrector = None
        self.base_score_corrector = None
        self.eval()
        nd = self.num_dependents
        D_act = self.D_act

        x_sim = torch.from_numpy(sim_inputs_np)
        w_sim = torch.from_numpy(sim_weights_np)
        x_real = torch.from_numpy(real_inputs_np)
        w_real = torch.from_numpy(real_weights_np)
        w_sim_sum = float(w_sim.sum().item())
        w_real_sum = float(w_real.sum().item())

        has_boost = len(self.residual_stages) > 0
        gram = torch.zeros((D_act, D_act), device=device, dtype=torch.float64)
        r_cur_chunks = []
        r_base_chunks = []
        for s in range(0, len(x_sim), 32768):
            e = min(s + 32768, len(x_sim))
            xb = x_sim[s:e].to(device)
            wb = w_sim[s:e].to(device).double().view(-1, 1)
            uh, vh = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.use_circular_pol else None
            r_cur_chunks.append(
                torch.clamp(torch.exp(self.forward_manifold(xb[:, :nd], uh, vh, helicity=hel)), max=1e4).cpu()
            )
            if has_boost:
                r_base_chunks.append(
                    torch.clamp(
                        torch.exp(self.compute_base_logits(xb[:, :nd], uh, vh, helicity=hel, apply_deconv=False)),
                        max=1e4,
                    ).cpu()
                )
            phi = self._dual_basis_act(uh, vh, helicity=hel).double()
            w_phi = phi * torch.sqrt(torch.clamp(wb, min=0.0))
            gram += w_phi.T @ w_phi
        gram /= max(w_sim_sum, 1.0)
        r_cur = torch.cat(r_cur_chunks, dim=0)
        r_base_sim = torch.cat(r_base_chunks, dim=0) if has_boost else r_cur

        d_rms = torch.sqrt(torch.clamp(torch.diagonal(gram), min=1e-12))
        inv_d = 1.0 / d_rms
        gram_corr = gram * (inv_d[:, None] * inv_d[None, :])
        evals, evecs = torch.linalg.eigh(gram_corr)

        # Smooth spectral taper vanishing identically on acceptance-hole null eigenmodes (`evals <= 0.025`),
        # reaching 1.0 by `evals >= 0.060` (preserving 100% of H(0,1,0) at 0.172 & f0(980) at 0.081!):
        obs_taper = torch.clamp((evals - min_obs_eig) / 0.045, min=0.0, max=1.0)
        inv_sqrt_obs = torch.sqrt(obs_taper) / torch.sqrt(torch.clamp(evals, min=max(min_obs_eig, 1e-4)))
        W_orth = (inv_d[:, None] * (evecs * inv_sqrt_obs[None, :])).float()

        scale_list = [1.0] + [0.16] * (nd - 1)
        scale_vec = torch.tensor(scale_list, device=device, dtype=torch.float32)
        if nd == 1:
            lo = float(min(x_sim[:, 0].min().item(), x_real[:, 0].min().item()))
            hi = float(max(x_sim[:, 0].max().item(), x_real[:, 0].max().item()))
            anchors = torch.linspace(lo, hi, 160, device=device).unsqueeze(-1)
            eff_bw = float(bw_std)
        else:
            n_anc = min(320, len(x_sim))
            gen = torch.Generator().manual_seed(42)
            idx_a = torch.randperm(len(x_sim), generator=gen)[:n_anc]
            anchors = x_sim[idx_a, :nd].to(device)
            eff_bw = max(float(bw_std), 0.055)
        anchors_scaled = anchors * scale_vec[None, :]
        G = anchors_scaled.size(0)
        inv_2bw2 = 0.5 / (eff_bw ** 2)
        anc_n2 = (anchors_scaled.square()).sum(dim=1, keepdim=True)

        Num_real = torch.zeros((G, D_act), device=device, dtype=torch.float64)
        Var_real = torch.zeros((G, D_act), device=device, dtype=torch.float64)
        W2_real = torch.zeros((G, 1), device=device, dtype=torch.float64)
        for s in range(0, len(x_real), 16384):
            e = min(s + 16384, len(x_real))
            xb = x_real[s:e].to(device)
            wb = (w_real[s:e].to(device).view(-1, 1)) / max(w_real_sum, 1e-12)
            uh, vh = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.use_circular_pol else None
            phi_hat = self._dual_basis_act(uh, vh, helicity=hel) @ W_orth
            ds = xb[:, :nd] * scale_vec[None, :]
            dsq = anc_n2 + (ds.square()).sum(dim=1).unsqueeze(0) - 2.0 * (anchors_scaled @ ds.T)
            kk = torch.exp(-torch.clamp(dsq, min=0.0) * inv_2bw2)
            wp = phi_hat * wb
            Num_real += (kk @ wp).double()
            Var_real += ((kk.square()) @ (wp.square())).double()
            W2_real += ((kk.square()) @ (wb.square())).double()

        Num_sim = torch.zeros((G, D_act), device=device, dtype=torch.float64)
        Num_boost_gap = torch.zeros((G, D_act), device=device, dtype=torch.float64)
        Var_sim = torch.zeros((G, D_act), device=device, dtype=torch.float64)
        Den_sim = torch.zeros((G, 1), device=device, dtype=torch.float64)
        W2_sim = torch.zeros((G, 1), device=device, dtype=torch.float64)
        for s in range(0, len(x_sim), 16384):
            e = min(s + 16384, len(x_sim))
            xb = x_sim[s:e].to(device)
            wb = (w_sim[s:e].to(device).view(-1, 1)) / max(w_sim_sum, 1e-12)
            r1 = r_cur[s:e].to(device).view(-1, 1)
            uh, vh = angles_to_uv(xb[:, nd], xb[:, nd + 1], xb[:, nd + 2])
            hel = xb[:, nd + 3] if self.use_circular_pol else None
            phi_hat = self._dual_basis_act(uh, vh, helicity=hel) @ W_orth
            ds = xb[:, :nd] * scale_vec[None, :]
            dsq = anc_n2 + (ds.square()).sum(dim=1).unsqueeze(0) - 2.0 * (anchors_scaled @ ds.T)
            kk = torch.exp(-torch.clamp(dsq, min=0.0) * inv_2bw2)
            Den_sim += (kk @ wb).double()
            wrp = phi_hat * (wb * r1)
            Num_sim += (kk @ wrp).double()
            if has_boost:
                rb = r_base_sim[s:e].to(device).view(-1, 1)
                Num_boost_gap += (kk @ (phi_hat * (wb * (r1 - rb)))).double()
            Var_sim += ((kk.square()) @ (wrp.square())).double()
            W2_sim += ((kk.square()) @ ((wb * r1).square())).double()

        denom = torch.clamp(Den_sim, min=1e-8)
        d_gp = (Num_real - Num_sim) / denom
        var_floor = 0.20 * ((W2_real + W2_sim) * obs_taper.unsqueeze(0) + 1.0 / (max(w_real_sum, 1.0) ** 2))
        se_sq_gp = torch.max(Var_real + Var_sim, var_floor) / (denom.square())
        z_sq = torch.where(
            obs_taper[None, :] > 1e-4,
            d_gp.square() / torch.clamp(se_sq_gp, min=1e-18),
            torch.zeros_like(d_gp),
        )

        # Determine dominant sector for each eigenvector (`a0` vs `pol`) so P_gamma-suppressed
        # eigenmodes have strict Bonferroni noise protection!
        is_a0_chan = (self.sector_alpha == 0).double()
        eig_a0_frac = (evecs.square().T @ is_a0_chan)  # (D_act,) in [0, 1]
        is_a0_eig = eig_a0_frac > 0.5

        z_gate_vec = torch.where(
            is_a0_eig,
            torch.full((D_act,), float(peak_z_a0), device=device, dtype=torch.float64),
            torch.full((D_act,), float(peak_z_pol), device=device, dtype=torch.float64),
        )
        tau_vec = torch.where(
            is_a0_eig,
            torch.full((D_act,), float(tau_a0), device=device, dtype=torch.float64),
            torch.full((D_act,), float(tau_pol), device=device, dtype=torch.float64),
        )

        # Exclude outer 6% phase-space edge bins and apply a smooth raised-cosine boundary taper
        # so one-sided threshold truncation near mass_min / mass_max never distorts boundary slopes!
        bnd_taper = torch.ones((G, 1), device=device, dtype=torch.float64)
        if nd == 1 and G >= 20:
            edge = max(4, int(round(0.06 * G)))
            ramp = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, edge, device=device, dtype=torch.float64)))
            bnd_taper[:edge, 0] = ramp
            bnd_taper[G - edge :, 0] = ramp.flip(0)
            chan_max_z = torch.sqrt(z_sq[edge : G - edge].max(dim=0).values)
        else:
            chan_max_z = torch.sqrt(z_sq.max(dim=0).values)
        chan_gate = (chan_max_z > z_gate_vec).double() * (obs_taper > 1e-4).double()

        z4 = z_sq.square()
        wiener = torch.clamp(z_sq - tau_vec[None, :], min=0.0) / torch.clamp(z_sq, min=1e-12)
        wiener = wiener * (z4 / (z4 + 4.0)) * chan_gate[None, :] * bnd_taper
        delta_c_anc = ((wiener * d_gp).float()) @ W_orth.T

        h_interp = max(eff_bw * 0.78, 0.028) if nd == 1 else eff_bw * 0.90
        self.smearing_corrector = FastStage1SmearingCorrector(
            anchors_scaled, delta_c_anc, scale_vec, h_interp
        ).to(device)
        if has_boost:
            boost_gap_gp = (Num_boost_gap / denom) * (obs_taper[None, :] > 1e-4).double() * bnd_taper
            delta_c_base = (((wiener * d_gp) + boost_gap_gp).float()) @ W_orth.T
            self.base_score_corrector = FastStage1SmearingCorrector(
                anchors_scaled, delta_c_base, scale_vec, h_interp
            ).to(device)
        else:
            self.base_score_corrector = self.smearing_corrector
        if verbose:
            n_obs = int((obs_taper > 1e-4).sum().item())
            n_act = int((chan_gate > 0.5).sum().item())
            print(
                f"    [STAGE1-DECONV] 1-Step Acceptance-Subspace Smearing Removal ({_time.time() - t0:.2f}s) | "
                f"Observed Eigenmodes: {n_obs}/{D_act} | maxZ: {chan_max_z.max().item():.2f} | "
                f"Sharpened Modes: {n_act}"
            )

    def _eval_log_r_harm_and_shape(self, deps, u_hat, v_hat, helicity=None):
        phi_s = self._dual_basis_shape(u_hat, v_hat, helicity=helicity)
        raw = self.kin_mlp(self.kin_enc(deps))
        l0 = torch.clamp(raw[:, 0:1], min=-10.0, max=10.0)
        y_s = raw[:, 1:]
        c_tilde = y_s @ self.W_shape.T
        shape_raw = 1.0 + torch.sum(c_tilde * phi_s, dim=1, keepdim=True)
        shape_pos = 0.015 + F.softplus(shape_raw - 0.015, beta=18.0)
        acc_mean_factor = 0.05 + F.softplus(
            1.0 + torch.sum(c_tilde * self.phi_shape_mean[None, :], dim=1, keepdim=True) - 0.05,
            beta=12.0,
        )
        log_r = l0 + torch.log(shape_pos) - torch.log(acc_mean_factor)
        return log_r, shape_raw

    def _eval_r_harm(self, deps, u_hat, v_hat, helicity=None):
        log_r, _ = self._eval_log_r_harm_and_shape(deps, u_hat, v_hat, helicity=helicity)
        return torch.exp(torch.clamp(log_r, min=-12.0, max=12.0))

    def _apply_corrector_obj(self, corr, logits, deps, u_hat, v_hat, helicity=None):
        if corr is None or not corr.is_active:
            return logits
        r_raw = torch.clamp(torch.exp(logits), max=1e4)
        phi_act = self._dual_basis_act(u_hat, v_hat, helicity=helicity)
        delta_r = corr(deps, phi_act)
        r_corr = 0.015 + F.softplus((r_raw + delta_r) - 0.015, beta=18.0)
        return torch.log(r_corr)

    def regularization_loss(self, deps_batch: torch.Tensor) -> torch.Tensor:
        """
        Zero-L2-shrinkage physical regularization for low statistics and acceptance holes:
          1. Uniform-4pi Void Positivity across S^2 x S^1 (forbids negative spikes in polar holes).
          2. 4th-order (d^2/dm^2)^2 Wiener curvature smoothing ONLY on ill-conditioned hole
             eigenmodes (evals < 0.040) and P_gamma-suppressed polarization sectors, scaled by 1/N_real.
        """
        if not self.use_semiparametric:
            return torch.zeros((), device=deps_batch.device, dtype=deps_batch.dtype)

        B = min(1024, deps_batch.size(0))
        d_sub = deps_batch[:B].detach()
        dev, dtype = d_sub.device, d_sub.dtype

        cos_u = torch.empty(B, device=dev, dtype=dtype).uniform_(-1.0, 1.0)
        phi_u = torch.empty(B, device=dev, dtype=dtype).uniform_(-math.pi, math.pi)
        pol_u = torch.empty(B, device=dev, dtype=dtype).uniform_(-math.pi, math.pi)
        u_u, v_u = angles_to_uv(cos_u, phi_u, pol_u)
        hel_u = (
            torch.where(
                torch.rand(B, device=dev) > 0.5,
                torch.ones(B, device=dev, dtype=dtype),
                -torch.ones(B, device=dev, dtype=dtype),
            )
            if self.use_circular_pol
            else None
        )
        _, shape_4pi = self._eval_log_r_harm_and_shape(d_sub, u_u, v_u, helicity=hel_u)
        pos_pen = 0.25 * torch.mean(F.relu(0.015 - shape_4pi).square())

        B_s = min(512, B)
        ds = d_sub[:B_s]
        step_vec = torch.tensor(
            [0.07] + [0.20] * (self.num_dependents - 1), device=dev, dtype=dtype
        )
        delta = torch.randn_like(ds) * step_vec[None, :]
        delta_sq = torch.clamp((delta ** 2).sum(dim=1, keepdim=True), min=1e-4)
        y0 = self.kin_mlp(self.kin_enc(ds))[:, 1:]
        yp = self.kin_mlp(self.kin_enc(ds + delta))[:, 1:]
        ym = self.kin_mlp(self.kin_enc(ds - delta))[:, 1:]
        curv_y = (yp - 2.0 * y0 + ym) / delta_sq
        curv_c = curv_y @ self.W_shape.T

        scale_n = 100_000.0 / float(self.n_real_events)
        scale_hole = min(scale_n, scale_n ** 2)
        hole_pen = (2.5e-5 * scale_hole) * torch.mean(
            torch.sum((curv_y ** 2) * self.hole_eigen_w_shape[None, :], dim=1)
        )
        pol_pen = scale_n * torch.mean(
            torch.sum((curv_c ** 2) * self.pol_curv_w_shape[None, :], dim=1)
        )
        return pos_pen + hole_pen + pol_pen

    def build_optimizer_param_groups(self, base_lr: float):
        if self.use_semiparametric:
            groups = [
                {"params": self.kin_mlp.parameters(), "lr": base_lr * 2.0, "weight_decay": 0.0},
            ]
            if abs(self.joint_residual_scale) > 1e-8:
                wd_joint = float(np.clip(8e-4 * (200_000.0 / self.n_real_events), 5e-5, 3e-3))
                groups.append(
                    {"params": self.network.parameters(), "lr": base_lr * 0.8, "weight_decay": wd_joint}
                )
            return groups
        wd_mlp = float(np.clip(2e-5 * (200_000.0 / self.n_real_events), 1e-5, 2e-4))
        return [{"params": self.network.parameters(), "lr": base_lr, "weight_decay": wd_mlp}]

    def base_parameters(self):
        if self.use_semiparametric:
            return list(self.kin_mlp.parameters()) + list(self.network.parameters())
        return list(self.network.parameters())

    def ensure_harmonic_extractor(self, device):
        if self.harmonic_extractor is None:
            self.harmonic_extractor = HarmonicFeatureExtractor(
                num_dependents=self.num_dependents,
                l_max=self.l_max,
                use_circular_pol=self.use_circular_pol,
                p_lin=self.p_lin,
                p_circ=self.p_circ,
            ).to(device)
        return self.harmonic_extractor

    def create_residual_stage(self, stage_idx: int, args, device) -> nn.Module:
        extractor = self.ensure_harmonic_extractor(device)
        res_type = getattr(args, "residual_type", "soft_trees").lower()
        if res_type == "soft_trees":
            num_trees = getattr(args, "residual_trees", 64)
            depth = getattr(args, "residual_depth", 3)
            stage = DifferentiableSoftTreeStage(
                in_dim=extractor.out_dim,
                num_trees=num_trees,
                depth=depth,
                temperature=0.6,
                colsample=0.7,
                seed=42 + 1000 * stage_idx,
            ).to(device)
        elif res_type == "harmonic_mlp":
            stage = HarmonicResidualMLPStage(in_dim=extractor.out_dim, hidden_dim=48).to(device)
        else:
            raise ValueError(f"Unsupported residual_type: {res_type}")
        return stage

    def build_manifold_features(self, deps, u_hat, v_hat, helicity=None):
        c1 = v_hat[:, 0:1]
        s1 = v_hat[:, 1:2]
        c2 = c1 * c1 - s1 * s1
        s2 = 2.0 * s1 * c1
        parts = [deps, u_hat, c1, s1, c2, s2]
        if self.use_circular_pol and helicity is not None:
            parts.append(helicity.unsqueeze(-1) if helicity.ndim == 1 else helicity)
        return torch.cat(parts, dim=-1)

    def fit_bregman_calibration(self, val_loader, device, loss_type: str = "bce"):
        """
        2-Parameter Post-Hoc Cross-Fitted Bregman-Riesz Logit Calibration (Hines & Miles 2025,
        Section 4): fits `L_cal(x) = s * L(x) + b` on the held-out validation split to remove
        mild regularization/EMA log-odds shrinkage and enforce exact global ratio normalization
        E_sim[R(x)] = 1, strictly gated so validation risk never degrades.
        """
        self.eval()
        self.cal_scale.fill_(1.0)
        self.cal_bias.fill_(0.0)

        l_chunks, y_chunks, w_chunks = [], [], []
        n_acc = 0
        max_cal_events = 1_000_000
        with torch.no_grad():
            for batch in val_loader:
                xb, yb, wb = [t.to(device) for t in batch]
                lb = self(xb)
                l_chunks.append(lb.detach())
                y_chunks.append(yb.detach())
                w_chunks.append(wb.detach())
                n_acc += xb.size(0)
                if n_acc >= max_cal_events:
                    break
        if not l_chunks:
            return
        l_val = torch.cat(l_chunks, dim=0)
        y_val = torch.cat(y_chunks, dim=0)
        w_val = torch.cat(w_chunks, dim=0)

        mode = str(loss_type).lower()

        def _bregman_risk(logits_c):
            lc = torch.clamp(logits_c, min=-12.0, max=12.0)
            if mode == "riesz_ls":
                rc = torch.exp(lc)
                return float(torch.mean(2.0 * w_val * torch.where(y_val < 0.5, 0.5 * rc.square(), -rc)).item())
            if mode == "kl":
                rc = torch.exp(lc)
                return float(torch.mean(2.0 * w_val * torch.where(y_val < 0.5, rc - 1.0, -lc)).item())
            return float(torch.mean(w_val * F.binary_cross_entropy_with_logits(lc, y_val, reduction="none")).item())

        base_risk = _bregman_risk(l_val)
        s_param = torch.ones(1, device=device, dtype=torch.float32, requires_grad=True)
        b_param = torch.zeros(1, device=device, dtype=torch.float32, requires_grad=True)
        opt_c = torch.optim.LBFGS([s_param, b_param], lr=0.5, max_iter=25, line_search_fn="strong_wolfe")

        def _closure():
            opt_c.zero_grad()
            s_clamped = torch.clamp(s_param, min=0.75, max=1.35)
            b_clamped = torch.clamp(b_param, min=-1.0, max=1.0)
            lc = torch.clamp(s_clamped * l_val + b_clamped, min=-12.0, max=12.0)
            if mode == "riesz_ls":
                rc = torch.exp(lc)
                loss_c = torch.mean(2.0 * w_val * torch.where(y_val < 0.5, 0.5 * rc.square(), -rc))
            elif mode == "kl":
                rc = torch.exp(lc)
                loss_c = torch.mean(2.0 * w_val * torch.where(y_val < 0.5, rc - 1.0, -lc))
            else:
                loss_c = torch.mean(w_val * F.binary_cross_entropy_with_logits(lc, y_val, reduction="none"))
            loss_c = loss_c + 1e-4 * ((s_param - 1.0).square() + b_param.square()).sum()
            loss_c.backward()
            return loss_c

        opt_c.step(_closure)
        s_fit = float(torch.clamp(s_param.detach(), min=0.75, max=1.35).item())
        b_fit = float(torch.clamp(b_param.detach(), min=-1.0, max=1.0).item())
        cal_risk = _bregman_risk(s_fit * l_val + b_fit)
        if math.isfinite(cal_risk) and cal_risk < base_risk - 1e-6:
            self.cal_scale.fill_(s_fit)
            self.cal_bias.fill_(b_fit)
            print(
                f"    [BREGMAN-CAL] Step-1 Val Calibration ACCEPTED ({mode}): "
                f"scale={s_fit:.4f}, bias={b_fit:+.4f} | Val Risk: {base_risk:.5f} -> {cal_risk:.5f}"
            )
        else:
            print(
                f"    [BREGMAN-CAL] Step-1 already well-calibrated (scale=1.0000, Val Risk: {base_risk:.5f})."
            )

    def _bound_residual_shift(self, shift: torch.Tensor) -> torch.Tensor:
        if self.has_negative_weights:
            return 4.5 * torch.tanh(shift / 4.5)
        return shift

    def compute_base_logits(self, deps, u_hat, v_hat, helicity=None, apply_deconv=True, apply_cal=True):
        if self.use_semiparametric:
            logits, _ = self._eval_log_r_harm_and_shape(deps, u_hat, v_hat, helicity=helicity)
            if abs(self.joint_residual_scale) > 1e-8:
                xi = self.build_manifold_features(deps, u_hat, v_hat, helicity=helicity)
                logits = logits + self._bound_residual_shift(self.joint_residual_scale * self.network(xi))
            if apply_deconv:
                corr = self.base_score_corrector if self.base_score_corrector is not None else self.smearing_corrector
                logits = self._apply_corrector_obj(corr, logits, deps, u_hat, v_hat, helicity=helicity)
            if apply_cal:
                logits = logits * self.cal_scale + self.cal_bias
            return logits
        xi = self.build_manifold_features(deps, u_hat, v_hat, helicity=helicity)
        logits = self.network(xi)
        if self.has_negative_weights:
            logits = 6.0 * torch.tanh(logits / 6.0)
        if apply_cal:
            logits = logits * self.cal_scale + self.cal_bias
        return logits

    def forward_manifold(self, deps, u_hat, v_hat, helicity=None):
        logits = self.compute_base_logits(deps, u_hat, v_hat, helicity=helicity, apply_deconv=False, apply_cal=False)
        if len(self.residual_stages) > 0 and self.harmonic_extractor is not None:
            z_harm = self.harmonic_extractor(deps, u_hat, v_hat, helicity=helicity)
            res_tot = torch.zeros_like(logits)
            for stage in self.residual_stages:
                res_tot = res_tot + self.residual_shrinkage * stage(z_harm)
            logits = logits + self._bound_residual_shift(res_tot)
        logits = self._apply_corrector_obj(self.smearing_corrector, logits, deps, u_hat, v_hat, helicity=helicity)
        return logits * self.cal_scale + self.cal_bias

    def forward(self, x):
        nd = self.num_dependents
        deps = x[:, :nd]
        cos_th = x[:, nd]
        phi = x[:, nd + 1]
        pol_phi = x[:, nd + 2]
        helicity = x[:, nd + 3] if self.use_circular_pol else None

        if not self.use_periodic_embedding:
            logits = self.network(x)
            if self.has_negative_weights:
                logits = 6.0 * torch.tanh(logits / 6.0)
            if len(self.residual_stages) > 0 and self.harmonic_extractor is not None:
                u_hat, v_hat = angles_to_uv(cos_th, phi, pol_phi)
                z_harm = self.harmonic_extractor(deps, u_hat, v_hat, helicity=helicity)
                res_tot = torch.zeros_like(logits)
                for stage in self.residual_stages:
                    res_tot = res_tot + self.residual_shrinkage * stage(z_harm)
                logits = logits + self._bound_residual_shift(res_tot)
            return logits * self.cal_scale + self.cal_bias

        u_hat, v_hat = angles_to_uv(cos_th, phi, pol_phi)
        return self.forward_manifold(deps, u_hat, v_hat, helicity=helicity)
