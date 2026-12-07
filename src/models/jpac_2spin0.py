import torch
import torch.nn as nn
from src.physics.jpac_basis_2spin0 import DifferentiableJPACBasis
from src.models.classifier import MultiScaleKinematicEncoder


class MomentPreconditioner(nn.Module):
    """
    Output preconditioning layer placed at the end of `dependent_mlp`:
      - Supports both diagonal full-sphere scaling and full empirical acceptance-whitened
        matrix preconditioning `W_full` (`W_full^T M_acc W_full = I`), reducing the Step-2
        Hessian condition number across polar/equatorial detector holes from ~340 down to ~1.0.
      - Strictly masks unphysical M=0 nodes for alpha=2,3 to 0.0.
      - Calling `unfolder.dependent_mlp(deps)` transparently returns physical moments H^alpha_{LM}
        in the exact original normalization.
    """

    def __init__(self, scales: torch.Tensor, valid_mask: torch.Tensor):
        super().__init__()
        self.register_buffer("scales", scales.clone())
        self.register_buffer("valid_mask", valid_mask.clone())
        self.register_buffer("W_full", torch.diag(scales * valid_mask))
        self.use_matrix = False

    def set_matrix_preconditioner(self, W_full: torch.Tensor):
        self.W_full.copy_(W_full)
        self.use_matrix = True

    def forward(self, raw_y: torch.Tensor) -> torch.Tensor:
        if self.use_matrix:
            return (raw_y @ self.W_full.T) * self.valid_mask
        return raw_y * self.scales * self.valid_mask


class KinematicSkipTrunk(nn.Module):
    """
    C^infinity-smooth LayerNorm-stabilized kinematic MLP trunk with a direct multi-scale
    Gaussian RBF skip connection to the readout layer.
      - Per-sample `LayerNorm` prevents dead-SiLU saturation (`x << -20`) even on deep
        3-layer `[512, 256, 128]` trunks trained for >50,000 Adam steps on 5M+ events,
        while introducing zero batch-size dependence and preserving exact second-order
        spatial differentiability (`create_graph=True`) for Riemannian score matching.
      - Concatenating `[h_mlp, kin_features]` provides a direct convex linear gradient
        path from the Step-2 loss into the localized kinematic RBF basis at all times.
    """

    def __init__(self, num_dependents: int, hidden_units, act_layer, use_multiscale_kin: bool = True):
        super().__init__()
        self.use_multiscale_kin = bool(use_multiscale_kin)
        if self.use_multiscale_kin:
            n_fine_s2 = 24 if num_dependents == 1 else 20
            self.kin_enc = MultiScaleKinematicEncoder(num_dependents, n_fine=n_fine_s2, n_coarse=8)
            kin_dim = self.kin_enc.out_dim
        else:
            self.kin_enc = None
            kin_dim = int(num_dependents)

        mlp_layers = []
        in_dim = kin_dim
        for out_dim in hidden_units:
            mlp_layers.append(nn.Linear(in_dim, out_dim))
            mlp_layers.append(nn.LayerNorm(out_dim))
            mlp_layers.append(act_layer())
            in_dim = out_dim
        self.mlp = nn.Sequential(*mlp_layers) if mlp_layers else None
        self.out_dim = (in_dim + kin_dim) if self.mlp is not None else kin_dim

    def forward(self, scaled_deps: torch.Tensor) -> torch.Tensor:
        z0 = self.kin_enc(scaled_deps) if self.kin_enc is not None else scaled_deps
        if self.mlp is None:
            return z0
        h = self.mlp(z0)
        return torch.cat([h, z0], dim=1)


class JPAC2Spin0Net(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.l_max = getattr(args, "l_max", 6)
        self.num_dependents = getattr(args, "num_dependents", 1)
        self.use_circular_pol = getattr(args, "use_circular_pol", False)
        self.use_preconditioning = not getattr(args, "no_preconditioning", False)
        self.use_multiscale_kin = not getattr(args, "no_multiscale_kinematics", False)
        self.step2_loss_mode = getattr(args, "step2_loss", "autodiff").lower()

        self.p_lin = getattr(args, "p_gamma_lin", 0.35)
        self.p_circ = getattr(args, "p_gamma_circ", 0.65)
        self.has_truth_branches = bool(getattr(args, "has_truth_branches", False))

        self.num_moments_per_alpha = (self.l_max + 1) * (self.l_max + 2) // 2
        self.num_alphas = 4 if self.use_circular_pol else 3
        self.total_moment_nodes = self.num_alphas * self.num_moments_per_alpha

        self.basis_generator = DifferentiableJPACBasis(self.l_max, self.use_circular_pol)
        self._build_norm_inv()

        hidden_units = getattr(args, "unfolder_hidden_units", [256, 128])
        act_str = getattr(args, "unfolder_activation", "silu").lower()

        act_map = {
            "silu": nn.SiLU,
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
        }
        act_layer = act_map.get(act_str, nn.SiLU)

        self.trunk = KinematicSkipTrunk(
            num_dependents=self.num_dependents,
            hidden_units=hidden_units,
            act_layer=act_layer,
            use_multiscale_kin=self.use_multiscale_kin,
        )

        final_layer = nn.Linear(self.trunk.out_dim, self.total_moment_nodes)
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        final_layer.bias.data[0] = 1.0
        self.final_linear = final_layer

        scales, valid_mask = self._compute_preconditioner_tensors(ref_lambda=2.0)
        self.preconditioner = MomentPreconditioner(scales, valid_mask)

        # Keep [trunk, final_layer, preconditioner] Sequential structure so
        # `list(dependent_mlp.children())[:-2]` in uncertainties.py inspects `trunk` directly.
        self.dependent_mlp = nn.Sequential(self.trunk, final_layer, self.preconditioner)

    def _build_norm_inv(self):
        n0 = torch.zeros(self.num_moments_per_alpha)
        n1 = torch.zeros(self.num_moments_per_alpha)
        n2 = torch.zeros(self.num_moments_per_alpha)
        n3 = torch.zeros(self.num_moments_per_alpha)

        pl_sq = self.p_lin ** 2
        pc_sq = self.p_circ ** 2

        idx = 0
        for L in range(self.l_max + 1):
            for M in range(0, L + 1):
                n0[idx] = (2 * L + 1) if M == 0 else 2 * (2 * L + 1)
                n1[idx] = (pl_sq * (2 * L + 1) / 2.0) if M == 0 else (pl_sq * (2 * L + 1))
                if M > 0:
                    n2[idx] = pl_sq * (2 * L + 1)
                    n3[idx] = 2.0 * pc_sq * (2 * L + 1)
                idx += 1

        self.register_buffer("n0", n0)
        self.register_buffer("n1", n1)
        self.register_buffer("n2", n2)
        self.register_buffer("n3", n3)

    def _compute_preconditioner_tensors(self, ref_lambda: float = 2.0):
        scales = torch.ones(self.total_moment_nodes, dtype=torch.float32)
        valid_mask = torch.ones(self.total_moment_nodes, dtype=torch.float32)

        use_sobolev = (
            self.step2_loss_mode in ("autodiff", "spatial_autodiff")
            and not (self.step2_loss_mode == "autodiff" and self.has_truth_branches)
        )
        sz = self.num_moments_per_alpha
        n_buffers = [self.n0, self.n1, self.n2, self.n3]

        for alpha in range(self.num_alphas):
            idx = 0
            n_buf = n_buffers[alpha]
            for L in range(self.l_max + 1):
                for M in range(0, L + 1):
                    flat_idx = alpha * sz + idx
                    if alpha in (2, 3) and M == 0:
                        valid_mask[flat_idx] = 0.0
                        scales[flat_idx] = 0.0
                    elif self.use_preconditioning:
                        n_val = float(n_buf[idx].item())
                        if use_sobolev:
                            omega = float(L * (L + 1)) + (4.0 if alpha in (1, 2) else 0.0)
                            curv = (omega + max(ref_lambda, 0.5)) * max(n_val, 1e-8)
                        else:
                            curv = max(n_val, 1e-8)
                        scales[flat_idx] = 1.0 / (curv ** 0.5)
                    idx += 1

        if self.use_preconditioning and scales[0] > 0:
            scales = scales / scales[0]

        return scales, valid_mask

    @torch.no_grad()
    def fit_acceptance_preconditioner(self, sim_data, device, damping: float = 2e-4):
        """
        Computes exact empirical angular Gram matrix M_acc on accepted (or unfolded truth)
        MC events in O(chunk_size) streaming memory and installs the full matrix preconditioner
        W_full (`W^T M_acc W = I`), initializing `final_linear.bias` so `R_2(x) == 1.0` at Epoch -1.
        """
        if not self.use_preconditioning:
            return
        valid_mask = self.preconditioner.valid_mask > 0.5
        act_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        D_act = act_idx.numel()
        D_tot = self.total_moment_nodes

        unfold_truth = bool(sim_data.get("has_truth_branches", False)) and not (
            self.step2_loss_mode == "mse"
        )
        cos_arr = sim_data["true_cos_th"] if unfold_truth else sim_data["cos_th"]
        phi_arr = sim_data["true_phi"] if unfold_truth else sim_data["phi"]
        pol_arr = sim_data["true_pol_phi"] if unfold_truth else sim_data["pol_phi"]
        hel_arr = sim_data["true_helicity"] if unfold_truth else sim_data["helicity"]

        gram = torch.zeros((D_act, D_act), device=device, dtype=torch.float64)
        w_sum = 0.0
        n_sim = len(sim_data["weights"])
        for s in range(0, n_sim, 32768):
            e = min(s + 32768, n_sim)
            c = torch.as_tensor(cos_arr[s:e], dtype=torch.float32, device=device)
            p = torch.as_tensor(phi_arr[s:e], dtype=torch.float32, device=device)
            pol = torch.as_tensor(pol_arr[s:e], dtype=torch.float32, device=device)
            hel = (
                torch.as_tensor(hel_arr[s:e], dtype=torch.float32, device=device)
                if (self.use_circular_pol and hel_arr is not None)
                else None
            )
            w = torch.as_tensor(sim_data["weights"][s:e], dtype=torch.float64, device=device).view(-1, 1)
            bases = self.basis_generator(c, p, pol, hel, self.p_lin, self.p_circ)
            cols = [bases["f0"] * self.n0, bases["f1"] * self.n1, bases["f2"] * self.n2]
            if self.use_circular_pol:
                cols.append(bases["f3"] * self.n3)
            phi = torch.cat(cols, dim=1)[:, act_idx].double()
            gram += phi.T @ (phi * w)
            w_sum += float(w.sum().item())
        gram /= max(w_sum, 1e-12)

        evals, evecs = torch.linalg.eigh(gram)
        inv_sqrt = 1.0 / torch.sqrt(torch.clamp(evals, min=1e-6) + damping)
        W_act = evecs * inv_sqrt[None, :]

        e0 = torch.zeros(D_act, device=device, dtype=torch.float64)
        e0[0] = 1.0
        y_init_act = torch.linalg.solve(W_act, e0)

        W_full = torch.zeros((D_tot, D_tot), device=device, dtype=torch.float32)
        idx_r, idx_c = torch.meshgrid(act_idx, act_idx, indexing="ij")
        W_full[idx_r, idx_c] = W_act.float()

        y_init_full = torch.zeros(D_tot, device=device, dtype=torch.float32)
        y_init_full[act_idx] = y_init_act.float()

        nn.init.zeros_(self.final_linear.weight)
        self.final_linear.bias.data.copy_(y_init_full)
        self.preconditioner.set_matrix_preconditioner(W_full)

    def combine_coeffs_and_bases(self, coeffs, jpac_bases_dict):
        sz = self.num_moments_per_alpha
        h0 = coeffs[:, :sz]
        h1 = coeffs[:, sz : 2 * sz]
        h2 = coeffs[:, 2 * sz : 3 * sz]

        f_dr_0 = torch.sum(h0 * (jpac_bases_dict["f0"] * self.n0), dim=1, keepdim=True)
        f_dr_1 = torch.sum(h1 * (jpac_bases_dict["f1"] * self.n1), dim=1, keepdim=True)
        f_dr_2 = torch.sum(h2 * (jpac_bases_dict["f2"] * self.n2), dim=1, keepdim=True)

        density_ratio = f_dr_0 + f_dr_1 + f_dr_2
        if self.use_circular_pol:
            h3 = coeffs[:, 3 * sz :]
            density_ratio = density_ratio + torch.sum(
                h3 * (jpac_bases_dict["f3"] * self.n3), dim=1, keepdim=True
            )
        return density_ratio

    def forward_manifold(self, scaled_deps, u_hat, v_hat, helicity=None):
        jpac_bases_dict = self.basis_generator.forward_manifold(
            u_hat, v_hat, helicity=helicity, p_gamma_lin=self.p_lin, p_gamma_circ=self.p_circ
        )
        coeffs = self.dependent_mlp(scaled_deps)
        return self.combine_coeffs_and_bases(coeffs, jpac_bases_dict), coeffs

    def forward_precomputed(self, scaled_deps, jpac_bases_dict):
        coeffs = self.dependent_mlp(scaled_deps)
        return self.combine_coeffs_and_bases(coeffs, jpac_bases_dict), coeffs

    def forward(self, x_reco):
        scaled_mass = x_reco[:, : self.num_dependents]
        cos_theta = x_reco[:, self.num_dependents]
        phi = x_reco[:, self.num_dependents + 1]
        pol_phi = x_reco[:, self.num_dependents + 2]
        helicity = x_reco[:, self.num_dependents + 3] if self.use_circular_pol else None

        jpac_bases_dict = self.basis_generator(
            cos_theta, phi, pol_phi, helicity, self.p_lin, self.p_circ
        )
        coeffs = self.dependent_mlp(scaled_mass)
        return self.combine_coeffs_and_bases(coeffs, jpac_bases_dict), None
