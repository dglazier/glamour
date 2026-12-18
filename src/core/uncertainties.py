import copy
import math
import time
import numpy as np
import torch
import torch.optim as optim

from src.data.dataset import AussieStep1Dataset, AussieStep2Dataset, FastTensorDataLoader
from src.core.trainer import Step1Trainer, Step2AussieTrainer, compute_adaptive_batch_and_ema
from src.utils.diagnostics import (
    extract_normalized_moment_grid,
    extract_raw_moment_grid,
    get_fixed_secondary_dependents,
    should_integrate_secondary,
)


def _estimate_axis_bandwidth(
    unfolder_model,
    dep_scaler,
    args,
    device,
    axis_idx=0,
    axis_min=0.28,
    axis_max=2.0,
    fixed_deps=None,
    n_pts=100,
):
    grid = np.linspace(axis_min, axis_max, n_pts, dtype=np.float32)
    deps = np.zeros((n_pts, args.num_dependents), dtype=np.float32)
    if fixed_deps is not None:
        for j in range(args.num_dependents):
            deps[:, j] = fixed_deps[j]
    deps[:, axis_idx] = grid
    scaled_deps = dep_scaler.transform(deps)
    t_deps = torch.from_numpy(scaled_deps).to(device)

    trunk_layers = list(unfolder_model.dependent_mlp.children())[:-2]
    with torch.no_grad():
        h = t_deps
        for layer in trunk_layers:
            h = layer(h)
        psi = torch.cat([h, torch.ones((h.size(0), 1), device=device, dtype=h.dtype)], dim=1).double()
        gram = psi.T @ psi
        ridge = 2e-3 * (torch.trace(gram) / max(gram.size(0), 1))
        hat_diag = torch.diagonal(
            psi
            @ torch.linalg.solve(
                gram + ridge * torch.eye(gram.size(0), device=device, dtype=torch.float64), psi.T
            )
        )
        d_eff = float(torch.clamp(hat_diag.sum(), min=4.0, max=float(n_pts)).item())

    span = max(float(axis_max - axis_min), 1e-6)
    bin_width = span / max(n_pts - 1, 1)
    w_eff = span / d_eff
    h_val = max(w_eff / (2.0 * math.sqrt(math.pi)), 0.75 * bin_width)
    return h_val, d_eff


def estimate_effective_mass_bandwidth(
    unfolder_model, dep_scaler, args, device, eval_t_override=None
):
    """
    Estimates the effective kinematic smoothing bandwidth h_m (in GeV) induced
    by the trained Step-2 neural network's hidden representation across the mass grid.
    """
    sec_vals = get_fixed_secondary_dependents(args, eval_t_override=eval_t_override)
    fixed = [0.5 * (args.mass_min + args.mass_max)] + list(sec_vals)
    return _estimate_axis_bandwidth(
        unfolder_model,
        dep_scaler,
        args,
        device,
        axis_idx=0,
        axis_min=args.mass_min,
        axis_max=args.mass_max,
        fixed_deps=fixed,
        n_pts=args.n_bins,
    )


@torch.no_grad()
def compute_analytic_sandwich_uncertainties(
    unfolder_model,
    sim_data,
    real_data,
    dep_scaler,
    args,
    device,
    bandwidth_gev=None,
    chunk_size=8192,
    return_diagnostics=False,
    eval_t_override=None,
):
    """
    Computes full statistical uncertainties on all extracted moments across the mass grid
    (and optional multi-dimensional kinematics such as Mandelstam `t`) using the asymptotically
    exact two-sample Godambe / Huber-White Sandwich Estimator (C. Langenbruch, Eur. Phys. J. C
    82, 393 (2022) [arXiv:1911.01303], Eqs. 17-18 & 34):
        Cov(c(m, t)) = M_resp^{-1} [ Sigma_data + gamma^2 Sigma_sim ] M_resp^{-T},
    where M_resp = sum_{i in MC} k_w(x_i) f_tilde(Omega_reco,i) f_tilde(Omega_true,i)^T
    automatically accounts for both acceptance holes AND AUSSIE detector deconvolution!
    """
    t0 = time.time()
    unfolder_model.eval()

    integrate_sec = should_integrate_secondary(args, eval_t_override=eval_t_override)
    ref_sec_vals = get_fixed_secondary_dependents(args, eval_t_override=eval_t_override)
    sec_vals = [] if integrate_sec else ref_sec_vals
    mid_mass = 0.5 * (args.mass_min + args.mass_max)
    fixed_ref = [mid_mass] + list(ref_sec_vals)

    if bandwidth_gev is not None and bandwidth_gev > 0:
        h_m = float(bandwidth_gev)
        d_eff = (args.mass_max - args.mass_min) / (2.0 * math.sqrt(math.pi) * h_m)
    else:
        h_m, d_eff = estimate_effective_mass_bandwidth(
            unfolder_model, dep_scaler, args, device, eval_t_override=eval_t_override
        )

    sec_bandwidths = []
    for j in range(len(sec_vals)):
        ax = j + 1
        lo_ax = float(np.min(sim_data["dependents"][:, ax]))
        hi_ax = float(np.max(sim_data["dependents"][:, ax]))
        h_ax, _ = _estimate_axis_bandwidth(
            unfolder_model,
            dep_scaler,
            args,
            device,
            axis_idx=ax,
            axis_min=lo_ax,
            axis_max=hi_ax,
            fixed_deps=fixed_ref,
            n_pts=64,
        )
        # Ensure sufficient local slice statistics in 2D/multi-D kernel
        h_ax = max(h_ax, 0.08 * max(hi_ax - lo_ax, 1e-4))
        sec_bandwidths.append(h_ax)

    mass_grid, raw_grid_coeffs = extract_raw_moment_grid(
        unfolder_model, dep_scaler, args, device, eval_t_override=eval_t_override
    )
    m_grid_t = torch.from_numpy(mass_grid.flatten()).to(device=device, dtype=torch.float32)  # (B_m,)
    B_m = m_grid_t.numel()

    valid_mask = unfolder_model.preconditioner.valid_mask > 0.5
    active_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)  # (D_act,)
    D_act = active_idx.numel()

    M_resp = torch.zeros((B_m, D_act * D_act), device=device, dtype=torch.float64)
    Sigma_data = torch.zeros((B_m, D_act * D_act), device=device, dtype=torch.float64)
    Sigma_sim = torch.zeros((B_m, D_act * D_act), device=device, dtype=torch.float64)
    b_data = torch.zeros((B_m, D_act), device=device, dtype=torch.float64)
    b_sim = torch.zeros((B_m, D_act), device=device, dtype=torch.float64)
    G_mass = torch.zeros((B_m, B_m), device=device, dtype=torch.float64)
    Y_real = torch.zeros(B_m, device=device, dtype=torch.float64)
    Y_sim_r2 = torch.zeros(B_m, device=device, dtype=torch.float64)

    def _compute_active_dual_basis(cos_th_t, phi_t, pol_phi_t, hel_t):
        bases = unfolder_model.basis_generator(
            cos_th_t, phi_t, pol_phi_t, hel_t, unfolder_model.p_lin, unfolder_model.p_circ
        )
        cols = [
            bases["f0"] * unfolder_model.n0,
            bases["f1"] * unfolder_model.n1,
            bases["f2"] * unfolder_model.n2,
        ]
        if unfolder_model.use_circular_pol:
            cols.append(bases["f3"] * unfolder_model.n3)
        full_dual = torch.cat(cols, dim=1)
        return full_dual[:, active_idx]

    def _compute_sec_kernel_factor(deps_np_slice):
        if not sec_vals:
            return None
        sec_exp = np.zeros(len(deps_np_slice), dtype=np.float32)
        for j, (t0_val, h_j) in enumerate(zip(sec_vals, sec_bandwidths)):
            diff = (deps_np_slice[:, j + 1] - t0_val) / h_j
            sec_exp += -0.5 * (diff * diff)
        return torch.from_numpy(np.exp(sec_exp)).to(device=device, dtype=torch.float32)

    # 1. Stream over Real Data events (reconstructed space; O(chunk_size) memory for 100M+ events)
    # Supports distinct `var_weights` (original signed sWeights) when training used converted drWeights
    # (Glazier & Tyson 2025, Section 2.2; Nachman & Thaler 2020; Langenbruch 2022).
    n_real = len(real_data["weights"])
    real_deps_np = real_data["dependents"]
    real_var_w_np = real_data.get("var_weights", real_data["weights"])
    for s in range(0, n_real, chunk_size):
        e = min(s + chunk_size, n_real)
        m_c = torch.as_tensor(real_deps_np[s:e, 0], dtype=torch.float32, device=device)
        w_c = torch.as_tensor(real_data["weights"][s:e], dtype=torch.float32, device=device)
        vw_c = torch.as_tensor(real_var_w_np[s:e], dtype=torch.float32, device=device)
        sec_k = _compute_sec_kernel_factor(real_deps_np[s:e])
        if sec_k is not None:
            w_c = w_c * sec_k
            vw_c = vw_c * sec_k

        cos_c = torch.as_tensor(real_data["cos_th"][s:e], dtype=torch.float32, device=device)
        phi_c = torch.as_tensor(real_data["phi"][s:e], dtype=torch.float32, device=device)
        pol_c = torch.as_tensor(real_data["pol_phi"][s:e], dtype=torch.float32, device=device)
        hel_c = (
            torch.as_tensor(real_data["helicity"][s:e], dtype=torch.float32, device=device)
            if real_data["helicity"] is not None
            else None
        )

        phi_act = _compute_active_dual_basis(cos_c, phi_c, pol_c, hel_c)
        ker = torch.exp(-0.5 * ((m_c[:, None] - m_grid_t[None, :]) / h_m).square())
        k_w = ker * w_c[:, None]
        k_vw = ker * vw_c[:, None]
        Y_real += k_w.double().sum(dim=0)
        b_data += (k_w.T @ phi_act).double()
        G_mass += (k_vw.T @ k_vw).double()

        phi_outer = (phi_act[:, :, None] * phi_act[:, None, :]).reshape(-1, D_act * D_act)
        Sigma_data += ((k_vw.square().T) @ phi_outer).double()

    # 2. Stream over Accepted Simulation events (O(chunk_size) memory; scales per chunk!)
    unfold_truth = bool(sim_data.get("has_truth_branches", False)) and not (
        getattr(args, "step2_loss", "").lower() == "mse"
        and getattr(args, "mse_eval_space", "reco").lower() == "reco"
    )
    n_sim = len(sim_data["weights"])
    sim_reco_deps_np = sim_data["dependents"]
    sim_unfold_deps_np = sim_data["true_dependents"] if unfold_truth else sim_data["dependents"]
    sim_var_w_np = sim_data.get("var_weights", sim_data["weights"])

    for s in range(0, n_sim, chunk_size):
        e = min(s + chunk_size, n_sim)
        m_c = torch.as_tensor(sim_reco_deps_np[s:e, 0], dtype=torch.float32, device=device)
        w_c = torch.as_tensor(sim_data["weights"][s:e], dtype=torch.float32, device=device)
        vw_c = torch.as_tensor(sim_var_w_np[s:e], dtype=torch.float32, device=device)
        sec_k = _compute_sec_kernel_factor(sim_reco_deps_np[s:e])
        if sec_k is not None:
            w_c = w_c * sec_k
            vw_c = vw_c * sec_k

        scaled_chunk = dep_scaler.transform(sim_unfold_deps_np[s:e])
        deps_c = torch.as_tensor(scaled_chunk, dtype=torch.float32, device=device)
        cos_r = torch.as_tensor(sim_data["cos_th"][s:e], dtype=torch.float32, device=device)
        phi_r = torch.as_tensor(sim_data["phi"][s:e], dtype=torch.float32, device=device)
        pol_r = torch.as_tensor(sim_data["pol_phi"][s:e], dtype=torch.float32, device=device)
        hel_r = (
            torch.as_tensor(sim_data["helicity"][s:e], dtype=torch.float32, device=device)
            if sim_data["helicity"] is not None
            else None
        )
        phi_reco_act = _compute_active_dual_basis(cos_r, phi_r, pol_r, hel_r)

        if unfold_truth:
            cos_t = torch.as_tensor(sim_data["true_cos_th"][s:e], dtype=torch.float32, device=device)
            phi_t = torch.as_tensor(sim_data["true_phi"][s:e], dtype=torch.float32, device=device)
            pol_t = torch.as_tensor(sim_data["true_pol_phi"][s:e], dtype=torch.float32, device=device)
            hel_t = (
                torch.as_tensor(sim_data["true_helicity"][s:e], dtype=torch.float32, device=device)
                if sim_data["true_helicity"] is not None
                else None
            )
            phi_true_act = _compute_active_dual_basis(cos_t, phi_t, pol_t, hel_t)
        else:
            phi_true_act = phi_reco_act

        coeffs_c = unfolder_model.dependent_mlp(deps_c)[:, active_idx]
        r2_c = torch.clamp(torch.sum(coeffs_c * phi_true_act, dim=1), min=0.0)

        ker = torch.exp(-0.5 * ((m_c[:, None] - m_grid_t[None, :]) / h_m).square())
        k_w = ker * w_c[:, None]
        k_vw_r2 = (ker * vw_c[:, None]) * r2_c[:, None]
        k_w_r2 = k_w * r2_c[:, None]
        Y_sim_r2 += k_w_r2.double().sum(dim=0)
        b_sim += (k_w_r2.T @ phi_reco_act).double()

        resp_outer = (phi_reco_act[:, :, None] * phi_true_act[:, None, :]).reshape(-1, D_act * D_act)
        reco_outer = (
            resp_outer
            if not unfold_truth
            else (phi_reco_act[:, :, None] * phi_reco_act[:, None, :]).reshape(-1, D_act * D_act)
        )
        M_resp += (k_w.T @ resp_outer).double()
        Sigma_sim += ((k_vw_r2.square().T) @ reco_outer).double()

    # Cross-mass correlation & Satterthwaite effective independent mass DOF nu_eff
    diag_g = torch.sqrt(torch.clamp(torch.diagonal(G_mass), min=1e-12))
    R_mass = G_mass / (diag_g[:, None] * diag_g[None, :])
    nu_eff = float((B_m ** 2) / max(torch.sum(R_mass ** 2).item(), 1.0))

    # Acceptance / Deconvolution response conditioning at central mass bin via SVD
    mid_b = B_m // 2
    M_mid = M_resp[mid_b].reshape(D_act, D_act)
    row_s = torch.sqrt(torch.clamp(torch.linalg.norm(M_mid, dim=1), min=1e-12))
    col_s = torch.sqrt(torch.clamp(torch.linalg.norm(M_mid, dim=0), min=1e-12))
    M_norm = M_mid / torch.clamp(torch.abs(torch.diagonal(M_mid)).mean(), min=1e-12)
    svals_mid = torch.linalg.svdvals(M_mid / (row_s[:, None] * col_s[None, :]))
    acc_min_eig = float(svals_mid.min().item())
    acc_cond = float((svals_mid.max() / torch.clamp(svals_mid.min(), min=1e-15)).item())
    _ = M_norm

    # 3. Solve Godambe sandwich covariance & data-driven score pulls at each mass point m_b
    D_tot = unfolder_model.total_moment_nodes
    uncertainties = np.zeros((B_m, D_tot), dtype=np.float32)
    data_pulls = np.zeros((B_m, D_act), dtype=np.float32)
    active_idx_np = active_idx.cpu().numpy()

    eye_d = torch.eye(D_act, device=device, dtype=torch.float64)
    for b in range(B_m):
        M_b = M_resp[b].reshape(D_act, D_act)
        yield_ratio = float((Y_real[b] / torch.clamp(Y_sim_r2[b], min=1e-12)).item())
        S_b = Sigma_data[b].reshape(D_act, D_act) + (yield_ratio ** 2) * Sigma_sim[b].reshape(D_act, D_act)

        score_res = b_data[b] - yield_ratio * b_sim[b]
        score_se = torch.sqrt(torch.clamp(torch.diagonal(S_b), min=1e-12))
        data_pulls[b] = (score_res / score_se).cpu().numpy().astype(np.float32)

        reg = 1e-4 * max(float(torch.abs(torch.diagonal(M_b)).mean().item()), 1e-8)
        M_reg = M_b + reg * eye_d
        M_inv_S = torch.linalg.solve(M_reg, S_b)
        cov_c = torch.linalg.solve(M_reg, M_inv_S.T)

        c0_val = yield_ratio * float(raw_grid_coeffs[b, 0])
        if abs(c0_val) < 1e-8:
            c0_val = 1e-8

        h_act = torch.tensor(
            raw_grid_coeffs[b, active_idx_np] / max(abs(float(raw_grid_coeffs[b, 0])), 1e-8),
            device=device,
            dtype=torch.float64,
        )
        J_b = eye_d.clone()
        J_b[:, 0] -= h_act
        J_b[0, :] = 0.0
        J_b = J_b / c0_val

        cov_h = J_b @ cov_c @ J_b.T
        var_diag = torch.clamp(torch.diagonal(cov_h), min=0.0).sqrt().cpu().numpy()
        uncertainties[b, active_idx_np] = var_diag.astype(np.float32)

    dyn_pulls = data_pulls[:, 1:]
    pull_rms = float(np.sqrt(np.mean(dyn_pulls ** 2)))
    frac_gt_3sig = float(np.mean(np.abs(dyn_pulls) > 3.0))

    dt = time.time() - t0
    if integrate_sec:
        sec_info = " | sec-integrated"
    elif sec_vals:
        sec_info = f" | t={sec_vals[0]:.3f} (h_t={sec_bandwidths[0]:.3f})"
    else:
        sec_info = ""
    resp_tag = "Deconv M_resp" if unfold_truth else "M_acc"
    print(
        f"    [UNCERTAINTY] Godambe Sandwich Estimator (Langenbruch 2022) | "
        f"Kernel h_m: {h_m * 1000.0:.1f} MeV{sec_info} | Mass nu_eff: {nu_eff:.1f}"
    )
    print(
        f"    [RESPONSE]    {resp_tag} SVD Cond: {acc_cond:.1f} (min_sv: {acc_min_eig:.3e}) | "
        f"Truth-Free Data Score Pull RMS: {pull_rms:.2f} (>3sig: {frac_gt_3sig * 100.0:.1f}%)"
    )
    print(f"    [UNCERTAINTY] Completed across {B_m} mass points in {dt:.2f}s.")

    if return_diagnostics:
        diag = {
            "h_m_gev": float(h_m),
            "integrated_secondary": bool(integrate_sec),
            "sec_bandwidths": [float(x) for x in sec_bandwidths],
            "eval_sec_vals": [float(x) for x in sec_vals],
            "unfold_truth": bool(unfold_truth),
            "d_eff_nn": float(d_eff),
            "nu_eff": float(nu_eff),
            "acc_cond": float(acc_cond),
            "acc_min_eig": float(acc_min_eig),
            "truth_free_pull_rms": float(pull_rms),
            "truth_free_frac_gt_3sig": float(frac_gt_3sig),
        }
        return uncertainties, diag
    return uncertainties


def compute_warmstart_bootstrap_uncertainties(
    base_classifier,
    base_unfolder,
    sim_classifier_inputs,
    real_classifier_inputs,
    scaled_sim_deps,
    sim_weights,
    real_weights,
    dep_scaler,
    args,
    device,
    n_bootstraps=16,
    boot_epochs_s1=6,
    boot_epochs_s2=8,
    sim_true_inputs=None,
    scaled_true_deps=None,
    eval_t_override=None,
):
    """
    In-Memory Warm-Started Poisson Bootstrap Uncertainty Estimator.
    Note: Short warm-start fine-tuning can underestimate variance due to local
    basin trapping; prefer `compute_analytic_sandwich_uncertainties` for calibrated,
    asymptotically exact Godambe uncertainties in ~3s.
    """
    t0 = time.time()
    print(
        f"    [UNCERTAINTY] Running {n_bootstraps} Warm-Started Poisson Bootstrap replicas "
        f"(S1={boot_epochs_s1} ep, S2={boot_epochs_s2} ep)..."
    )
    rng = np.random.default_rng(getattr(args, "seed", 42) + 999)
    n_sim = len(sim_weights)
    n_real = len(real_weights)

    replica_moments = []

    for rep in range(n_bootstraps):
        rep_t0 = time.time()
        p_sim = rng.poisson(1.0, size=n_sim).astype(np.float32)
        p_real = rng.poisson(1.0, size=n_real).astype(np.float32)

        w_sim_rep = sim_weights * p_sim
        w_real_rep = real_weights * p_real

        if np.sum(w_sim_rep) <= 0 or np.sum(w_real_rep) <= 0:
            continue

        s1_ds = AussieStep1Dataset(
            sim_classifier_inputs, real_classifier_inputs, w_sim=w_sim_rep, w_real=w_real_rep
        )
        eff_bs1, _ = compute_adaptive_batch_and_ema(
            len(s1_ds), args.dnn_batch_size, boot_epochs_s1, 0.90
        )
        s1_loader = FastTensorDataLoader(s1_ds, batch_size=eff_bs1, shuffle=True)

        clf_rep = copy.deepcopy(base_classifier).to(device)
        if hasattr(clf_rep, "smearing_corrector"):
            clf_rep.smearing_corrector = None
        if hasattr(clf_rep, "base_score_corrector"):
            clf_rep.base_score_corrector = None
        for p in clf_rep.parameters():
            p.requires_grad_(True)

        param_groups = (
            clf_rep.build_optimizer_param_groups(args.lr_step1 * 0.8)
            if hasattr(clf_rep, "build_optimizer_param_groups")
            else clf_rep.parameters()
        )
        opt1 = optim.AdamW(param_groups, lr=args.lr_step1 * 0.8, weight_decay=1e-5)
        t1 = Step1Trainer(
            clf_rep,
            opt1,
            device,
            total_epochs=boot_epochs_s1,
            ema_decay=0.90,
            loss_type=getattr(args, "effective_step1_loss", getattr(args, "step1_loss", "bce")),
        )
        for _ in range(boot_epochs_s1):
            t1.train_epoch(s1_loader)
        t1.ema.copy_to(clf_rep)
        clf_rep.eval()
        if (
            getattr(args, "enable_stage1_deconv", False)
            and not getattr(args, "no_stage1_deconv", False)
            and hasattr(clf_rep, "fit_stage1_smearing_deconvolution")
        ):
            clf_rep.fit_stage1_smearing_deconvolution(
                sim_classifier_inputs,
                w_sim_rep,
                real_classifier_inputs,
                w_real_rep,
                device,
                verbose=False,
            )

        s2_ds = AussieStep2Dataset(
            sim_classifier_inputs,
            scaled_sim_deps,
            jpac_bases_dict=None,
            sample_weights=w_sim_rep,
            Z_true_sim=sim_true_inputs,
            true_dependents_sim=scaled_true_deps,
        )
        eff_bs2, _ = compute_adaptive_batch_and_ema(
            len(s2_ds), args.unfolder_batch_size, boot_epochs_s2, 0.90
        )
        s2_loader = FastTensorDataLoader(s2_ds, batch_size=eff_bs2, shuffle=True)

        unf_rep = copy.deepcopy(base_unfolder).to(device)
        opt2 = optim.AdamW(unf_rep.parameters(), lr=args.lr_step2 * 0.8, weight_decay=1e-6)
        t2 = Step2AussieTrainer(
            clf_rep,
            unf_rep,
            opt2,
            device,
            loss_type=args.step2_loss,
            kernel_scale=args.kernel_scale,
            total_epochs=boot_epochs_s2,
            positivity_weight=args.positivity_weight,
            ema_decay=0.90,
            has_truth_branches=getattr(args, "has_truth_branches", False),
            mse_eval_space=getattr(args, "mse_eval_space", "reco"),
        )
        for _ in range(boot_epochs_s2):
            t2.train_epoch(s2_loader)
        t2.ema.copy_to(unf_rep)

        _, moms_rep = extract_normalized_moment_grid(
            unf_rep, dep_scaler, args, device, eval_t_override=eval_t_override
        )
        replica_moments.append(moms_rep)
        print(
            f"      Replica {rep + 1:02d}/{n_bootstraps} complete ({time.time() - rep_t0:.1f}s)"
        )

    stack = np.stack(replica_moments, axis=0)
    uncertainties = np.std(stack, axis=0, ddof=1).astype(np.float32)
    uncertainties[:, 0] = 0.0
    print(f"    [UNCERTAINTY] Bootstrap completed in {time.time() - t0:.1f}s.")
    return uncertainties
