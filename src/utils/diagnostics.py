import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
from src.utils.extraction import save_extracted_moments


def get_K_L(L):
    return np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))


def compute_chi2(ml_mass, ml_val, truth_mass, truth_val):
    if len(truth_mass) < 2 or len(ml_mass) < 2:
        return 0.0

    ml_interp = np.interp(truth_mass, ml_mass, ml_val)
    residuals = ml_interp - truth_val
    return float(np.mean(residuals ** 2))


def get_fixed_secondary_dependents(args, eval_t_override=None):
    """
    Returns fixed physical values for secondary conditional variables (columns 1..nd-1, e.g. `t`)
    when evaluating a 1D mass slice from a multi-dimensional unfolder.
    """
    nd = int(getattr(args, "num_dependents", 1))
    if nd <= 1:
        return []
    defaults = list(getattr(args, "default_secondary_deps", [0.0] * (nd - 1)))
    while len(defaults) < nd - 1:
        defaults.append(0.0)
    if eval_t_override is not None:
        defaults[0] = float(eval_t_override)
    elif getattr(args, "eval_t", None) is not None:
        defaults[0] = float(args.eval_t)
    return defaults[: nd - 1]


def should_integrate_secondary(args, eval_t_override=None) -> bool:
    """
    Returns True when top-level 1D mass extraction from a multi-dimensional unfolder
    (num_dependents >= 2, e.g. `(M, t)`) should integrate unnormalized moments over
    secondary variables rather than evaluating at a single fixed mean value `<t>`.
    """
    nd = int(getattr(args, "num_dependents", 1))
    if nd <= 1:
        return False
    if eval_t_override is not None or getattr(args, "eval_t", None) is not None:
        return False
    return not bool(getattr(args, "no_integrate_secondary", False))


def extract_raw_moment_grid(
    unfolder_model, dep_scaler, args, device, eval_t_override=None
):
    """
    Evaluates unnormalized Step-2 physical moment coefficients `c^alpha_{LM}(m)` across the
    kinematic mass grid:
      - For 1D kinematics or explicit conditional slices (`eval_t_override` / `--eval_t`),
        evaluates `dependent_mlp` at fixed secondary coordinates.
      - For top-level marginal extraction on multi-dimensional kinematics (`(M, t, ...)`),
        integrates the unnormalized intensity moments `c^alpha_{LM}(M, t, ...)` over the
        secondary phase space via 16-point Gauss-Legendre quadrature (2D) or weighted MC
        generator quadrature (3D+) prior to H^0_{00}(M) normalization, eliminating nonlinear-t
        Jensen bias.
    """
    unfolder_model.eval()
    b_m = int(args.n_bins)
    nd = int(args.num_dependents)
    mass_grid = np.linspace(args.mass_min, args.mass_max, b_m, dtype=np.float32).reshape(-1, 1)

    if not should_integrate_secondary(args, eval_t_override=eval_t_override):
        extraction_deps = np.zeros((b_m, nd), dtype=np.float32)
        extraction_deps[:, 0] = mass_grid[:, 0]
        sec_vals = get_fixed_secondary_dependents(args, eval_t_override=eval_t_override)
        for j, val in enumerate(sec_vals):
            extraction_deps[:, j + 1] = val
        scaled_deps = dep_scaler.transform(extraction_deps)
        with torch.no_grad():
            raw_coeffs = (
                unfolder_model.dependent_mlp(torch.from_numpy(scaled_deps).to(device))
                .cpu()
                .numpy()
            )
        return mass_grid, raw_coeffs

    sec_bounds = getattr(args, "secondary_bounds", None)
    if nd == 2:
        if sec_bounds and len(sec_bounds) >= 1:
            t_lo, t_hi = float(sec_bounds[0][0]), float(sec_bounds[0][1])
        else:
            t_lo, t_hi = 0.0, 1.0
        tn, tw = np.polynomial.legendre.leggauss(16)
        sec_pts = (0.5 * (t_lo + t_hi) + 0.5 * (t_hi - t_lo) * tn).reshape(-1, 1).astype(np.float32)
        sec_w = (0.5 * tw).astype(np.float64)
    else:
        mc_pts = getattr(args, "secondary_mc_samples", None)
        mc_w = getattr(args, "secondary_mc_weights", None)
        if mc_pts is not None and len(mc_pts) > 0:
            sec_pts = np.asarray(mc_pts, dtype=np.float32)
            raw_w = (
                np.asarray(mc_w, dtype=np.float64)
                if mc_w is not None and len(mc_w) == len(sec_pts)
                else np.ones(len(sec_pts), dtype=np.float64)
            )
            w_sum = float(np.sum(raw_w))
            sec_w = raw_w / max(w_sum, 1e-12)
        else:
            sec_vals = get_fixed_secondary_dependents(args)
            sec_pts = np.asarray([sec_vals], dtype=np.float32)
            sec_w = np.array([1.0], dtype=np.float64)

    n_q = len(sec_pts)
    grid_full = np.empty((b_m * n_q, nd), dtype=np.float32)
    grid_full[:, 0] = np.repeat(mass_grid[:, 0], n_q)
    grid_full[:, 1:] = np.tile(sec_pts, (b_m, 1))
    scaled_full = dep_scaler.transform(grid_full)

    out_chunks = []
    with torch.no_grad():
        for s in range(0, len(scaled_full), 16384):
            tb = torch.from_numpy(scaled_full[s : s + 16384]).to(device)
            out_chunks.append(unfolder_model.dependent_mlp(tb).cpu().numpy())
    pred_3d = np.concatenate(out_chunks, axis=0).reshape(b_m, n_q, -1).astype(np.float64)
    raw_coeffs = np.sum(pred_3d * sec_w[None, :, None], axis=1).astype(np.float32)
    return mass_grid, raw_coeffs


def extract_normalized_moment_grid(
    unfolder_model, dep_scaler, args, device, eval_t_override=None
):
    """
    Evaluates the continuous Step-2 unfolder across the kinematic mass grid (at fixed secondary
    dependents when evaluating a conditional slice, or integrated over secondary variables for
    top-level multi-D extraction), normalizes pointwise by H^0_{00}(m), applies the Toy C++ H^1
    sign convention, and masks M=0 for alpha=2,3.
    """
    mass_grid, predicted_coefficients = extract_raw_moment_grid(
        unfolder_model, dep_scaler, args, device, eval_t_override=eval_t_override
    )
    predicted_coefficients = predicted_coefficients.copy()

    h00_vals = predicted_coefficients[:, 0].reshape(-1, 1)
    safe_h00 = np.where(np.abs(h00_vals) < 1e-6, 1e-6 * np.where(h00_vals >= 0, 1.0, -1.0), h00_vals)
    predicted_coefficients = predicted_coefficients / safe_h00

    sz = unfolder_model.num_moments_per_alpha
    predicted_coefficients[:, sz : 2 * sz] *= -1.0

    idx = 0
    for L in range(args.l_max + 1):
        for M in range(0, L + 1):
            if M == 0:
                predicted_coefficients[:, 2 * sz + idx] = 0.0
                if args.use_circular_pol:
                    predicted_coefficients[:, 3 * sz + idx] = 0.0
            idx += 1

    return mass_grid, predicted_coefficients


def _load_truth_dataframe(truth_path):
    with open(truth_path) as tf:
        first_data = next(l for l in tf if l.strip() and not l.startswith("#")).split()
    ncol = len(first_data)
    base_cols = ["Bin_ID", "Mass_Min", "Mass_Max", "Mass_Center", "L", "M", "Moment", "H0", "H1", "H2"]
    if ncol == 11:
        truth_cols = base_cols + ["H3"]
    elif ncol == 13:
        truth_cols = base_cols + ["h0", "h1", "h2"]
    elif ncol >= 14:
        truth_cols = base_cols + ["H3", "h0", "h1", "h2", "h3"][: ncol - 10]
    else:
        truth_cols = base_cols[:ncol]
    return pd.read_csv(truth_path, sep=r"\s+", comment="#", names=truth_cols)


def compute_truth_chi2_tracker(
    unfolder_model, dep_scaler, args, device, truth_path_override=None, eval_t_override=None
):
    truth_path = truth_path_override if truth_path_override is not None else args.truth_moments
    if not truth_path or not os.path.exists(truth_path):
        return 0.0

    mass_grid, predicted_coefficients = extract_normalized_moment_grid(
        unfolder_model, dep_scaler, args, device, eval_t_override=eval_t_override
    )

    ml_dict = {}
    keys = []
    num_alphas = 4 if args.use_circular_pol else 3
    for alpha in range(num_alphas):
        for L in range(args.l_max + 1):
            for M in range(0, L + 1):
                keys.append((alpha, L, M))

    for node_idx, (alpha, L, M) in enumerate(keys):
        if M == 0 and alpha in (2, 3):
            ml_dict[(alpha, L, M)] = np.zeros_like(mass_grid[:, 0])
        else:
            ml_dict[(alpha, L, M)] = predicted_coefficients[:, node_idx]

    df_truth_full = _load_truth_dataframe(truth_path)
    max_truth_l = int(df_truth_full["L"].max()) if not df_truth_full.empty else args.l_max

    if args.mass_min is not None and args.mass_max is not None:
        df_truth = df_truth_full[
            (df_truth_full["Mass_Center"] >= args.mass_min)
            & (df_truth_full["Mass_Center"] <= args.mass_max)
        ]
    else:
        df_truth = df_truth_full

    total_chi2 = 0.0
    valid_moments = 0

    for alpha in range(num_alphas):
        col_name = f"H{alpha}"
        if col_name not in df_truth.columns and alpha == 3:
            continue
        for L in range(args.l_max + 1):
            for M in range(0, L + 1):
                if alpha in (2, 3) and M == 0:
                    continue
                if alpha == 0 and L == 0 and M == 0:
                    continue

                truth_data = df_truth[(df_truth["L"] == L) & (df_truth["M"] == M)]
                if truth_data.empty:
                    if L > max_truth_l:
                        # High-L over-expansion test: true physics moments above max_truth_l are 0.0
                        truth_mass = mass_grid[:, 0]
                        truth_y = np.zeros_like(truth_mass)
                    else:
                        continue
                else:
                    truth_mass = truth_data["Mass_Center"].values
                    truth_y = truth_data[col_name].values * (1.0 / get_K_L(L))

                ml_val = ml_dict[(alpha, L, M)]
                chi2 = compute_chi2(mass_grid[:, 0], ml_val, truth_mass, truth_y)
                total_chi2 += chi2
                valid_moments += 1

    return total_chi2 / max(valid_moments, 1)


def _build_angular_midpoint_grid(n_bins=48):
    cos_edges = np.linspace(-1.0, 1.0, n_bins + 1, dtype=np.float32)
    phi_edges = np.linspace(-np.pi, np.pi, n_bins + 1, dtype=np.float32)
    pol_edges = np.linspace(-np.pi, np.pi, n_bins + 1, dtype=np.float32)

    cos_centers = 0.5 * (cos_edges[:-1] + cos_edges[1:])
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    pol_centers = 0.5 * (pol_edges[:-1] + pol_edges[1:])
    return cos_centers, phi_centers, pol_centers


def _eval_grid_in_chunks(model, inputs_np, device, is_step1=False, chunk_size=32768):
    out_chunks = []
    with torch.no_grad():
        for start in range(0, len(inputs_np), chunk_size):
            t_in = torch.from_numpy(inputs_np[start : start + chunk_size]).to(device)
            if is_step1:
                logits = model(t_in)
                r = torch.clamp(torch.exp(logits), max=100.0).cpu().numpy().flatten()
            else:
                r_t, _ = model(t_in)
                r = r_t.cpu().numpy().flatten()
            out_chunks.append(r)
    return np.concatenate(out_chunks, axis=0)


def compute_step1_step2_marginal_chi2(step1_model, step2_model, mass_val, dep_scaler, args, device):
    step1_model.eval()
    step2_model.eval()

    N_bins = 48
    cos_c, phi_c, pol_c = _build_angular_midpoint_grid(N_bins)
    C, P, PP = np.meshgrid(cos_c, phi_c, pol_c, indexing="ij")

    flat_cos = C.flatten()
    flat_phi = P.flatten()
    flat_pol = PP.flatten()

    num_deps = getattr(args, "num_dependents", 1)
    raw_deps = np.zeros((len(flat_cos), num_deps), dtype=np.float32)
    raw_deps[:, 0] = mass_val
    for j, val in enumerate(get_fixed_secondary_dependents(args)):
        raw_deps[:, j + 1] = val
    scaled_deps = dep_scaler.transform(raw_deps)

    angle_cols = [flat_cos, flat_phi, flat_pol]
    if getattr(args, "use_circular_pol", False):
        angle_cols.append(np.ones_like(flat_cos))
    angles = np.column_stack(angle_cols).astype(np.float32)
    inputs = np.hstack([scaled_deps, angles]).astype(np.float32)

    ratio_1 = _eval_grid_in_chunks(step1_model, inputs, device, is_step1=True)
    ratio_2 = _eval_grid_in_chunks(step2_model, inputs, device, is_step1=False)

    ratio_1_3d = ratio_1.reshape((N_bins, N_bins, N_bins))
    ratio_2_3d = ratio_2.reshape((N_bins, N_bins, N_bins))

    proj_cos_1 = np.mean(ratio_1_3d, axis=(1, 2))
    proj_phi_1 = np.mean(ratio_1_3d, axis=(0, 2))
    proj_pol_1 = np.mean(ratio_1_3d, axis=(0, 1))

    proj_cos_2 = np.mean(ratio_2_3d, axis=(1, 2))
    proj_phi_2 = np.mean(ratio_2_3d, axis=(0, 2))
    proj_pol_2 = np.mean(ratio_2_3d, axis=(0, 1))

    mse_cos = np.mean((proj_cos_1 - proj_cos_2) ** 2)
    mse_phi = np.mean((proj_phi_1 - proj_phi_2) ** 2)
    mse_pol = np.mean((proj_pol_1 - proj_pol_2) ** 2)

    return float((mse_cos + mse_phi + mse_pol) / 3.0)


def plot_diagnostic_moments(unfolder_model, dep_scaler, args, device, epoch, out_dir):
    epoch_dir = os.path.join(out_dir, f"epoch_{epoch:03d}")
    os.makedirs(epoch_dir, exist_ok=True)

    mass_grid, predicted_coefficients = extract_normalized_moment_grid(
        unfolder_model, dep_scaler, args, device
    )

    num_alphas = 4 if args.use_circular_pol else 3
    ml_output_path = save_extracted_moments(
        predicted_coefficients, mass_grid, args.l_max, num_alphas, epoch_dir
    )

    current_dir = os.path.dirname(os.path.abspath(__file__))
    plotter_script = os.path.join(current_dir, "plot_moments.py")
    l_scale = getattr(args, "plot_l_scale", "2L+1")

    try:
        plot_cmd = [
            sys.executable,
            plotter_script,
            "--ml_moments",
            ml_output_path,
            "--truth_moments",
            args.truth_moments,
            "--out_dir",
            epoch_dir,
            "--mass_min",
            str(args.mass_min),
            "--mass_max",
            str(args.mass_max),
            "--l_scale",
            str(l_scale),
        ]
        if getattr(args, "even_only", False):
            plot_cmd.append("--even_only")

        subprocess.run(plot_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"    [!] Failed to generate diagnostic moment plots for epoch {epoch}: {e}")


def _shade_acceptance_holes(ax, edges, hole_mask):
    """Shades contiguous 1D acceptance-hole intervals (`hole_mask == True`) in light gray."""
    if hole_mask is None or not np.any(hole_mask):
        return False
    shaded = False
    n = len(hole_mask)
    i = 0
    while i < n:
        if hole_mask[i]:
            j = i + 1
            while j < n and hole_mask[j]:
                j += 1
            ax.axvspan(
                float(edges[i]),
                float(edges[j]),
                color="0.88",
                alpha=0.90,
                zorder=0,
                label="Blind Acc. Hole" if not shaded else None,
            )
            shaded = True
            i = j
        else:
            i += 1
    return shaded


def _binned_weighted_profile(x_vals, y_vals, w_vals, edges, min_events=15):
    """Computes weighted bin averages of `y_vals` across `edges`, returning NaN in empty/hole bins."""
    n_b = len(edges) - 1
    idx = np.clip(np.digitize(x_vals, edges) - 1, 0, n_b - 1)
    in_range = (x_vals >= edges[0]) & (x_vals <= edges[-1])
    idx = idx[in_range]
    yv = y_vals[in_range].astype(np.float64)
    wv = w_vals[in_range].astype(np.float64)
    counts = np.bincount(idx, minlength=n_b)
    w_sum = np.bincount(idx, weights=wv, minlength=n_b)
    wy_sum = np.bincount(idx, weights=wv * yv, minlength=n_b)
    out = np.full(n_b, np.nan, dtype=np.float64)
    valid = (counts >= min_events) & (w_sum > 1e-12)
    out[valid] = wy_sum[valid] / w_sum[valid]
    return out


def plot_density_projections(
    model,
    model_type,
    epoch,
    mass_val,
    dep_scaler,
    args,
    device,
    out_dir="diagnostics",
    ref_step1_model=None,
    sim_data=None,
):
    """
    Plots 1D marginal angular density ratio projections R(cos theta), R(phi), R(Phi):
      - Shades blind detector acceptance holes (e.g. polar caps |cos theta| in [0.80, 1.00] and
        equatorial gap |cos theta| <= 0.12) when `sim_data` is supplied.
      - On Step-1 plots, distinguishes accepted-data support (solid) from unconstrained blind-hole
        extrapolation (dotted).
      - On Step-2 plots (when `ref_step1_model` and `sim_data` are supplied), overlays BOTH the
        unfolded 4pi generator-truth distribution R_2(z_true) AND the apples-to-apples forward-folded
        reconstructed profile E_MC[R_2(z_true) | angle_reco] against E_MC[R_1(x_reco) | angle_reco],
        making detector deconvolution vs. accepted-space closure immediately transparent.
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    if ref_step1_model is not None:
        ref_step1_model.eval()

    N_bins = 48
    cos_edges = np.linspace(-1.0, 1.0, N_bins + 1, dtype=np.float32)
    cos_c, phi_c, pol_c = _build_angular_midpoint_grid(N_bins)
    C, P, PP = np.meshgrid(cos_c, phi_c, pol_c, indexing="ij")

    flat_cos = C.flatten()
    flat_phi = P.flatten()
    flat_pol = PP.flatten()

    num_deps = getattr(args, "num_dependents", 1)
    raw_deps = np.zeros((len(flat_cos), num_deps), dtype=np.float32)
    raw_deps[:, 0] = mass_val
    sec_vals = get_fixed_secondary_dependents(args)
    for j, val in enumerate(sec_vals):
        raw_deps[:, j + 1] = val
    scaled_deps = dep_scaler.transform(raw_deps)

    angle_cols = [flat_cos, flat_phi, flat_pol]
    if getattr(args, "use_circular_pol", False):
        angle_cols.append(np.ones_like(flat_cos))
    angles = np.column_stack(angle_cols).astype(np.float32)
    inputs = np.hstack([scaled_deps, angles]).astype(np.float32)

    is_s1 = model_type.startswith("step1")
    ratio = _eval_grid_in_chunks(model, inputs, device, is_step1=is_s1)
    ratio_3d = ratio.reshape((N_bins, N_bins, N_bins))

    proj_cos = np.mean(ratio_3d, axis=(1, 2))
    proj_phi = np.mean(ratio_3d, axis=(0, 2))
    proj_pol = np.mean(ratio_3d, axis=(0, 1))

    cos_hole_mask = None
    if sim_data is not None and "cos_th" in sim_data and len(sim_data["cos_th"]) > 0:
        occ_cos, _ = np.histogram(sim_data["cos_th"], bins=cos_edges)
        pos_occ = occ_cos[occ_cos > 0]
        med_occ = float(np.median(pos_occ)) if len(pos_occ) > 0 else 0.0
        if med_occ > 0.0:
            cos_hole_mask = occ_cos < (0.05 * med_occ)

    folded_profiles = None
    reco_closure_rms = None
    if not is_s1 and ref_step1_model is not None and sim_data is not None and len(sim_data.get("weights", ())) >= 200:
        deps_all = sim_data["dependents"]
        target_dep = np.array([mass_val] + list(sec_vals), dtype=np.float32).reshape(1, num_deps)
        d_std = dep_scaler.transform(deps_all) - dep_scaler.transform(target_dep)
        r_sq = (d_std[:, 0] / 0.14) ** 2
        if num_deps > 1:
            r_sq = r_sq + np.sum((d_std[:, 1:] / 0.25) ** 2, axis=1)
        cand = np.flatnonzero(r_sq <= 1.0)
        if len(cand) < 2000:
            k_take = min(8192, len(deps_all))
            cand = np.argpartition(r_sq, k_take - 1)[:k_take]
        elif len(cand) > 32768:
            step_s = max(1, len(cand) // 32768)
            cand = cand[::step_s][:32768]

        x_loc = np.hstack([dep_scaler.transform(deps_all[cand]), sim_data["angles"][cand]]).astype(np.float32)
        if bool(sim_data.get("has_truth_branches", False)):
            z_loc = np.hstack(
                [dep_scaler.transform(sim_data["true_dependents"][cand]), sim_data["true_angles"][cand]]
            ).astype(np.float32)
        else:
            z_loc = x_loc
        w_loc = np.asarray(sim_data["weights"][cand], dtype=np.float64)

        r1_loc = _eval_grid_in_chunks(ref_step1_model, x_loc, device, is_step1=True)
        r2_loc = _eval_grid_in_chunks(model, z_loc, device, is_step1=False)

        n_prof = 24
        c_ed = np.linspace(-1.0, 1.0, n_prof + 1)
        p_ed = np.linspace(-np.pi, np.pi, n_prof + 1)
        c_ct = 0.5 * (c_ed[:-1] + c_ed[1:])
        p_ct = 0.5 * (p_ed[:-1] + p_ed[1:])

        r1_c = _binned_weighted_profile(sim_data["cos_th"][cand], r1_loc, w_loc, c_ed)
        r2_c = _binned_weighted_profile(sim_data["cos_th"][cand], r2_loc, w_loc, c_ed)
        r1_p = _binned_weighted_profile(sim_data["phi"][cand], r1_loc, w_loc, p_ed)
        r2_p = _binned_weighted_profile(sim_data["phi"][cand], r2_loc, w_loc, p_ed)
        r1_pp = _binned_weighted_profile(sim_data["pol_phi"][cand], r1_loc, w_loc, p_ed)
        r2_pp = _binned_weighted_profile(sim_data["pol_phi"][cand], r2_loc, w_loc, p_ed)

        folded_profiles = (c_ct, r1_c, r2_c, p_ct, r1_p, r2_p, r1_pp, r2_pp)
        diffs = []
        for a1, a2 in ((r1_c, r2_c), (r1_p, r2_p), (r1_pp, r2_pp)):
            ok = np.isfinite(a1) & np.isfinite(a2)
            if np.any(ok):
                diffs.append(float(np.mean((a1[ok] - a2[ok]) ** 2)))
        if diffs:
            reco_closure_rms = float(np.sqrt(np.mean(diffs)))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    _shade_acceptance_holes(axes[0], cos_edges, cos_hole_mask)

    if is_s1:
        if cos_hole_mask is not None and np.any(cos_hole_mask):
            axes[0].plot(
                cos_c,
                proj_cos,
                color="royalblue",
                linestyle=":",
                linewidth=1.6,
                alpha=0.75,
                label="Hole Extrapolation",
            )
            proj_acc = np.where(cos_hole_mask, np.nan, proj_cos)
            axes[0].plot(cos_c, proj_acc, color="blue", linewidth=2.2, label=r"Step 1 $R_1(\cos\theta_{\mathrm{reco}})$")
            axes[0].legend(loc="best", fontsize=8, framealpha=0.88)
        else:
            axes[0].plot(cos_c, proj_cos, color="blue", linewidth=2.2)
        axes[1].plot(phi_c, proj_phi, color="red", linewidth=2.2)
        axes[2].plot(pol_c, proj_pol, color="green", linewidth=2.2)
    else:
        lbl_4pi = (
            r"Step 2 Unfolded $4\pi$ ($z_{\mathrm{true}}$)"
            if (sim_data is not None and sim_data.get("has_truth_branches", False))
            else r"Step 2 $4\pi$ Harmonic Fit"
        )
        axes[0].plot(cos_c, proj_cos, color="blue", linewidth=2.2, label=lbl_4pi)
        axes[1].plot(phi_c, proj_phi, color="red", linewidth=2.2, label=lbl_4pi)
        axes[2].plot(pol_c, proj_pol, color="green", linewidth=2.2, label=lbl_4pi)

        if folded_profiles is not None:
            c_ct, r1_c, r2_c, p_ct, r1_p, r2_p, r1_pp, r2_pp = folded_profiles
            axes[0].plot(c_ct, r1_c, color="0.20", linestyle="--", linewidth=1.6, label="Step 1 (Acc. Reco MC)")
            axes[0].plot(c_ct, r2_c, color="darkorange", linestyle="-.", linewidth=1.9, label="Step 2 Folded to Reco")
            axes[1].plot(p_ct, r1_p, color="0.20", linestyle="--", linewidth=1.5, label="Step 1 (Acc. Reco MC)")
            axes[1].plot(p_ct, r2_p, color="darkorange", linestyle="-.", linewidth=1.8, label="Step 2 Folded to Reco")
            axes[2].plot(p_ct, r1_pp, color="0.20", linestyle="--", linewidth=1.5, label="Step 1 (Acc. Reco MC)")
            axes[2].plot(p_ct, r2_pp, color="darkorange", linestyle="-.", linewidth=1.8, label="Step 2 Folded to Reco")
            for ax in axes:
                ax.legend(loc="best", fontsize=7.8, framealpha=0.88)
        elif cos_hole_mask is not None and np.any(cos_hole_mask):
            axes[0].legend(loc="best", fontsize=8, framealpha=0.88)

    axes[0].set_title(r"Marginal Density $R(\cos\theta)$")
    axes[0].set_xlabel(r"$\cos\theta$")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_title(r"Marginal Density $R(\phi)$")
    axes[1].set_xlabel(r"$\phi$ [rad]")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].set_title(r"Marginal Density $R(\Phi)$")
    axes[2].set_xlabel(r"$\Phi$ [rad]")
    axes[2].grid(True, linestyle=":", alpha=0.6)

    sec_str = f" | t = {sec_vals[0]:.3f}" if sec_vals else ""
    rms_str = f" | Reco Folded RMS = {reco_closure_rms:.4f}" if reco_closure_rms is not None else ""
    fig.suptitle(
        f"{model_type.upper()} Density Ratio Projections | Epoch {epoch} | Mass = {mass_val:.3f} GeV{sec_str}{rms_str}",
        fontweight="bold",
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"{model_type}_epoch_{epoch:03d}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
