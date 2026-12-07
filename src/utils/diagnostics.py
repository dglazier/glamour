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


def extract_normalized_moment_grid(
    unfolder_model, dep_scaler, args, device, eval_t_override=None
):
    """
    Evaluates the continuous Step-2 unfolder across the kinematic mass grid (at fixed secondary
    dependents such as Mandelstam `t` when num_dependents >= 2), normalizes pointwise by
    H^0_{00}(m, ...), applies the Toy C++ H^1 sign convention, and masks M=0 for alpha=2,3.
    """
    unfolder_model.eval()
    mass_grid = np.linspace(args.mass_min, args.mass_max, args.n_bins, dtype=np.float32).reshape(-1, 1)
    extraction_deps = np.zeros((args.n_bins, args.num_dependents), dtype=np.float32)
    extraction_deps[:, 0] = mass_grid[:, 0]

    sec_vals = get_fixed_secondary_dependents(args, eval_t_override=eval_t_override)
    for j, val in enumerate(sec_vals):
        extraction_deps[:, j + 1] = val

    scaled_extraction_deps = dep_scaler.transform(extraction_deps)
    tensor_deps = torch.from_numpy(scaled_extraction_deps).to(device)

    with torch.no_grad():
        predicted_coefficients = unfolder_model.dependent_mlp(tensor_deps).cpu().numpy()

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


def plot_density_projections(
    model,
    model_type,
    epoch,
    mass_val,
    dep_scaler,
    args,
    device,
    out_dir="diagnostics",
):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    N_bins = 48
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

    ratio = _eval_grid_in_chunks(model, inputs, device, is_step1=(model_type == "step1"))
    ratio_3d = ratio.reshape((N_bins, N_bins, N_bins))

    proj_cos = np.mean(ratio_3d, axis=(1, 2))
    proj_phi = np.mean(ratio_3d, axis=(0, 2))
    proj_pol = np.mean(ratio_3d, axis=(0, 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(cos_c, proj_cos, color="blue", linewidth=2)
    axes[0].set_title(r"Marginal Density $R(\cos\theta)$")
    axes[0].set_xlabel(r"$\cos\theta$")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(phi_c, proj_phi, color="red", linewidth=2)
    axes[1].set_title(r"Marginal Density $R(\phi)$")
    axes[1].set_xlabel(r"$\phi$ [rad]")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].plot(pol_c, proj_pol, color="green", linewidth=2)
    axes[2].set_title(r"Marginal Density $R(\Phi)$")
    axes[2].set_xlabel(r"$\Phi$ [rad]")
    axes[2].grid(True, linestyle=":", alpha=0.6)

    sec_str = f" | t = {sec_vals[0]:.3f}" if sec_vals else ""
    fig.suptitle(
        f"{model_type.upper()} Density Ratio Projections | Epoch {epoch} | Mass = {mass_val:.3f} GeV{sec_str}",
        fontweight="bold",
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"{model_type}_epoch_{epoch:03d}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
