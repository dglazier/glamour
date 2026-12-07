#!/usr/bin/env python3
"""
plot_moments.py
Plots extracted ML moments (and optional +/- 1 sigma Godambe uncertainty bands) against
the toy truth reference in 5x4 canvas grids across alpha = 0, 1, 2, and 3 (H^3 circular pol).

By default (`--l_scale 2L+1`), multiplies plotted curves, uncertainty bands, and truth points
by `(2L + 1)` to remove spherical-harmonic L-suppression so high-L (L=3..6+) structures are
immediately distinguishable on a uniform visual scale, while keeping raw MSE and scale-invariant
reduced chi2/nu rigorously reported.
"""
import argparse
import json
import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_K_L(L):
    return np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))


def get_l_display_factor(L, l_scale="2L+1"):
    mode = str(l_scale).lower()
    if mode in ("2l+1", "2l_plus_1"):
        return float(2 * int(L) + 1)
    elif mode in ("sqrt_2l+1", "sqrt"):
        return math.sqrt(float(2 * int(L) + 1))
    return 1.0


def compute_moment_metrics(ml_mass, ml_val, truth_mass, truth_val, ml_err=None):
    if len(truth_mass) < 2 or len(ml_mass) < 2:
        return 0.0, None, None

    ml_interp = np.interp(truth_mass, ml_mass, ml_val)
    residuals = ml_interp - truth_val
    mse = float(np.mean(residuals ** 2))

    red_chi2 = None
    stat_var = None
    if ml_err is not None:
        err_interp = np.interp(truth_mass, ml_mass, ml_err)
        valid = err_interp > 1e-8
        if np.any(valid):
            red_chi2 = float(np.mean((residuals[valid] / err_interp[valid]) ** 2))
            stat_var = float(np.mean(err_interp[valid] ** 2))

    return mse, red_chi2, stat_var


def _load_truth_df(truth_path):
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


def has_nonzero_odd_m_truth(df_truth, threshold=1e-3):
    odd_rows = df_truth[df_truth["M"] % 2 == 1]
    if odd_rows.empty:
        return False
    for col in ["H0", "H1", "H2", "H3"]:
        if col in odd_rows.columns:
            kl = get_K_L(odd_rows["L"].values)
            if np.max(np.abs(odd_rows[col].values / kl)) > threshold:
                return True
    return False


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    df_ml = pd.read_csv(args.ml_moments, sep=" ")
    has_unc = "uncertainty" in df_ml.columns

    nu_eff = 35.0
    diag_json = os.path.join(
        os.path.dirname(os.path.abspath(args.ml_moments)), "uncertainty_diagnostics.json"
    )
    if os.path.exists(diag_json):
        try:
            with open(diag_json) as jf:
                nu_eff = float(json.load(jf).get("nu_eff", 35.0))
        except Exception:
            pass

    df_truth_full = _load_truth_df(args.truth_moments)
    max_truth_l = int(df_truth_full["L"].max()) if not df_truth_full.empty else 6

    if args.mass_min is not None and args.mass_max is not None:
        df_truth = df_truth_full[
            (df_truth_full["Mass_Center"] >= args.mass_min)
            & (df_truth_full["Mass_Center"] <= args.mass_max)
        ]
    else:
        df_truth = df_truth_full

    use_even_only = bool(args.even_only) and not bool(args.all_m)
    if use_even_only and has_nonzero_odd_m_truth(df_truth):
        print("[PLOTTER] Non-zero odd-M moments detected in truth -> automatically plotting ALL M (0..L).")
        use_even_only = False

    unique_alphas = sorted(df_ml["alpha"].unique())
    all_keys = df_ml[["alpha", "L", "M"]].drop_duplicates().values

    total_mse = 0.0
    total_scaled_mse = 0.0
    total_red_chi2 = 0.0
    valid_moments = 0
    valid_red_moments = 0

    alpha_stats = {0: [], 1: [], 2: [], 3: []}
    significant_syst_moments = []

    l_scale_mode = str(args.l_scale).lower()
    if l_scale_mode in ("2l+1", "2l_plus_1"):
        y_axis_label = r"$(2L+1)\,H^\alpha(L,M)/H^0(0,0)$"
        scale_prefix = "(2L+1) "
    elif l_scale_mode in ("sqrt_2l+1", "sqrt"):
        y_axis_label = r"$\sqrt{2L+1}\,H^\alpha(L,M)/H^0(0,0)$"
        scale_prefix = "sqrt(2L+1) "
    else:
        y_axis_label = "Normalised Intensity"
        scale_prefix = ""

    for alpha in unique_alphas:
        if alpha > 3:
            continue

        alpha_keys = [k for k in all_keys if k[0] == alpha]
        if use_even_only:
            alpha_keys = [k for k in alpha_keys if k[2] % 2 == 0]
        alpha_keys = sorted(alpha_keys, key=lambda x: (x[1], x[2]))

        chunk_size = 20
        for page, i in enumerate(range(0, len(alpha_keys), chunk_size)):
            chunk_keys = alpha_keys[i : i + chunk_size]
            nrows = max(1, math.ceil(len(chunk_keys) / 4))
            fig, axes = plt.subplots(nrows=nrows, ncols=4, figsize=(24, 3.6 * nrows))
            axes = np.atleast_1d(axes).flatten()

            for idx, (a, L, M) in enumerate(chunk_keys):
                ax = axes[idx]
                ml_data = df_ml[(df_ml["alpha"] == a) & (df_ml["L"] == L) & (df_ml["M"] == M)]
                truth_data = df_truth[(df_truth["L"] == L) & (df_truth["M"] == M)]

                if ml_data.empty:
                    continue

                disp_fac = get_l_display_factor(L, args.l_scale)
                m_vals = ml_data["mass"].values
                raw_y_vals = ml_data["value"].values
                raw_err_vals = ml_data["uncertainty"].values if has_unc else None

                plot_y = raw_y_vals * disp_fac
                plot_err = (raw_err_vals * disp_fac) if raw_err_vals is not None else None

                ax.plot(m_vals, plot_y, label="ML Extraction", color="blue", linewidth=3.5)
                if has_unc and plot_err is not None:
                    ax.fill_between(
                        m_vals,
                        plot_y - plot_err,
                        plot_y + plot_err,
                        color="royalblue",
                        alpha=0.28,
                        label=r"$\pm 1\sigma$ Stat. Unc.",
                    )

                has_truth_col = f"H{alpha}" in df_truth.columns
                truth_mass_arr = None
                raw_truth_y = None
                if not truth_data.empty and has_truth_col:
                    truth_mass_arr = truth_data["Mass_Center"].values
                    raw_truth_y = truth_data[f"H{alpha}"].values.copy() * (1.0 / get_K_L(L))
                    if alpha in (2, 3) and M == 0:
                        raw_truth_y[:] = 0.0
                elif L > max_truth_l and (has_truth_col or alpha <= 2):
                    # Over-expanded L > L_truth_max -> exact physical truth is identically 0
                    truth_mass_arr = m_vals
                    raw_truth_y = np.zeros_like(m_vals)

                max_abs_disp = float(np.max(np.abs(plot_y)))
                if plot_err is not None:
                    max_abs_disp = max(max_abs_disp, float(np.max(np.abs(plot_y) + plot_err)))

                if raw_truth_y is not None:
                    plot_truth_y = raw_truth_y * disp_fac
                    max_abs_disp = max(max_abs_disp, float(np.max(np.abs(plot_truth_y))))
                    ax.plot(
                        truth_mass_arr,
                        plot_truth_y,
                        label="Toy Truth",
                        color="black",
                        linewidth=0.1,
                        linestyle="None",
                        marker="o",
                        markersize=4.5,
                    )

                    mse, red_chi2, stat_var = compute_moment_metrics(
                        m_vals,
                        raw_y_vals,
                        truth_mass_arr,
                        raw_truth_y,
                        ml_err=raw_err_vals,
                    )

                    is_dynamic = not (alpha in (2, 3) and M == 0) and not (
                        alpha == 0 and L == 0 and M == 0
                    )
                    if is_dynamic:
                        total_mse += mse
                        total_scaled_mse += mse * (disp_fac ** 2)
                        valid_moments += 1
                        if red_chi2 is not None and stat_var is not None:
                            total_red_chi2 += red_chi2
                            valid_red_moments += 1
                            z_syst = (red_chi2 - 1.0) / math.sqrt(2.0 / max(nu_eff, 2.0))
                            syst_rms = math.sqrt(max(0.0, mse - stat_var))
                            alpha_stats[int(a)].append((mse, stat_var, red_chi2, z_syst, syst_rms))
                            if z_syst > 3.0:
                                significant_syst_moments.append(
                                    (
                                        z_syst,
                                        red_chi2,
                                        math.sqrt(mse),
                                        syst_rms,
                                        math.sqrt(stat_var),
                                        int(a),
                                        int(L),
                                        int(M),
                                    )
                                )

                    if red_chi2 is not None and is_dynamic:
                        ax.set_title(
                            f"{scale_prefix}H({alpha}, {L}, {M}) | MSE: {mse:.4f} | $\\chi^2/\\nu$: {red_chi2:.2f}",
                            fontsize=11.0,
                            fontweight="bold",
                        )
                    else:
                        ax.set_title(
                            f"{scale_prefix}H({alpha}, {L}, {M}) | $\\chi^2$: {mse:.4f}",
                            fontsize=11.5,
                            fontweight="bold",
                        )
                else:
                    ax.plot(
                        m_vals,
                        np.zeros_like(m_vals),
                        label="Toy Truth (0)",
                        color="black",
                        linewidth=0.1,
                        linestyle="None",
                        marker="o",
                        markersize=4.5,
                    )
                    ax.set_title(
                        f"{scale_prefix}H({alpha}, {L}, {M}) | Missing",
                        fontsize=11.5,
                        fontweight="bold",
                    )

                ax.axhline(y=0.0, color="black", linestyle="--", alpha=0.4)

                if max_abs_disp > 0.92:
                    bound = max(1.2, round(max_abs_disp * 1.18, 1))
                    ax.set_ylim(-bound, bound)
                else:
                    ax.set_ylim(-1.0, 1.0)

                ax.set_xlabel(r"Invariant Mass $M(\pi\pi)$ [GeV]", fontsize=10)
                ax.set_ylabel(y_axis_label, fontsize=9.5)
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)

            for idx in range(len(chunk_keys), len(axes)):
                axes[idx].set_visible(False)

            plt.tight_layout()
            suffix = f"_page_{page}" if len(alpha_keys) > chunk_size else ""
            plt.savefig(os.path.join(args.out_dir, f"canvas_alpha_{alpha}{suffix}.png"), dpi=200)
            plt.close()

    avg_mse = total_mse / max(valid_moments, 1)
    avg_scaled_mse = total_scaled_mse / max(valid_moments, 1)
    print(f"\n[PLOTTER] Evaluated over {valid_moments} valid dynamic moments (Plot Scale: {args.l_scale}).")
    print(f"[PLOTTER] Final Global Average Raw Chi2 (MSE): {avg_mse:.6f} | Scaled MSE: {avg_scaled_mse:.6f}")
    if valid_red_moments > 0:
        avg_red = total_red_chi2 / valid_red_moments
        print(
            f"[PLOTTER] Final Global Average Reduced Chi2/ndf: {avg_red:.3f} "
            f"(Effective Mass DOF nu_eff={nu_eff:.1f})"
        )
        for a in [0, 1, 2, 3]:
            if alpha_stats[a]:
                m_mse = float(np.mean([x[0] for x in alpha_stats[a]]))
                m_svar = float(np.mean([x[1] for x in alpha_stats[a]]))
                m_rc2 = float(np.mean([x[2] for x in alpha_stats[a]]))
                m_syst = math.sqrt(max(0.0, m_mse - m_svar))
                print(
                    f"  [Alpha {a}] MSE: {m_mse:.6f} | StatVar: {m_svar:.6f} | "
                    f"Excess Syst RMS: {m_syst:.4f} | Reduced Chi2/ndf: {m_rc2:.2f}"
                )
        significant_syst_moments.sort(reverse=True)
        print(
            f"  [SIGNIFICANCE] Moments with >3 sigma systematic excess (Z_syst > 3.0): "
            f"{len(significant_syst_moments)}/{valid_red_moments}"
        )
        for z_s, rc2, tot_r, sys_r, st_r, a, L, M in significant_syst_moments[:5]:
            print(
                f"    -> H({a},{L},{M}): Z_syst={z_s:.1f} | chi2/nu={rc2:.2f} | "
                f"RMS_tot={tot_r:.4f} (Syst={sys_r:.4f}, Stat={st_r:.4f})"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml_moments", required=True)
    parser.add_argument("--truth_moments", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--even_only", action="store_true")
    parser.add_argument("--all_m", action="store_true")
    parser.add_argument("--mass_min", type=float, default=None)
    parser.add_argument("--mass_max", type=float, default=None)
    parser.add_argument(
        "--l_scale",
        type=str,
        default="2L+1",
        choices=["2L+1", "sqrt_2L+1", "none"],
        help="Multiply plotted moments & bands by (2L+1) so higher-L structures are clearly visible.",
    )

    main(parser.parse_args())
