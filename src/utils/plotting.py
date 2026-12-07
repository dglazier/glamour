import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_canvas_grids(
    ml_moments_path,
    truth_moments_path,
    out_dir,
    even_m_only=True,
    paper_h2=True,
    l_scale="2L+1",
):
    os.makedirs(out_dir, exist_ok=True)
    print(">>> Loading data for plotting...")

    df_ml = pd.read_csv(ml_moments_path, sep=" ")

    truth_df_raw = pd.read_csv(truth_moments_path, sep=r"\s+", comment="#", header=None)
    num_truth_cols = truth_df_raw.shape[1]

    truth_cols = ["Bin_ID", "Mass_Min", "Mass_Max", "Mass_Center", "L", "M", "Moment", "H0", "H1", "H2"]
    if num_truth_cols > 10:
        truth_cols.append("H3")

    df_truth = pd.read_csv(
        truth_moments_path, sep=r"\s+", comment="#", names=truth_cols[:num_truth_cols]
    )

    all_keys = df_ml[["alpha", "L", "M"]].drop_duplicates().values
    unique_alphas = sorted(df_ml["alpha"].unique())
    use_2l1 = str(l_scale).lower() == "2l+1"
    ylabel = r"$(2L+1)\,H^\alpha(L,M)/H^0(0,0)$" if use_2l1 else "Normalised Intensity"

    for alpha in unique_alphas:
        alpha_keys = [k for k in all_keys if k[0] == alpha]
        if even_m_only:
            alpha_keys = [k for k in alpha_keys if k[2] % 2 == 0]
        alpha_keys = sorted(alpha_keys, key=lambda x: (x[1], x[2]))
        if not alpha_keys:
            continue

        print(f">>> Generating grid for alpha={alpha} ({len(alpha_keys)} moments)...")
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

                fac = float(2 * L + 1) if use_2l1 else 1.0
                y_plot = ml_data["value"] * fac
                ax.plot(ml_data["mass"], y_plot, label="ML Extraction", color="blue", linewidth=4)
                if "uncertainty" in ml_data.columns:
                    e_plot = ml_data["uncertainty"] * fac
                    ax.fill_between(
                        ml_data["mass"],
                        y_plot - e_plot,
                        y_plot + e_plot,
                        color="royalblue",
                        alpha=0.28,
                        label=r"$\pm 1\sigma$ Stat. Unc.",
                    )
                max_val = float(y_plot.abs().max())

                truth_col_name = f"H{alpha}"
                if (not truth_data.empty) and (truth_col_name in df_truth.columns):
                    K_L = np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))
                    truth_y = truth_data[truth_col_name].copy() * (fac / K_L)

                    if alpha in (2, 3) and M == 0 and paper_h2:
                        truth_y[:] = 0.0

                    ax.plot(
                        truth_data["Mass_Center"],
                        truth_y,
                        label="Toy Truth",
                        color="black",
                        linewidth=0.1,
                        linestyle="None",
                        marker="o",
                        markersize=3.5,
                    )
                    max_val = max(max_val, float(truth_y.abs().max()))
                else:
                    ax.plot(
                        ml_data["mass"],
                        np.zeros_like(ml_data["mass"]),
                        label="Toy Truth (0)",
                        color="black",
                        linewidth=0.1,
                        linestyle="None",
                        marker="o",
                        markersize=3.5,
                    )

                if max_val > 0.92:
                    bound = max(1.2, round(max_val * 1.18, 1))
                    ax.set_ylim(-bound, bound)
                else:
                    ax.set_ylim(-1.0, 1.0)

                ax.axhline(y=0.0, color="black", linestyle="--", alpha=0.4)
                ax.set_xlabel(r"Invariant Mass $M(\pi^0\pi^0)$ [GeV]", fontsize=10)
                ax.set_ylabel(ylabel, fontsize=10)
                prefix = "(2L+1) " if use_2l1 else ""
                ax.set_title(f"{prefix}Moment $H({alpha}, {L}, {M})$", fontsize=12, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)

            for idx in range(len(chunk_keys), len(axes)):
                axes[idx].set_visible(False)

            plt.tight_layout()
            suffix = f"_page_{page}" if len(alpha_keys) > chunk_size else ""
            out_file = os.path.join(out_dir, f"canvas_alpha_{alpha}{suffix}.png")
            plt.savefig(out_file, dpi=200)
            plt.close()
