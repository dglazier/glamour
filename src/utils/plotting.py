import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_canvas_grids(ml_moments_path, truth_moments_path, out_dir, even_m_only=True, paper_h2=True):
    os.makedirs(out_dir, exist_ok=True)
    print(">>> Loading data for plotting...")
    
    df_ml = pd.read_csv(ml_moments_path, sep=" ")
    
    # Dynamically read truth to see if H3 was exported by the C++ generator
    truth_df_raw = pd.read_csv(truth_moments_path, sep=r"\s+", comment="#", header=None)
    num_truth_cols = truth_df_raw.shape[1]
    
    truth_cols = ["Bin_ID", "Mass_Min", "Mass_Max", "Mass_Center", "L", "M", "Moment", "H0", "H1", "H2"]
    if num_truth_cols > 10:
        truth_cols.append("H3")
        
    df_truth = pd.read_csv(truth_moments_path, sep=r"\s+", comment="#", names=truth_cols[:num_truth_cols])
    
    all_keys = df_ml[["alpha", "L", "M"]].drop_duplicates().values
    unique_alphas = sorted(df_ml["alpha"].unique())
    
    for alpha in unique_alphas:
        alpha_keys = [k for k in all_keys if k[0] == alpha]
        
        if even_m_only:
            alpha_keys = [k for k in alpha_keys if k[2] % 2 == 0]
            
        alpha_keys = sorted(alpha_keys, key=lambda x: (x[1], x[2]))
        if not alpha_keys: continue
            
        print(f">>> Generating grid for alpha={alpha} ({len(alpha_keys)} moments)...")
        chunk_size = 20
        
        for page, i in enumerate(range(0, len(alpha_keys), chunk_size)):
            chunk_keys = alpha_keys[i:i+chunk_size]
            fig, axes = plt.subplots(nrows=5, ncols=4, figsize=(24, 18))
            axes = axes.flatten()
            
            for idx, (a, L, M) in enumerate(chunk_keys):
                ax = axes[idx]
                ml_data = df_ml[(df_ml["alpha"] == a) & (df_ml["L"] == L) & (df_ml["M"] == M)]
                truth_data = df_truth[(df_truth["L"] == L) & (df_truth["M"] == M)]
                
                if ml_data.empty: continue

                # 1. ML Extraction Curve (Blue, LineWidth 5)
                ax.plot(ml_data["mass"], ml_data["value"], label="ML Extraction", color="blue", linewidth=5)
                max_val = ml_data["value"].abs().max()
                
                # 2. Truth Curve (Black, Dots)
                truth_col_name = f"H{alpha}"
                if (not truth_data.empty) and (truth_col_name in df_truth.columns):
                    # PLOT EXACTLY WHAT IS IN THE FILE (NO MULTIPLIERS)
                    truth_y = truth_data[truth_col_name].copy()
                    
                    if alpha == 2 and M == 0 and paper_h2:
                        truth_y[:] = 0.0

                    ax.plot(truth_data["Mass_Center"], truth_y, label="Toy Truth", color="black", 
                            linewidth=0.1, linestyle="None", marker="o", markersize=3)
                    max_val = max(max_val, truth_y.abs().max())
                else:
                    # Missing truth (e.g. odd M, or missing H3 column) is mathematically 0
                    ax.plot(ml_data["mass"], np.zeros_like(ml_data["mass"]), label="Toy Truth (0)", 
                            color="black", linewidth=0.1, linestyle="None", marker="o", markersize=3)

                # 3. Dynamic Y-Axis limits
                if max_val > 1.0:
                    bound = max(2.0, math.ceil(max_val))
                    ax.set_ylim(-bound, bound)
                else:
                    ax.set_ylim(-1.0, 1.0)
                    
                ax.axhline(y=0.0, color="black", linestyle="--", alpha=0.4)
                ax.set_xlabel(r"Invariant Mass $M(\pi^0\pi^0)$ [GeV]", fontsize=10)
                ax.set_ylabel("Normalised Intensity", fontsize=10)
                ax.set_title(f"Moment $H({alpha}, {L}, {M})$", fontsize=12, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)
                
            for idx in range(len(chunk_keys), len(axes)):
                axes[idx].set_visible(False)
                
            plt.tight_layout()
            suffix = f"_page_{page}" if len(alpha_keys) > chunk_size else ""
            out_file = os.path.join(out_dir, f"canvas_alpha_{alpha}{suffix}.png")
            plt.savefig(out_file, dpi=200)
            plt.close()
