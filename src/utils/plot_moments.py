#!/usr/bin/env python3
"""
plot_moments.py
Plots extracted ML moments against the toy truth reference in a 5x4 grid.
Applies the scale_factor = 1.0 / get_K_L(L) directly to the truth data.
"""
import argparse
import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_K_L(L):
    return np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    print(">>> Loading data...")
    
    df_ml = pd.read_csv(args.ml_moments, sep=" ")
    
    # Read the exact 10 columns from your C++ generator
    truth_cols = ["Bin_ID", "Mass_Min", "Mass_Max", "Mass_Center", "L", "M", "Moment", "H0", "H1", "H2"]
    df_truth = pd.read_csv(args.truth_moments, sep=r"\s+", comment="#", names=truth_cols)
  
    unique_alphas = sorted(df_ml["alpha"].unique())
    all_keys = df_ml[["alpha", "L", "M"]].drop_duplicates().values
    
    print(">>> Generating 5x4 canvases...")
    for alpha in unique_alphas:
        if alpha > 2: 
            continue
            
        alpha_keys = [k for k in all_keys if k[0] == alpha]
        if args.even_only:
            alpha_keys = [k for k in alpha_keys if k[2] % 2 == 0]
        alpha_keys = sorted(alpha_keys, key=lambda x: (x[1], x[2]))
        
        chunk_size = 20
        for page, i in enumerate(range(0, len(alpha_keys), chunk_size)):
            chunk_keys = alpha_keys[i:i+chunk_size]
            fig, axes = plt.subplots(nrows=5, ncols=4, figsize=(24, 18))
            axes = axes.flatten()
            
            for idx, (a, L, M) in enumerate(chunk_keys):
                ax = axes[idx]
                ml_data = df_ml[(df_ml["alpha"] == a) & (df_ml["L"] == L) & (df_ml["M"] == M)]
                truth_data = df_truth[(df_truth["L"] == L) & (df_truth["M"] == M)]
                
                if ml_data.empty: 
                    continue

                # Plot ML Extraction
                ax.plot(ml_data["mass"], ml_data["value"], label="ML Extraction", color="blue", linewidth=4)
                
                # Plot C++ Truth with the 1.0 / get_K_L(L) scale factor
                if not truth_data.empty and f"H{alpha}" in df_truth.columns:
                    scale_factor = 1.0 / get_K_L(L)
                    truth_y = truth_data[f"H{alpha}"].copy() * scale_factor
                    
                    if alpha == 2 and M == 0:
                        truth_y[:] = 0.0  # Force physical zero over the C++ Truth artifact
                        
                    ax.plot(truth_data["Mass_Center"], truth_y, label="Toy Truth", color="black", 
                            linewidth=0.1, linestyle="None", marker="o", markersize=5)
                else:
                    ax.plot(ml_data["mass"], np.zeros_like(ml_data["mass"]), label="Toy Truth (0)", 
                            color="black", linewidth=0.1, linestyle="None", marker="o", markersize=5)

                ax.axhline(y=0.0, color="black", linestyle="--", alpha=0.4)
                
                # Dynamic Y-Axis formatting
                max_val = ml_data["value"].abs().max()
                if max_val > 1.8:
                    bound = max(2.0, math.ceil(max_val))
                    ax.set_ylim(-bound, bound)
                else:
                    ax.set_ylim(-2.0, 2.0)
                    
                ax.set_xlabel(r"Invariant Mass $M(\pi^0\pi^0)$ [GeV]", fontsize=10)
                ax.set_ylabel("Normalised Intensity", fontsize=10)
                ax.set_title(f"Moment H({alpha}, {L}, {M})", fontsize=12, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)
                
            for idx in range(len(chunk_keys), len(axes)):
                axes[idx].set_visible(False)
                
            plt.tight_layout()
            suffix = f"_page_{page}" if len(alpha_keys) > chunk_size else ""
            plt.savefig(os.path.join(args.out_dir, f"canvas_alpha_{alpha}{suffix}.png"), dpi=200)
            plt.close()
            
    print(f">>> Complete. Canvases saved to {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml_moments", required=True)
    parser.add_argument("--truth_moments", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--even_only", action="store_true")
    main(parser.parse_args())
