import os
import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np

# Import our modularized codebase
from src.data.loader import load_root_data
from src.data.scaler import Float32StandardScaler
from src.data.dataset import AussieStep1Dataset, AussieStep2Dataset
from src.physics.jpac_basis_2spin0 import JPACBasisGenerator
from src.models.classifier import DeepDensityClassifier
from src.models.jpac_2spin0 import JPAC2Spin0Net
from src.core.trainer import Step1Trainer, Step2AussieTrainer
from src.utils.extraction import save_extracted_moments
from src.utils.plotting import plot_canvas_grids

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Using device: {device}")

    # =========================================================================
    # 1. LOAD AND SCALE DATA (Global Continuous Mass)
    # =========================================================================
    print(">>> Loading global ROOT data...")
    dependents_list = args.dependents.split(',')
    
    sim_data = load_root_data(
        args.mc_data, dependents_list, 
        cos_th_col=args.cos_th_col, 
        phi_col=args.phi_col, 
        pol_phi_col=args.pol_phi_col, 
        helicity_col=args.helicity_col
    )
    
    real_data = load_root_data(
        args.real_data, dependents_list, 
        cos_th_col=args.cos_th_col, 
        phi_col=args.phi_col, 
        pol_phi_col=args.pol_phi_col, 
        helicity_col=args.helicity_col
    )
    
    print(">>> Scaling continuous features...")
    dep_scaler = Float32StandardScaler()
    scaled_sim_deps = dep_scaler.fit_transform(sim_data['dependents'])
    scaled_real_deps = dep_scaler.transform(real_data['dependents'])
    
    sim_classifier_inputs = np.hstack([scaled_sim_deps, sim_data['angles']])
    real_classifier_inputs = np.hstack([scaled_real_deps, real_data['angles']])

    # =========================================================================
    # 2. STEP 1: TRAIN GLOBAL DEEP CLASSIFIER
    # =========================================================================
    print(">>> Initializing Step 1 Dataset...")
    step1_dataset = AussieStep1Dataset(
        sim_classifier_inputs, real_classifier_inputs, 
        w_sim=sim_data['weights'], w_real=real_data['weights']
    )
    step1_loader = DataLoader(step1_dataset, batch_size=args.dnn_batch_size, shuffle=True, num_workers=0)
    
    classifier = DeepDensityClassifier(sim_classifier_inputs.shape[1], args).to(device)
    opt1 = torch.optim.AdamW(classifier.parameters(), lr=args.lr_step1)
    step1_trainer = Step1Trainer(classifier, opt1, device)
    
    print(f">>> Training Step 1 Global Classifier for {args.epochs_step1} epochs...")
    for epoch in range(args.epochs_step1):
        loss = step1_trainer.train_epoch(step1_loader)
        if epoch % 5 == 0 or epoch == args.epochs_step1 - 1:
            print(f"    Epoch {epoch}/{args.epochs_step1} | BCE Loss: {loss:.4f}")

    # =========================================================================
    # 3. COMPUTE JPAC BASES
    # =========================================================================
    print(f">>> Pre-computing JPAC physics bases (L_max={args.l_max})...")
    basis_gen = JPACBasisGenerator(args.l_max, use_circular_pol=args.use_circular_pol)
    jpac_bases = basis_gen.compute(
        cos_theta=sim_data['cos_th'], phi=sim_data['phi'], pol_phi=sim_data['pol_phi'], 
        helicity=sim_data['helicity'], p_gamma_lin=args.p_gamma_lin, p_gamma_circ=args.p_gamma_circ
    )
    
    # =========================================================================
    # 4. STEP 2: TRAIN AUSSIE UNFOLDER (The MLP learns the resonances)
    # =========================================================================
    print(">>> Initializing Step 2 Dataset...")
    step2_dataset = AussieStep2Dataset(
        sim_classifier_inputs, scaled_sim_deps, jpac_bases, sample_weights=sim_data['weights']
    )
    step2_loader = DataLoader(step2_dataset, batch_size=args.unfolder_batch_size, shuffle=True, num_workers=0)
    
    args.num_dependents = len(dependents_list)
    unfolder = JPAC2Spin0Net(args).to(device)
    opt2 = torch.optim.AdamW(unfolder.parameters(), lr=args.lr_step2)
    step2_trainer = Step2AussieTrainer(classifier, unfolder, opt2, device)
    
    print(f">>> Training Step 2 AUSSIE Unfolder for {args.epochs_step2} epochs...")
    for epoch in range(args.epochs_step2):
        loss = step2_trainer.train_epoch(step2_loader)
        if epoch % 10 == 0 or epoch == args.epochs_step2 - 1:
            print(f"    Epoch {epoch}/{args.epochs_step2} | AutoDiff L1 Loss: {loss:.4f}")

    # =========================================================================
    # 5. KINEMATIC EXTRACTION (Zero-Integration)
    # =========================================================================
    print(">>> Extracting Moments directly from Continuous Unfolder Network...")
    unfolder.eval()
    
    mass_grid = np.linspace(args.mass_min, args.mass_max, args.n_bins, dtype=np.float32).reshape(-1, 1)
    extraction_deps = np.zeros((args.n_bins, args.num_dependents), dtype=np.float32)
    extraction_deps[:, 0] = mass_grid[:, 0]
    
    scaled_extraction_deps = dep_scaler.transform(extraction_deps)
    tensor_deps = torch.from_numpy(scaled_extraction_deps).to(device)
    
    with torch.no_grad():
        predicted_coefficients = unfolder.dependent_mlp(tensor_deps).cpu().numpy()
    
    # -------------------------------------------------------------------------
    # NATIVE NORMALIZATION (H0(0,0) = 1.0 internally, scaled correctly in plotter)
    # -------------------------------------------------------------------------
    h00_vals = predicted_coefficients[:, 0].reshape(-1, 1)
    predicted_coefficients = predicted_coefficients / h00_vals
    
    sz = (args.l_max + 1) * (args.l_max + 2) // 2
    predicted_coefficients[:, sz:2*sz] *= -1.0 # Align Alpha 1 sign
    
    # Force physical zeros
    idx = 0
    for L in range(args.l_max + 1):
        for M in range(0, L + 1):
            if M == 0:
                predicted_coefficients[:, 2*sz + idx] = 0.0 # Alpha 2
                if args.use_circular_pol:
                    predicted_coefficients[:, 3*sz + idx] = 0.0 # Alpha 3
            idx += 1

    os.makedirs(args.out_dir, exist_ok=True)
    num_alphas = 4 if args.use_circular_pol else 3
    ml_output_path = save_extracted_moments(
        predicted_coefficients, mass_grid, args.l_max, num_alphas, args.out_dir
    )
    print(f"\n>>> ML Extractions saved to {args.out_dir}")

    # =========================================================================
    # 6. PLOTTING CANVASES
    # =========================================================================
    print(">>> Generating Integrated Plot Canvases...")
    try:
        # We can safely use plot_canvas_grids directly, or the fast_plot_fix style logic internally.
        # Calling your standalone plot script ensures consistency.
        import subprocess
        subprocess.run([
            "python", "plot_moments.py", 
            "--ml_moments", ml_output_path, 
            "--truth_moments", args.truth_moments, 
            "--out_dir", args.plot_dir, 
            "--even_only"
        ], check=True)
    except Exception as e:
        print(f"Plotting fallback: {e}")
        plot_canvas_grids(
            ml_moments_path=ml_output_path, 
            truth_moments_path=args.truth_moments,
            out_dir=args.plot_dir, 
            even_m_only=True, 
            paper_h2=True
        )
    print(">>> Pipeline Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc_data", required=True)
    parser.add_argument("--real_data", required=True)
    parser.add_argument("--truth_moments", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--plot_dir", required=True)
    parser.add_argument("--dependents", default="Pi0Pi0_M")
    
    parser.add_argument("--cos_th_col", default="costheta_GJ_new")
    parser.add_argument("--phi_col", default="Phi_GJ_new")
    parser.add_argument("--pol_phi_col", default="polPhi")
    parser.add_argument("--helicity_col", default=None)
    
    parser.add_argument("--use_circular_pol", action="store_true")
    parser.add_argument("--l_max", type=int, default=6)
    parser.add_argument("--p_gamma_lin", type=float, default=0.35)
    parser.add_argument("--p_gamma_circ", type=float, default=0.85)
    
    parser.add_argument("--mass_min", type=float, default=0.28)
    parser.add_argument("--mass_max", type=float, default=2.0)
    parser.add_argument("--n_bins", type=int, default=100)
    
    # We use a robust MLP to capture continuous Breit-Wigner shapes globally
    parser.add_argument("--dnn_hidden_units", nargs='+', type=int, default=[1024,512,256, 128])
    parser.add_argument("--unfolder_hidden_units", nargs='+', type=int, default=[256,128, 64])
    
    parser.add_argument("--dnn_batch_size", type=int, default=16384)
    parser.add_argument("--unfolder_batch_size", type=int, default=8192)
    parser.add_argument("--epochs_step1", type=int, default=50)
    parser.add_argument("--epochs_step2", type=int, default=50)
    parser.add_argument("--lr_step1", type=float, default=1e-3)
    parser.add_argument("--lr_step2", type=float, default=5e-3)
    
    main(parser.parse_args())
