import os
import sys
import json
import math
import argparse
import subprocess
import numpy as np
import torch

# Import modularized codebase
from src.data.loader import load_root_data
from src.data.scaler import Float32StandardScaler
from src.data.dataset import (
    AussieStep1Dataset,
    AussieStep2Dataset,
    FastTensorDataLoader,
    split_train_val_indices,
)
from src.physics.jpac_basis_2spin0 import JPACBasisGenerator
from src.models.classifier import DeepDensityClassifier
from src.models.jpac_2spin0 import JPAC2Spin0Net
from src.core.trainer import (
    Step1Trainer,
    Step2AussieTrainer,
    TrainingConvergenceTracker,
    EMAWeights,
    compute_adaptive_batch_and_ema,
)
from src.core.uncertainties import (
    compute_analytic_sandwich_uncertainties,
    compute_warmstart_bootstrap_uncertainties,
)
from src.utils.extraction import save_extracted_moments
from src.utils.plotting import plot_canvas_grids
from src.utils.diagnostics import (
    plot_density_projections,
    compute_truth_chi2_tracker,
    plot_diagnostic_moments,
    compute_step1_step2_marginal_chi2,
    extract_normalized_moment_grid,
)


def _assemble_classifier_matrix(
    deps_array,
    angles_array,
    dep_scaler,
    fit_weights=None,
    mmap_path=None,
    chunk_size: int = 1_048_576,
):
    """
    Memory-safe feature matrix builder for 100M+ events:
      - Pre-allocates a single `(N, nd + n_ang)` float32 (or `np.memmap`) matrix,
      - Scales `deps_array` directly into `out[:, :nd]` and copies `angles_array` into
        `out[:, nd:]` in bounded `chunk_size` slices,
      - Returns `(out, out[:, :nd])` so `scaled_deps` is a zero-copy view of `out`!
    """
    n = len(deps_array)
    nd = deps_array.shape[1]
    na = angles_array.shape[1]
    shape = (n, nd + na)
    if mmap_path is not None:
        os.makedirs(os.path.dirname(mmap_path), exist_ok=True)
        out = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=shape)
    else:
        out = np.empty(shape, dtype=np.float32)

    if fit_weights is not None:
        dep_scaler.fit(deps_array, weights=fit_weights)
    dep_scaler.transform(deps_array, out=out[:, :nd])

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        out[s:e, nd:] = angles_array[s:e]
    if mmap_path is not None:
        out.flush()
    return out, out[:, :nd]


def _run_extraction_and_plots_for_slice(
    unfolder,
    classifier,
    sim_data,
    real_data,
    sim_classifier_inputs,
    real_classifier_inputs,
    scaled_sim_deps,
    sim_true_inputs,
    scaled_true_deps,
    dep_scaler,
    args,
    device,
    out_dir,
    plot_dir,
    truth_path,
    eval_t_override=None,
):
    mass_grid, predicted_coefficients = extract_normalized_moment_grid(
        unfolder, dep_scaler, args, device, eval_t_override=eval_t_override
    )

    uncertainties = None
    unc_diag = None
    if args.calc_uncertainties:
        t_str = f" (t={eval_t_override:.3f})" if eval_t_override is not None else ""
        print(f">>> Calculating Statistical Uncertainties{t_str} (Method: {args.uncertainty_method})...")
        if args.uncertainty_method == "analytic":
            uncertainties, unc_diag = compute_analytic_sandwich_uncertainties(
                unfolder_model=unfolder,
                sim_data=sim_data,
                real_data=real_data,
                dep_scaler=dep_scaler,
                args=args,
                device=device,
                bandwidth_gev=args.uncertainty_bw,
                return_diagnostics=True,
                eval_t_override=eval_t_override,
            )
        else:
            uncertainties = compute_warmstart_bootstrap_uncertainties(
                base_classifier=classifier,
                base_unfolder=unfolder,
                sim_classifier_inputs=sim_classifier_inputs,
                real_classifier_inputs=real_classifier_inputs,
                scaled_sim_deps=scaled_sim_deps,
                sim_weights=sim_data["weights"],
                real_weights=real_data["weights"],
                dep_scaler=dep_scaler,
                args=args,
                device=device,
                n_bootstraps=args.n_bootstraps,
                boot_epochs_s1=args.boot_epochs_step1,
                boot_epochs_s2=args.boot_epochs_step2,
                sim_true_inputs=sim_true_inputs,
                scaled_true_deps=scaled_true_deps,
                eval_t_override=eval_t_override,
            )

    os.makedirs(out_dir, exist_ok=True)
    if unc_diag is not None:
        with open(os.path.join(out_dir, "uncertainty_diagnostics.json"), "w") as jf:
            json.dump(unc_diag, jf, indent=2)
    num_alphas = 4 if args.use_circular_pol else 3
    ml_output_path = save_extracted_moments(
        predicted_coefficients,
        mass_grid,
        args.l_max,
        num_alphas,
        out_dir,
        uncertainties=uncertainties,
    )
    print(f">>> ML Extractions saved to {out_dir}")

    if truth_path and os.path.exists(truth_path):
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        final_plotter_script = os.path.join(current_script_dir, "src", "utils", "plot_moments.py")
        try:
            subprocess.run(
                [
                    sys.executable,
                    final_plotter_script,
                    "--ml_moments",
                    ml_output_path,
                    "--truth_moments",
                    truth_path,
                    "--out_dir",
                    plot_dir,
                    "--mass_min",
                    str(args.mass_min),
                    "--mass_max",
                    str(args.mass_max),
                    "--l_scale",
                    str(args.plot_l_scale),
                    "--even_only",
                ],
                check=True,
            )
        except Exception as e:
            print(f"Plotting fallback: {e}")
            plot_canvas_grids(
                ml_moments_path=ml_output_path,
                truth_moments_path=truth_path,
                out_dir=plot_dir,
                even_m_only=True,
                paper_h2=True,
                l_scale=args.plot_l_scale,
            )


def main(args):
    eff_seed = int(args.seed) if args.seed is not None and int(args.seed) >= 0 else None
    if eff_seed is not None:
        np.random.seed(eff_seed)
        torch.manual_seed(eff_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(eff_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Using device: {device}" + (f" (seed={eff_seed})" if eff_seed is not None else " (unseeded)"))

    mmap_dir = args.mmap_dir
    if args.out_of_core and not mmap_dir:
        mmap_dir = os.path.join(args.out_dir, "_mmap_cache")

    # =========================================================================
    # 1. LOAD AND SCALE DATA (Chunk-Streamed, Optional Truth & sWeight/drWeight)
    # =========================================================================
    print(f">>> Loading global ROOT data (Mask: [{args.mass_min}, {args.mass_max}] GeV)...")
    dependents_list = [c.strip() for c in args.dependents.split(",") if c.strip()]
    args.num_dependents = len(dependents_list)
    primary_mass_col = dependents_list[0]

    mc_w_col = args.mc_weight_col if args.mc_weight_col is not None else args.weight_col
    real_w_col = args.real_weight_col if args.real_weight_col is not None else args.weight_col

    sim_data = load_root_data(
        args.mc_data,
        dependents_list,
        cos_th_col=args.cos_th_col,
        phi_col=args.phi_col,
        pol_phi_col=args.pol_phi_col,
        helicity_col=args.helicity_col,
        use_circular_pol=args.use_circular_pol,
        weight_col=mc_w_col,
        max_events=args.max_mc_events,
        clip_percentile=args.clip_weight_percentile,
        mass_col=primary_mass_col,
        mass_min=args.mass_min,
        mass_max=args.mass_max,
        load_truth_branches=not args.ignore_truth_branches,
        truth_prefix=args.truth_prefix,
        truth_suffix=args.truth_suffix,
        cos_th_true_col=args.cos_th_true_col,
        phi_true_col=args.phi_true_col,
        pol_phi_true_col=args.pol_phi_true_col,
        helicity_true_col=args.helicity_true_col,
        mmap_dir=mmap_dir,
        mmap_tag="sim",
    )

    real_data = load_root_data(
        args.real_data,
        dependents_list,
        cos_th_col=args.cos_th_col,
        phi_col=args.phi_col,
        pol_phi_col=args.pol_phi_col,
        helicity_col=args.helicity_col,
        use_circular_pol=args.use_circular_pol,
        weight_col=real_w_col,
        sweight_col=args.real_sweight_col,
        max_events=args.max_real_events,
        clip_percentile=args.clip_weight_percentile,
        mass_col=primary_mass_col,
        mass_min=args.mass_min,
        mass_max=args.mass_max,
        load_truth_branches=False,
        mmap_dir=mmap_dir,
        mmap_tag="real",
    )

    args.has_truth_branches = bool(sim_data.get("has_truth_branches", False))
    rw_stats = real_data["weight_stats"]
    sw_stats = sim_data["weight_stats"]
    # Scale Step-1 curvature regularization by true Kish / sPlot effective signal statistics!
    args.n_real_events = max(int(round(rw_stats["n_eff"])), 1000)
    args.has_negative_weights = bool(rw_stats["has_negative"] or sw_stats["has_negative"])

    print(f"    MC Events retained:   {len(sim_data['weights'])}")
    print(f"    Real Events retained: {len(real_data['weights'])}")
    if sim_data["has_custom_weights"]:
        print(
            f"    [WEIGHTS] MC ({mc_w_col}): sum(w)={sw_stats['w_sum']:.1f}, "
            f"min={sw_stats['w_min']:+.3f}, max={sw_stats['w_max']:+.3f}, N_eff={sw_stats['n_eff']:.1f}"
        )
    if real_data["has_custom_weights"]:
        print(
            f"    [WEIGHTS] Real ({real_w_col}): sum(w)={rw_stats['w_sum']:.1f}, "
            f"min={rw_stats['w_min']:+.3f} (neg={rw_stats['frac_neg']*100.0:.1f}%), "
            f"max={rw_stats['w_max']:+.3f}, N_eff={rw_stats['n_eff']:.1f}"
        )
    if real_data["has_custom_sweights"]:
        print(
            f"    [WEIGHTS] Propagating exact quadratic sWeight variance from '{args.real_sweight_col}' "
            f"(Glazier & Tyson 2025; Langenbruch 2022)."
        )
    if args.has_truth_branches:
        tmap = sim_data.get("truth_branch_map", {})
        map_str = ", ".join(f"{r}->{t}" for r, t in tmap.items())
        print(
            f"    [INFO] MC Generator Truth Branches loaded for AUSSIE Resolution Deconvolution ({map_str})."
        )

    if args.num_dependents > 1:
        w_r = real_data["weights"]
        w_sum = max(float(np.sum(w_r, dtype=np.float64)), 1e-12)
        args.default_secondary_deps = [
            float(np.sum(real_data["dependents"][:, j].astype(np.float64) * w_r, dtype=np.float64) / w_sum)
            for j in range(1, args.num_dependents)
        ]
        sec_src = sim_data["true_dependents"] if args.has_truth_branches else sim_data["dependents"]
        args.secondary_bounds = [
            (float(np.min(sec_src[:, j])), float(np.max(sec_src[:, j])))
            for j in range(1, args.num_dependents)
        ]
        rng_sec = np.random.default_rng(eff_seed if eff_seed is not None else 42)
        q_sub = rng_sec.choice(len(sec_src), size=min(512, len(sec_src)), replace=False)
        args.secondary_mc_samples = sec_src[q_sub, 1:].astype(np.float32).copy()
        args.secondary_mc_weights = sim_data["weights"][q_sub].astype(np.float64).copy()
    else:
        args.default_secondary_deps = []
        args.secondary_bounds = []
        args.secondary_mc_samples = None
        args.secondary_mc_weights = None

    print(">>> Scaling continuous features...")
    dep_scaler = Float32StandardScaler()
    mp = (lambda name: os.path.join(mmap_dir, f"{name}.mmap")) if mmap_dir else (lambda _: None)
    sim_classifier_inputs, scaled_sim_deps = _assemble_classifier_matrix(
        sim_data["dependents"],
        sim_data["angles"],
        dep_scaler,
        fit_weights=sim_data["weights"],
        mmap_path=mp("sim_inputs"),
    )
    real_classifier_inputs, _ = _assemble_classifier_matrix(
        real_data["dependents"],
        real_data["angles"],
        dep_scaler,
        fit_weights=None,
        mmap_path=mp("real_inputs"),
    )
    if args.has_truth_branches:
        sim_true_inputs, scaled_true_deps = _assemble_classifier_matrix(
            sim_data["true_dependents"],
            sim_data["true_angles"],
            dep_scaler,
            fit_weights=None,
            mmap_path=mp("sim_true_inputs"),
        )
    else:
        sim_true_inputs = sim_classifier_inputs
        scaled_true_deps = scaled_sim_deps

    diagnostic_mass = (args.mass_min + args.mass_max) / 2.0

    # =========================================================================
    # 2. STEP 1: TRAIN GLOBAL DEEP CLASSIFIER (BREGMAN-RIESZ + RESIDUAL STAGES)
    # =========================================================================
    print(">>> Initializing Step 1 Dataset...")
    step1_dataset = AussieStep1Dataset(
        sim_classifier_inputs,
        real_classifier_inputs,
        w_sim=sim_data["weights"],
        w_real=real_data["weights"],
    )
    s1_train_idx, s1_val_idx = split_train_val_indices(
        len(step1_dataset),
        val_frac=args.val_split,
        seed=eff_seed if eff_seed is not None else np.random.randint(0, 1_000_000),
        dataset=step1_dataset,
    )

    if args.step1_loss.lower() == "auto":
        if args.has_negative_weights:
            args.effective_step1_loss = "riesz_ls"
            print(
                "    [BREGMAN-RIESZ] Negative event weights (sWeights) detected -> "
                "auto-selecting strictly lower-bounded Least-Squares Riesz loss ('riesz_ls')!"
            )
        else:
            args.effective_step1_loss = "bce"
    else:
        args.effective_step1_loss = args.step1_loss.lower()
        if args.has_negative_weights and args.effective_step1_loss == "bce":
            print(
                "    [WEIGHTS] Negative weights with 'bce' selected -> activating smooth logit floor "
                "bounding to prevent negative-weight unboundedness."
            )

    eff_bs1, eff_ema1 = compute_adaptive_batch_and_ema(
        len(s1_train_idx), args.dnn_batch_size, args.epochs_step1, args.ema_decay
    )
    if eff_bs1 != args.dnn_batch_size or abs(eff_ema1 - args.ema_decay) > 1e-4:
        print(
            f"    [ADAPTIVE] Sample-size scaling Step 1: batch_size {args.dnn_batch_size} -> {eff_bs1}, "
            f"ema_decay {args.ema_decay:.4f} -> {eff_ema1:.4f} (>=64 updates/epoch)."
        )
    step1_loader = FastTensorDataLoader(
        step1_dataset, batch_size=eff_bs1, shuffle=True, indices=s1_train_idx
    )
    step1_val_loader = FastTensorDataLoader(
        step1_dataset, batch_size=max(eff_bs1, 16384), shuffle=False, indices=s1_val_idx
    )

    if (
        not args.pure_mlp_classifier
        and "--dnn_hidden_units" in sys.argv
        and "--kin_hidden_units" not in sys.argv
    ):
        print(
            f"    [INFO] Semiparametric Step-1 active (kin_hidden_units={args.kin_hidden_units}, "
            f"joint_hidden_units={args.joint_hidden_units}); note --dnn_hidden_units applies only "
            f"with --pure_mlp_classifier (use --kin_hidden_units to resize the semiparametric trunk)."
        )
    classifier = DeepDensityClassifier(sim_classifier_inputs.shape[1], args).to(device)
    classifier.fit_acceptance_preconditioner(
        sim_classifier_inputs, sim_data["weights"], device
    )
    opt1 = torch.optim.AdamW(
        classifier.build_optimizer_param_groups(args.lr_step1), lr=args.lr_step1
    )
    step1_trainer = Step1Trainer(
        classifier,
        opt1,
        device,
        total_epochs=args.epochs_step1,
        ema_decay=eff_ema1,
        loss_type=args.effective_step1_loss,
    )

    tracker_1 = TrainingConvergenceTracker(
        patience=args.convergence_patience_step1,
        tol=args.convergence_tol,
        min_epochs=min(max(20, int(0.40 * args.epochs_step1)), 45),
        snapshot_from_start=False,
    )

    print(
        f">>> Training Step 1 Global Classifier ({args.effective_step1_loss.upper()} Loss) "
        f"for max {args.epochs_step1} epochs..."
    )
    for epoch in range(args.epochs_step1):
        loss = step1_trainer.train_epoch(step1_loader)
        val_loss, closure_chi2 = step1_trainer.evaluate(step1_val_loader)
        is_converged = tracker_1(
            loss, classifier, val_loss=val_loss, ema_helper=step1_trainer.ema
        )

        if epoch % 5 == 0 or epoch == args.epochs_step1 - 1:
            plateau_str = (
                f"| Plateau: {tracker_1.stabilized_count}/{tracker_1.patience}"
                if args.convergence_patience_step1 > 0
                else "| Early Stop Disabled"
            )
            print(
                f"    Epoch {epoch:03d}/{args.epochs_step1} | Train: {loss:.4f} | "
                f"Val: {val_loss:.4f} | ScoreChi2: {closure_chi2:.2f} | "
                f"dRel: {tracker_1.rel_change:.2e} {plateau_str}"
            )

        if epoch % args.diagnostic_freq == 0 or epoch == args.epochs_step1 - 1:
            with step1_trainer.ema.average_parameters(classifier):
                plot_density_projections(
                    classifier,
                    "step1",
                    epoch,
                    diagnostic_mass,
                    dep_scaler,
                    args,
                    device,
                    out_dir=os.path.join(args.plot_dir, "diagnostics"),
                    sim_data=sim_data,
                )

        if is_converged:
            print(f"    [!] Step 1 Convergence criteria met at epoch {epoch}.")
            break

    tracker_1.restore_weights(classifier)
    step1_trainer.ema = EMAWeights(classifier, decay=eff_ema1)
    classifier.eval()

    if args.residual_stages > 0:
        step1_trainer.train_residual_stages(step1_loader, step1_val_loader, args)
        classifier.eval()

    if args.calibrate_step1 and not args.no_calibrate_step1:
        classifier.fit_bregman_calibration(
            step1_val_loader, device, loss_type=args.effective_step1_loss
        )
        classifier.eval()

    if args.enable_stage1_deconv and not args.no_stage1_deconv:
        classifier.fit_stage1_smearing_deconvolution(
            sim_classifier_inputs,
            sim_data["weights"],
            real_classifier_inputs,
            real_data["weights"],
            device,
            tau_a0=args.stage1_deconv_tau,
        )
        classifier.eval()

    plot_density_projections(
        classifier,
        "step1_final",
        epoch,
        diagnostic_mass,
        dep_scaler,
        args,
        device,
        out_dir=os.path.join(args.plot_dir, "diagnostics"),
        sim_data=sim_data,
    )

    # =========================================================================
    # 3. COMPUTE JPAC BASES (Only required for precomputed kernel losses)
    # =========================================================================
    if args.step2_loss.lower() in (
        "autodiff",
        "aussie_autodiff",
        "aussie_ntk",
        "spatial_autodiff",
        "mse",
    ):
        print(f">>> Using differentiable Cartesian JPAC basis on GPU (L_max={args.l_max})...")
        jpac_bases = None
    else:
        print(f">>> Pre-computing JPAC physics bases (L_max={args.l_max})...")
        basis_gen = JPACBasisGenerator(args.l_max, use_circular_pol=args.use_circular_pol)
        b_cos = sim_data["true_cos_th"] if args.has_truth_branches else sim_data["cos_th"]
        b_phi = sim_data["true_phi"] if args.has_truth_branches else sim_data["phi"]
        b_pol = sim_data["true_pol_phi"] if args.has_truth_branches else sim_data["pol_phi"]
        b_hel = sim_data["true_helicity"] if args.has_truth_branches else sim_data["helicity"]
        jpac_bases = basis_gen.compute(
            cos_theta=b_cos,
            phi=b_phi,
            pol_phi=b_pol,
            helicity=b_hel,
            p_gamma_lin=args.p_gamma_lin,
            p_gamma_circ=args.p_gamma_circ,
        )

    # =========================================================================
    # 4. STEP 2: TRAIN AUSSIE UNFOLDER (WITH S1-S2 DECONVERGENCE GUARD & RESTART)
    # =========================================================================
    print(">>> Initializing Step 2 Dataset...")
    n_sim_tot = len(sim_classifier_inputs)
    if args.max_step2_events is not None and 0 < args.max_step2_events < n_sim_tot:
        rng_s2 = np.random.default_rng((eff_seed if eff_seed is not None else 42) + 777)
        s2_sub = np.sort(rng_s2.choice(n_sim_tot, size=int(args.max_step2_events), replace=False))
        s2_sim_in = sim_classifier_inputs[s2_sub]
        s2_sim_deps = scaled_sim_deps[s2_sub]
        s2_weights = sim_data["weights"][s2_sub]
        s2_true_in = sim_true_inputs[s2_sub]
        s2_true_deps = scaled_true_deps[s2_sub]
        s2_bases = {k: v[s2_sub] for k, v in jpac_bases.items()} if jpac_bases is not None else None
        s2_sim_dict = {
            k: (v[s2_sub] if isinstance(v, np.ndarray) and len(v) == n_sim_tot else v)
            for k, v in sim_data.items()
        }
        print(f"    [STEP 2 SUBSAMPLE] Using {len(s2_sub)} / {n_sim_tot} accepted MC events for Step 2.")
    else:
        s2_sim_in = sim_classifier_inputs
        s2_sim_deps = scaled_sim_deps
        s2_weights = sim_data["weights"]
        s2_true_in = sim_true_inputs
        s2_true_deps = scaled_true_deps
        s2_bases = jpac_bases
        s2_sim_dict = sim_data

    step2_dataset = AussieStep2Dataset(
        s2_sim_in,
        s2_sim_deps,
        jpac_bases_dict=s2_bases,
        sample_weights=s2_weights,
        Z_true_sim=s2_true_in,
        true_dependents_sim=s2_true_deps,
    )
    base_s2_seed = eff_seed if eff_seed is not None else np.random.randint(0, 1_000_000)
    s2_train_idx, s2_val_idx = split_train_val_indices(
        len(step2_dataset),
        val_frac=args.val_split,
        seed=base_s2_seed,
    )
    is_ustat_s2 = args.step2_loss.lower() in (
        "aussie_autodiff",
        "aussie_ntk",
        "imq",
        "gaussian",
    ) or (args.step2_loss.lower() == "autodiff" and args.has_truth_branches)
    eff_bs2, eff_ema2 = compute_adaptive_batch_and_ema(
        len(s2_train_idx),
        args.unfolder_batch_size,
        args.epochs_step2,
        args.ema_decay,
        min_steps_per_epoch=16 if is_ustat_s2 else 64,
        min_batch_size=(
            min(4096, max(256, len(s2_train_idx)))
            if is_ustat_s2
            else min(1024, max(64, len(s2_train_idx) // 4))
        ),
    )
    if eff_bs2 != args.unfolder_batch_size or abs(eff_ema2 - args.ema_decay) > 1e-4:
        print(
            f"    [ADAPTIVE] Sample-size scaling Step 2: batch_size {args.unfolder_batch_size} -> {eff_bs2}, "
            f"ema_decay {args.ema_decay:.4f} -> {eff_ema2:.4f}."
        )
    step2_val_loader = FastTensorDataLoader(
        step2_dataset, batch_size=max(eff_bs2, 8192), shuffle=False, indices=s2_val_idx
    )

    steps_per_ep_s2 = max(1, math.ceil(len(s2_train_idx) / eff_bs2))
    # Calibrate Step-2 peak learning rate on massive MC samples (e.g. 5M-100M events where
    # hundreds/thousands of updates happen per epoch) to prevent Adam overshoot near Loss ~ 0:
    lr_step_scale = min(1.0, math.sqrt(128.0 / float(steps_per_ep_s2)))
    base_lr2 = float(args.lr_step2) * lr_step_scale
    if lr_step_scale < 0.99:
        print(
            f"    [ADAPTIVE] Large MC step density ({steps_per_ep_s2} steps/epoch) -> "
            f"calibrating Step-2 LR {args.lr_step2:.2e} -> {base_lr2:.2e}."
        )

    damping_pre = (
        2e-4
        if len(s2_train_idx) >= 20_000
        else max(2e-4, 4.0 / max(len(s2_train_idx), 100))
    )
    wd_s2 = (
        max(1e-5, 2.0 / max(len(s2_train_idx), 100))
        if (is_ustat_s2 and len(s2_train_idx) < 20_000)
        else 1e-6
    )

    max_attempts = 1 + max(0, int(args.max_step2_restarts))
    global_best_s1s2 = float("inf")
    global_best_state = None
    unfolder = None

    for attempt in range(max_attempts):
        attempt_seed = base_s2_seed + 1009 * attempt
        np.random.seed(attempt_seed)
        torch.manual_seed(attempt_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(attempt_seed)

        step2_loader = FastTensorDataLoader(
            step2_dataset, batch_size=eff_bs2, shuffle=True, indices=s2_train_idx
        )
        unfolder = JPAC2Spin0Net(args).to(device)
        unfolder.fit_acceptance_preconditioner(s2_sim_dict, device, damping=damping_pre)

        attempt_lr = base_lr2 * (0.60 ** attempt)
        opt2 = torch.optim.AdamW(
            unfolder.parameters(), lr=attempt_lr, weight_decay=wd_s2, eps=1e-6
        )
        step2_trainer = Step2AussieTrainer(
            classifier,
            unfolder,
            opt2,
            device,
            loss_type=args.step2_loss,
            kernel_scale=args.kernel_scale,
            total_epochs=args.epochs_step2,
            positivity_weight=args.positivity_weight,
            ema_decay=eff_ema2,
            has_truth_branches=args.has_truth_branches,
            mse_eval_space=args.mse_eval_space,
        )
        # --- FIX: Fit the ZCA Whitening Matrix before any forward passes ---
        if getattr(step2_trainer, 'aussie_ad_loss_fn', None) is not None and hasattr(step2_trainer.aussie_ad_loss_fn, 'fit_whitening'):
            print(f"    [ZCA Whitening] Fitting preconditioning matrix for {args.step2_loss.upper()}...")
            step2_trainer.aussie_ad_loss_fn.fit_whitening(step2_loader)
        
        # -------------------------------------------------------------------
        
        # Snapshot best S1-S2 checkpoint starting immediately from Epoch 0, while capping
        # early-stopping warmup at <= 25 epochs so converged 160-epoch runs stop cleanly!
        tracker_2 = TrainingConvergenceTracker(
            patience=args.convergence_patience_step2,
            tol=args.convergence_tol,
            min_epochs=min(max(18, int(0.45 * args.epochs_step2)), 55),
            moment_tol=args.moment_tol,
            kkt_z_tol=args.kkt_z_tol,
            snapshot_from_start=True,
            moment_proj=unfolder.obs_moment_proj,
        )

        unfolder.eval()
        _, _, _, init_s1s2_chi2 = step2_trainer.evaluate_validation(
            step2_val_loader, return_s1s2_chi2=True
        )
        if attempt == 0:
            print(">>> Generating Epoch -1 Initialization Diagnostics (Pre-Training)...")
            epoch_chi2 = compute_truth_chi2_tracker(unfolder, dep_scaler, args, device)
            s1_s2_4pi = compute_step1_step2_marginal_chi2(
                classifier, unfolder, diagnostic_mass, dep_scaler, args, device
            )
            print(
                f"    Epoch -01/{args.epochs_step2} | Truth Chi2: {epoch_chi2:.4f} | "
                f"S1-S2(4pi@m0): {s1_s2_4pi:.4f} | S1-S2(Val): {init_s1s2_chi2:.5f}"
            )
            plot_density_projections(
                unfolder,
                "step2",
                -1,
                diagnostic_mass,
                dep_scaler,
                args,
                device,
                out_dir=os.path.join(args.plot_dir, "diagnostics"),
                ref_step1_model=classifier,
                sim_data=s2_sim_dict,
            )
            plot_diagnostic_moments(
                unfolder,
                dep_scaler,
                args,
                device,
                -1,
                out_dir=os.path.join(args.plot_dir, "diagnostics"),
            )
            print(
                f">>> Training Step 2 AUSSIE Unfolder ({step2_trainer.effective_loss_type.upper()} Loss) "
                f"for max {args.epochs_step2} epochs..."
            )
        else:
            print(
                f">>> [STEP 2 RESTART {attempt}/{max_attempts - 1}] Re-initializing with seed={attempt_seed}, "
                f"lr={attempt_lr:.2e}..."
            )

        n_rollbacks = 0
        need_seed_restart = False
        for epoch in range(args.epochs_step2):
            loss = step2_trainer.train_epoch(step2_loader, epoch_idx=epoch)
            val_loss, kkt_max_z, sector_rms, s1s2_chi2 = step2_trainer.evaluate_validation(
                step2_val_loader, return_s1s2_chi2=True
            )

            # Live S1-S2 Deconvergence Guard: catch spikes before corrupted weights overwrite EMA
            if epoch >= 3 and tracker_2.check_deconvergence(s1s2_chi2, loss):
                n_rollbacks += 1
                print(
                    f"    [!] [S1-S2 DECONVERGENCE GUARD] Epoch {epoch:03d}: S1-S2 spiked "
                    f"({tracker_2.best_loss:.5f} [ep {tracker_2.best_epoch}] -> {s1s2_chi2:.5f}). "
                    f"Reverting to best S1-S2 checkpoint & halving LR!"
                )
                tracker_2.rollback_to_best(
                    unfolder, ema_helper=step2_trainer.ema, optimizer=opt2, lr_decay=0.5
                )
                val_loss, kkt_max_z, sector_rms, s1s2_chi2 = step2_trainer.evaluate_validation(
                    step2_val_loader, return_s1s2_chi2=True
                )
                if n_rollbacks >= 2 and attempt + 1 < max_attempts:
                    need_seed_restart = True
                    break

            with step2_trainer.ema.average_parameters(unfolder):
                _, curr_moments = extract_normalized_moment_grid(unfolder, dep_scaler, args, device)

            is_converged = tracker_2(
                loss,
                unfolder,
                val_loss=val_loss,
                ema_helper=step2_trainer.ema,
                moment_snapshot=curr_moments,
                kkt_max_z=kkt_max_z,
                checkpoint_metric=s1s2_chi2,
            )

            if epoch % 5 == 0 or epoch == args.epochs_step2 - 1:
                with step2_trainer.ema.average_parameters(unfolder):
                    epoch_chi2 = compute_truth_chi2_tracker(unfolder, dep_scaler, args, device)
                sec_parts = [
                    f"a0:{sector_rms['a0']:.4f}",
                    f"a1:{sector_rms['a1']:.4f}",
                    f"a2:{sector_rms['a2']:.4f}",
                ]
                if "a3" in sector_rms:
                    sec_parts.append(f"a3:{sector_rms['a3']:.4f}")
                sec_str = f"S1S2_Acc[{', '.join(sec_parts)}]"
                chi2_str = (
                    f"| S1S2: {s1s2_chi2:.5f} | KKT_Z: {kkt_max_z:.1f} | "
                    f"dH_max: {tracker_2.moment_max_delta:.2e} | {sec_str} | Truth Chi2: {epoch_chi2:.5f}"
                )
                plateau_str = (
                    f"| Plateau: {tracker_2.stabilized_count}/{tracker_2.patience}"
                    if args.convergence_patience_step2 > 0
                    else "| Early Stop Disabled"
                )
                print(
                    f"    Epoch {epoch:03d}/{args.epochs_step2} | Train: {loss:.4f} | "
                    f"Val: {val_loss:.4f} | dRel: {tracker_2.rel_change:.2e} {plateau_str} {chi2_str}"
                )

            if attempt == 0 and (epoch % args.diagnostic_freq == 0 or epoch == args.epochs_step2 - 1):
                with step2_trainer.ema.average_parameters(unfolder):
                    plot_density_projections(
                        unfolder,
                        "step2",
                        epoch,
                        diagnostic_mass,
                        dep_scaler,
                        args,
                        device,
                        out_dir=os.path.join(args.plot_dir, "diagnostics"),
                        ref_step1_model=classifier,
                        sim_data=s2_sim_dict,
                    )
                    plot_diagnostic_moments(
                        unfolder,
                        dep_scaler,
                        args,
                        device,
                        epoch,
                        out_dir=os.path.join(args.plot_dir, "diagnostics"),
                    )

            if is_converged:
                print(
                    f"    [!] Step 2 Convergence criteria met at epoch {epoch} "
                    f"(Best S1-S2: {tracker_2.best_loss:.5f} @ epoch {tracker_2.best_epoch})."
                )
                break

        tracker_2.restore_weights(unfolder)
        if tracker_2.best_loss < global_best_s1s2:
            global_best_s1s2 = tracker_2.best_loss
            global_best_state = {k: v.detach().cpu().clone() for k, v in unfolder.state_dict().items()}

        failed_improvement = tracker_2.best_loss > 0.75 * max(init_s1s2_chi2, 1e-6)
        if not need_seed_restart and not failed_improvement:
            break
        if attempt + 1 < max_attempts:
            print(
                f"    [!] Step 2 attempt {attempt + 1} flagged unstable S1-S2 ({tracker_2.best_loss:.5f}); "
                f"triggering fresh-seed restart..."
            )

    if global_best_state is not None:
        unfolder.load_state_dict({k: v.to(device) for k, v in global_best_state.items()})
    unfolder.eval()
    plot_density_projections(
        unfolder,
        "step2_final",
        tracker_2.best_epoch if tracker_2.best_epoch >= 0 else epoch,
        diagnostic_mass,
        dep_scaler,
        args,
        device,
        out_dir=os.path.join(args.plot_dir, "diagnostics"),
        ref_step1_model=classifier,
        sim_data=s2_sim_dict,
    )

    # =========================================================================
    # 5. KINEMATIC EXTRACTION, UNCERTAINTIES & PLOTTING (1D or Multi-t Slices)
    # =========================================================================
    print(">>> Extracting Moments directly from Continuous Unfolder Network...")
    _run_extraction_and_plots_for_slice(
        unfolder=unfolder,
        classifier=classifier,
        sim_data=sim_data,
        real_data=real_data,
        sim_classifier_inputs=sim_classifier_inputs,
        real_classifier_inputs=real_classifier_inputs,
        scaled_sim_deps=scaled_sim_deps,
        sim_true_inputs=sim_true_inputs,
        scaled_true_deps=scaled_true_deps,
        dep_scaler=dep_scaler,
        args=args,
        device=device,
        out_dir=args.out_dir,
        plot_dir=args.plot_dir,
        truth_path=args.truth_moments,
        eval_t_override=args.eval_t,
    )

    if args.eval_t_slices:
        truth_list = (
            args.truth_t_slices if args.truth_t_slices else [args.truth_moments] * len(args.eval_t_slices)
        )
        if len(truth_list) != len(args.eval_t_slices):
            raise ValueError("--truth_t_slices must have the same length as --eval_t_slices")
        for t_val, t_truth in zip(args.eval_t_slices, truth_list):
            t_tag = f"t_{t_val:.2f}".replace(".", "p")
            print(f"\n>>> Extracting 2D Conditional Slice at t = {t_val:.3f} GeV^2...")
            _run_extraction_and_plots_for_slice(
                unfolder=unfolder,
                classifier=classifier,
                sim_data=sim_data,
                real_data=real_data,
                sim_classifier_inputs=sim_classifier_inputs,
                real_classifier_inputs=real_classifier_inputs,
                scaled_sim_deps=scaled_sim_deps,
                sim_true_inputs=sim_true_inputs,
                scaled_true_deps=scaled_true_deps,
                dep_scaler=dep_scaler,
                args=args,
                device=device,
                out_dir=os.path.join(args.out_dir, t_tag),
                plot_dir=os.path.join(args.plot_dir, t_tag),
                truth_path=t_truth,
                eval_t_override=t_val,
            )

    print(">>> Pipeline Complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc_data", required=True)
    parser.add_argument("--real_data", required=True)
    parser.add_argument("--truth_moments", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--plot_dir", required=True)
    parser.add_argument("--dependents", default="Pi0Pi0_M")

    parser.add_argument("--cos_th_col", default="costheta_GJ_new")
    parser.add_argument("--phi_col", default="Phi_GJ_new")
    parser.add_argument("--pol_phi_col", default="polPhi")
    parser.add_argument("--helicity_col", default=None)

    # Event Weight, Signed sWeight, and drWeight Options
    parser.add_argument(
        "--weight_col",
        default=None,
        help="Shared event weight branch name if present in both MC and real ROOT trees.",
    )
    parser.add_argument(
        "--real_weight_col",
        default=None,
        help="Event weight branch in real_data (supports signed sWeights or positive drWeights).",
    )
    parser.add_argument(
        "--mc_weight_col",
        default=None,
        help="Event weight branch in mc_data (generator/efficiency weights).",
    )
    parser.add_argument(
        "--real_sweight_col",
        default=None,
        help="Original signed sWeights branch in real_data for exact sum(w_sw^2) uncertainty propagation when training on positive drWeights.",
    )
    parser.add_argument(
        "--clip_weight_percentile",
        type=float,
        default=100.0,
        help="Optional symmetric |w| outlier clipping percentile (<100 enables clipping; default 100 preserves exact sWeights).",
    )

    # Large-Scale / 100M-Event Streaming & Out-of-Core Options
    parser.add_argument("--max_mc_events", type=int, default=None)
    parser.add_argument("--max_real_events", type=int, default=None)
    parser.add_argument(
        "--out_of_core",
        action="store_true",
        help="Store feature arrays in disk-backed np.memmap files for 50M-100M+ event datasets on limited RAM.",
    )
    parser.add_argument(
        "--mmap_dir",
        type=str,
        default=None,
        help="Optional directory for disk-backed np.memmap buffers (implies out-of-core streaming).",
    )

    parser.add_argument("--use_circular_pol", action="store_true")
    parser.add_argument("--l_max", type=int, default=6)
    parser.add_argument("--p_gamma_lin", type=float, default=0.35)
    parser.add_argument("--p_gamma_circ", type=float, default=0.65)

    parser.add_argument("--mass_min", type=float, default=0.28)
    parser.add_argument("--mass_max", type=float, default=2.0)
    parser.add_argument("--n_bins", type=int, default=100)

    # Multi-dimensional slice extraction & plotting options
    parser.add_argument("--eval_t", type=float, default=None)
    parser.add_argument("--eval_t_slices", nargs="*", type=float, default=None)
    parser.add_argument("--truth_t_slices", nargs="*", type=str, default=None)
    parser.add_argument(
        "--no_integrate_secondary",
        action="store_true",
        help="Evaluate top-level multi-D moments at fixed mean secondary kinematics instead of integrating over secondary variables.",
    )
    parser.add_argument(
        "--plot_l_scale",
        type=str,
        default="2L+1",
        choices=["2L+1", "sqrt_2L+1", "none"],
    )
    parser.add_argument("--ignore_truth_branches", action="store_true")
    parser.add_argument(
        "--truth_prefix",
        type=str,
        default="",
        help="Prefix for generator-level MC truth branch names (e.g. 'true_' or 'mc_').",
    )
    parser.add_argument(
        "--truth_suffix",
        type=str,
        default="_true",
        help="Suffix for generator-level MC truth branch names (default: '_true'; pass '' if using prefix).",
    )
    parser.add_argument("--cos_th_true_col", type=str, default=None)
    parser.add_argument("--phi_true_col", type=str, default=None)
    parser.add_argument("--pol_phi_true_col", type=str, default=None)
    parser.add_argument("--helicity_true_col", type=str, default=None)
    parser.add_argument(
        "--mse_eval_space",
        type=str,
        default="reco",
        choices=["reco", "truth"],
    )

    parser.add_argument(
        "--kin_hidden_units",
        nargs="+",
        type=int,
        default=[256, 128],
        help="Hidden layer widths of the semiparametric Step-1 kinematic harmonic trunk (default: 256 128).",
    )
    parser.add_argument(
        "--joint_hidden_units",
        nargs="+",
        type=int,
        default=[192, 96],
        help="Hidden layer widths of the semiparametric Step-1 joint residual branch (default: 192 96).",
    )
    parser.add_argument("--dnn_hidden_units", nargs="+", type=int, default=[1024, 512, 256, 128])
    parser.add_argument(
        "--dnn_activation",
        type=str,
        default="silu",
        choices=["silu", "swish", "gelu", "relu", "tanh"],
    )
    parser.add_argument("--dnn_dropout_1", type=float, default=0.0)
    parser.add_argument("--dnn_dropout_2", type=float, default=0.0)
    parser.add_argument("--dnn_use_batchnorm", action="store_true")
    parser.add_argument("--no_periodic_embedding", action="store_true")
    parser.add_argument(
        "--pure_mlp_classifier",
        action="store_true",
        help="Disable physics-informed semiparametric harmonic Step-1 branch and use legacy unstructured MLP.",
    )
    parser.add_argument(
        "--step1_loss",
        type=str,
        default="auto",
        choices=["auto", "bce", "riesz_ls", "kl"],
        help="Step-1 Bregman-Riesz divergence ('auto': 'bce' for w>=0, 'riesz_ls' for negative sWeights).",
    )
    parser.add_argument(
        "--calibrate_step1",
        action="store_true",
        default=True,
        help="Apply zero-detriment 2-parameter post-hoc Bregman calibration on held-out Step-1 validation split.",
    )
    parser.add_argument(
        "--no_calibrate_step1",
        action="store_true",
        help="Disable post-hoc Step-1 Bregman validation calibration.",
    )

    # Differentiable Step-1 Residual Boosting options
    parser.add_argument(
        "--residual_stages",
        type=int,
        default=5,
        help="Number of differentiable residual boosting stages enforced after Step 1 (0 disables).",
    )
    parser.add_argument(
        "--gate_residual_stages",
        action="store_true",
        help="Opt-in held-out validation pruning of residual stages (by default all --residual_stages are enforced).",
    )
    parser.add_argument(
        "--residual_type",
        type=str,
        default="soft_trees",
        choices=["soft_trees", "harmonic_mlp"],
    )
    parser.add_argument("--residual_trees", type=int, default=64)
    parser.add_argument("--residual_depth", type=int, default=3)
    parser.add_argument("--residual_epochs", type=int, default=12)
    parser.add_argument("--residual_lr", type=float, default=3e-3)
    parser.add_argument("--residual_shrinkage", type=float, default=0.35)
    parser.add_argument("--residual_reg_lambda", type=float, default=3e-4)
    parser.add_argument(
        "--enable_stage1_deconv",
        action="store_true",
        help="Opt-in experimental 1-step Stage-1 neural smearing deconvolution (disabled by default).",
    )
    parser.add_argument(
        "--no_stage1_deconv",
        action="store_true",
        help="Explicitly keep post-hoc Stage-1 smearing deconvolution disabled (default).",
    )
    parser.add_argument(
        "--stage1_deconv_tau",
        type=float,
        default=2.6,
        help="Empirical-Bayes Wiener SNR threshold tau when --enable_stage1_deconv is active (default: 2.6).",
    )

    parser.add_argument("--unfolder_hidden_units", nargs="+", type=int, default=[512, 256, 128])
    parser.add_argument(
        "--unfolder_activation", type=str, default="silu", choices=["silu", "gelu", "relu", "tanh"]
    )
    parser.add_argument("--no_preconditioning", action="store_true")
    parser.add_argument(
        "--no_multiscale_kinematics",
        action="store_true",
        help="Disable smooth multi-scale Gaussian RBF kinematic encoding in Step 2.",
    )
    parser.add_argument(
        "--max_step2_restarts",
        type=int,
        default=2,
        help="Maximum automatic fresh-seed Step-2 restarts if S1-S2 deconvergence occurs (default: 2).",
    )

    parser.add_argument("--dnn_batch_size", type=int, default=16384)
    parser.add_argument("--unfolder_batch_size", type=int, default=8192)
    parser.add_argument(
        "--max_step2_events",
        type=int,
        default=None,
        help="Optional cap on the number of accepted MC events used in Step 2 training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible training and splits (pass -1 for unseeded random).",
    )

    parser.add_argument("--epochs_step1", type=int, default=50)
    parser.add_argument("--epochs_step2", type=int, default=60)
    parser.add_argument("--convergence_patience_step1", type=int, default=5)
    parser.add_argument("--convergence_patience_step2", type=int, default=5)
    parser.add_argument("--convergence_tol", type=float, default=1e-4)
    parser.add_argument("--moment_tol", type=float, default=1e-3)
    parser.add_argument("--kkt_z_tol", type=float, default=None)
    parser.add_argument("--val_split", type=float, default=0.05)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--positivity_weight", type=float, default=0.05)

    # Statistical Uncertainty Propagation options
    parser.add_argument(
        "--calc-uncertainties",
        "--calc_uncertainties",
        dest="calc_uncertainties",
        action="store_true",
        help="Compute statistical uncertainties on extracted moments.",
    )
    parser.add_argument(
        "--uncertainty_method",
        type=str,
        default="analytic",
        choices=["analytic", "bootstrap"],
        help="'analytic' (Godambe Sandwich Estimator) or 'bootstrap' (warm-started Poisson).",
    )
    parser.add_argument("--uncertainty_bw", type=float, default=None)
    parser.add_argument("--n_bootstraps", type=int, default=16)
    parser.add_argument("--boot_epochs_step1", type=int, default=6)
    parser.add_argument("--boot_epochs_step2", type=int, default=8)

    parser.add_argument("--diagnostic_freq", type=int, default=10)

    parser.add_argument("--lr_step1", type=float, default=1e-3)
    parser.add_argument("--lr_step2", type=float, default=5e-3)

    parser.add_argument(
        "--step2_loss",
        type=str,
        default="autodiff",
        choices=[
            "autodiff",
            "aussie_autodiff",
            "spatial_autodiff",
            "mse",
            "gaussian",
            "imq",
            "aussie_ntk",
        ],
    )
    parser.add_argument("--kernel_scale", type=float, default=1.0)

    main(parser.parse_args())
