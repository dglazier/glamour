# `glamour`: 
GLAsgow MOments method with Unbinned density Ratios :

AUSSIE enhanced Unbinned Multi-Dimensional Moment Extraction via
Adversary-Free Gradient and Stationarity Matching.

Extracting angular moments from multi-dimensional photoproduction data
requires decoupling the underlying intensity from geometric detector
acceptance voids and finite tracking resolution. Traditional unbinned maximum likelihood
extraction utilizes a Deep Neural Network (DNN) to learn a continuous data-to-simulation
density ratio, which is subsequently integrated over a uniform phase space. However, this
classical approach suffers from a zero acceptance effect in the presence of absolute
acceptance holes. By parameterizing moment overlap integrals directly as continuous functions of
kinematic variables via a physically constrained neural architecture, the framework isolates
acceptance correction from resolution unfolding. In the ideal-resolution regime, it solves the
inverse empirical acceptance matrix via pure value-matching. In the finite-smearing regime,
it adapts the Adversary-free Unfolding SanS Iteration or Emulation (AUSSIE) framework,
utilizing a density-weighted spatial AutoDiff loss to pull gradients through the detector
smearing operator.


`glamour` extracts normalized angular moments $H^\alpha(L, M)$ from unbinned particle-physics datasets (such as two-pseudoscalar photoproduction $\gamma p \to \pi\pi p$) as smooth, continuous functions of invariant mass $M$, momentum transfer $t$, or higher-dimensional kinematics—simultaneously correcting for complex detector acceptance holes and detector resolution smearing.

---

## Core Idea: The Two-Step Procedure

At a high level, `glamour` generalizes the familiar **"acceptance-correct, then fit"** workflow into a continuous, unbinned two-step neural pipeline:

```mermaid
flowchart LR
    Data["Experimental Data\n(Reconstructed ROOT Tree)"] --> S1["Step 1: Density-Ratio Classifier\nLearns continuous Data / MC ratio R₁(x)"]
    MC["Accepted Flat-PS Simulation\n(Reconstructed + Optional Truth)"] --> S1
    S1 --> S2["Step 2: Physics-Basis Unfolder\nProjects / unfolds onto JPAC harmonics"]
    MC --> S2
    S2 --> Out["Continuous Moments H^α(L,M)(M, t)\n+ Calibrated ±1σ Uncertainties & Plots"]
```

1. **Step 1 — Continuous Acceptance Correction (Data-to-Simulation Ratio):**
   A smooth neural network classifier is trained to distinguish experimental data events from accepted flat-phase-space Monte Carlo (MC) simulation events across all kinematics and decay/polarization angles simultaneously. From the classifier output, we immediately obtain the continuous event-by-event density ratio $R_1(\text{reco}) = p_{\text{data}}(\text{reco}) / p_{\text{MC}}(\text{reco})$ without dividing data into kinematic histograms.
2. **Step 2 — Physics-Constrained Harmonic Fit & Unfolding:**
   A second, compact network takes only the kinematic variables you want moments to depend on (for example `Pi0Pi0_M`, or `Pi0Pi0_M,t`) and directly predicts the physical moment curves $H^\alpha(L, M)$. Its angular dependence is hard-wired to the exact JPAC spherical-harmonic basis ($\alpha \in \{0, 1, 2\}$ for unpolarized and linearly polarized beams, plus $\alpha = 3$ for circularly polarized beams with event-by-event beam helicity).

---

## What Is New Compared to Prior Approaches?

While inspired by classical moment fitting and recent neural density-ratio methods, `glamour` goes beyond standard *"acceptance-correct, then fit"* in four practical ways:

- **Eliminates "Void Dilution" in Detector Acceptance Holes:**
  Earlier neural moment methods evaluate a trained Step-1 classifier over a uniform $4\pi$ phase-space grid to integrate out the angles. Where a detector has hard acceptance holes (zero efficiency in forward/backward caps, dead calorimeter strips, or fiducial gaps), the Step-1 classifier has seen no data and reverts toward its flat prior—biasing all extracted moments. `glamour` evaluates Step 2 strictly on accepted simulation events (zero $4\pi$ phase-space integration) while enforcing physical intensity positivity across unseen regions, allowing the rigid spherical-harmonic basis to interpolate cleanly across detector holes.
- **Unfolds Detector Resolution Without Iterative Reweighting (AUSSIE Deconvolution):**
  Fitting moments directly at the reconstructed level breaks down when angular or kinematic smearing blurs higher-$(L, M)$ structures. When your simulation includes generator-level truth branches (`*_true`) alongside reconstructed detector branches, Step 2 automatically switches to the **AUSSIE** (*Adversary-free Unfolding SanS Iteration or Emulation*) objective—matching forward-folded truth moments to the Step-1 reconstructed ratio in a single pass, with no iterative OmniFold loops.
- **Continuous Multi-Dimensional Kinematics Without Binning:**
  Instead of slicing data into independent $(M, t)$ bins—which starves each bin of angular statistics and creates jumps at bin edges—a single global training run learns smooth $H^\alpha(L, M)(M, t)$ surfaces across the entire dataset at once.
- **Fast Analytical Statistical Uncertainties:**
  Passing `--calc-uncertainties` propagates both experimental data statistics and finite simulation statistics through the acceptance and unfolding response in seconds on a GPU using an analytical Godambe sandwich estimator, producing calibrated $\pm 1\sigma$ error bands without running hundreds of full bootstrap retrainings.

---

## Installation

Create a Python 3.10+ environment with PyTorch (CUDA GPU strongly recommended) and scientific Python packages:

```bash
conda create -n glamour_env python=3.11 -y
conda activate glamour_env

# Install PyTorch (adjust CUDA version for your system if needed)
pip install torch

# Install analysis & ROOT I/O dependencies
pip install numpy scipy pandas matplotlib uproot
```

Clone or enter the repository directory:

```bash
cd glamour
```

---

## Quickstart & Demo Examples

`glamour` ships with a fast pure-Python toy Monte Carlo generator (`generate_toy_data.py`) that produces realistic $S, P, D, F$-wave photoproduction ROOT trees (`NO_HOLES` and `WITH_HOLES`) together with exact analytical truth moment tables.

### Demo 1: 1D Invariant-Mass Moment Extraction with Detector Holes

1. **Generate the benchmark dataset** (1M physics events + 2M accepted flat-phase-space MC events, populating all odd and even $M = 0\dots 6$ moments up to $L_{\max} = 6$):

```bash
python generate_toy_data.py \
  --output_dir ./demo_data_1d \
  --preset spdf_multi_m \
  --target_events 1000000 \
  --flat_events 2000000
```

2. **Run the two-step extraction with uncertainties and plots** (all optimised hyperparameters—including the physics-informed semiparametric Step-1 classifier, 3 differentiable residual boosting stages, `[256, 128]` acceptance-whitened Step-2 unfolder, and sample-adaptive batching—are enabled by default):

```bash
python run_aussie_moments.py \
  --mc_data ./demo_data_1d/flat_phase_space_WITH_HOLES.root \
  --real_data ./demo_data_1d/toy_SPDF_multiM_flatPS_holes.root \
  --truth_moments ./demo_data_1d/generated_moments_SPDF_multiM_binAveraged.txt \
  --dependents "Pi0Pi0_M" \
  --l_max 6 \
  --calc-uncertainties \
  --out_dir ./demo_results_1d \
  --plot_dir ./demo_plots_1d
```

### Demo 2: Realistic 2D $(M, t)$ Extraction with Detector Smearing & Circular Polarization ($H^3$)

1. **Generate realistic smeared events** with exponential $t$-dependence (`--enable_t`), circular beam polarization (`--use_circular_pol --p_gamma_circ 0.65`), constant azimuthal resolution, and linearly increasing $\cos\theta$ resolution:

```bash
python generate_toy_data.py \
  --output_dir ./demo_data_realistic \
  --preset spdf_multi_m \
  --enable_t \
  --use_circular_pol --p_gamma_circ 0.65 \
  --sigma_costh 0.08 --sigma_phi 0.18 --sigma_pol_phi 0.12 --sigma_mass 0.012 --sigma_t 0.02 \
  --holes_only \
  --target_events 1000000 \
  --flat_events 2000000
```

2. **Unfold 2D $(M, t)$ moments across $t$-slices (`0.15`, `0.45`, `0.75` $\mathrm{GeV}^2$) including $H^0, H^1, H^2, H^3$:**

```bash
python run_aussie_moments.py \
  --mc_data ./demo_data_realistic/flat_phase_space_WITH_HOLES.root \
  --real_data ./demo_data_realistic/toy_SPDF_multiM_flatPS_holes.root \
  --truth_moments ./demo_data_realistic/generated_moments_SPDF_multiM_binAveraged.txt \
  --dependents "Pi0Pi0_M,t" \
  --use_circular_pol --p_gamma_lin 0.35 --p_gamma_circ 0.65 \
  --l_max 6 \
  --step2_loss aussie_autodiff \
  --unfolder_hidden_units 256 128 \
  --dnn_batch_size 32768 --unfolder_batch_size 16384 \
  --epochs_step1 45 --epochs_step2 65 \
  --eval_t_slices 0.15 0.45 0.75 \
  --truth_t_slices \
      ./demo_data_realistic/generated_moments_SPDF_multiM_t0.15.txt \
      ./demo_data_realistic/generated_moments_SPDF_multiM_t0.45.txt \
      ./demo_data_realistic/generated_moments_SPDF_multiM_t0.75.txt \
  --calc-uncertainties \
  --out_dir ./demo_results_realistic \
  --plot_dir ./demo_plots_realistic
```

> **Tip on High-$L$ Plots:** By default (`--plot_l_scale 2L+1`), moment plots multiply $H^\alpha(L, M)/H^0(0, 0)$ and its $\pm 1\sigma$ band by $(2L + 1)$ so higher-$L$ resonant structures ($L = 3\dots 6$) are clearly visible on the same scale as low-$L$ waves. Pass `--plot_l_scale none` if you prefer unscaled curves.

---

## Adapting `glamour` to Your Own Data

To run on your own experimental analysis, you need two ROOT files containing a `TTree`:
1. **`--real_data`**: Your selected experimental events (supports unweighted events, signed background-subtraction `sWeights` via `--real_weight_col`, or positive probability `drWeights` paired with `--real_sweight_col` for exact uncertainty propagation).
2. **`--mc_data`**: Accepted phase-space Monte Carlo simulation passed through your detector simulation and the **same** reconstruction/selection cuts as the data (optional MC weights via `--mc_weight_col`).

### Mapping Your ROOT Branch Names

Map your branch names and beam settings directly on the command line:

| Quantity | CLI Argument | Expected Units / Range |
| :--- | :--- | :--- |
| Kinematic variable(s) $(M, t, \dots)$ | `--dependents "MyMassCol"` or `"MyMassCol,MyTCol"` | Continuous floats (first column uses `--mass_min` / `--mass_max` cut) |
| Polar decay angle $\cos\theta$ | `--cos_th_col "my_costheta"` | $[-1, +1]$ (e.g. Gottfried–Jackson or Helicity frame) |
| Azimuthal decay angle $\phi$ | `--phi_col "my_phi"` | Radians in $[-\pi, \pi]$ (automatically wrapped if outside) |
| Photon polarization angle $\Phi$ | `--pol_phi_col "my_polPhi"` | Radians in $[-\pi, \pi]$ |
| Linear beam polarization $P_\gamma^{\text{lin}}$ | `--p_gamma_lin 0.35` | Fraction in $(0, 1]$ |
| Circular polarization & $H^3$ *(optional)* | `--use_circular_pol --helicity_col "my_hel" --p_gamma_circ 0.65` | Per-event helicity in $\{-1, +1\}$ and circular polarization degree |
| Maximum angular momentum $L_{\max}$ | `--l_max 6` | Integer $\ge 1$ (set to $2 \times L_{\text{wave,max}}$) |

### Enabling Resolution Unfolding on Custom MC

If your `--mc_data` ROOT tree also stores the generator-level ("thrown") truth values for each accepted MC event, `glamour` matches them to your reconstructed branches using configurable `--truth_prefix` (default `""`) and `--truth_suffix` (default `"_true"`):

- **Default `_true` suffix** (`MyMassCol_true`, `my_costheta_true`, `my_phi_true`, `my_polPhi_true`): detected automatically with no extra flags.
- **Custom suffix** (e.g. `_gen` or `_thrown`): pass `--truth_suffix "_gen"`.
- **Custom prefix** (e.g. `true_MyMassCol` or `mc_my_costheta`): pass `--truth_prefix "true_" --truth_suffix ""`.
- **Per-branch overrides** *(optional)*: `--cos_th_true_col`, `--phi_true_col`, `--pol_phi_true_col`, `--helicity_true_col`.

When truth branches are found, Step 1 trains on reconstructed variables and Step 2 (`--step2_loss autodiff` or `aussie_autodiff`) automatically unfolds onto the true generator-level kinematics. Pass `--ignore_truth_branches` if you want to extract uncorrected reconstructed-level moments instead.

### Background Subtraction (`sWeights` vs. `drWeights`) & Massive Datasets (`100M+` Events)

- **Direct Signed `sWeights`:** Pass `--real_weight_col "my_sWeight"`. When negative weights are detected, Step 1 (`--step1_loss auto`) automatically selects the strictly lower-bounded **Least-Squares Bregman–Riesz** objective (`riesz_ls`), avoiding negative-weight log-loss divergence while propagating $\sum w_{\text{sw}}^2$ through the Godambe uncertainty matrix.
- **Converted Positive `drWeights`:** If you pre-convert `sWeights` to positive probability `drWeights` $\in (0, 1)$, pass `--real_weight_col "my_drWeight" --real_sweight_col "my_sWeight"` so Step 1 trains with variance-optimal `bce` on `drWeights` while `--calc-uncertainties` uses the exact quadratic sum of original `sWeights` rather than underestimating errors via $\sum W_{\text{dr}}^2$.
- **50M–100M+ Event Out-of-Core Streaming:** All data loading, residual boosting, validation, and uncertainty estimation operate in chunked $O(\text{batch\_size})$ GPU memory. For datasets exceeding system RAM (e.g. $10^8$ events), pass `--out_of_core` (or `--mmap_dir /path/to/fast_disk`) to stream feature matrices directly via disk-backed `np.memmap`.

### Outputs

- **`<out_dir>/extracted_moments.txt`**: Space-delimited table containing `mass alpha L M value uncertainty`, normalized so $H^0(0, 0) = 1$.
- **`<plot_dir>/canvas_alpha_<0..3>.png`**: Publication-ready $5 \times 4$ moment grids with $\pm 1\sigma$ statistical uncertainty bands.
- **`<out_dir>/uncertainty_diagnostics.json`**: Effective kinematic resolution, acceptance/unfolding condition number, and truth-free data consistency pull diagnostics.

---

## Complete Command-Line Options Reference

### 1. `run_aussie_moments.py` (Main Extraction & Unfolding Pipeline)

#### I/O, Kinematics & Multi-Dimensional Slice Evaluation
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mc_data` | *(required)* | Path to accepted phase-space Monte Carlo ROOT file. |
| `--real_data` | *(required)* | Path to experimental (or toy physics) ROOT file. |
| `--truth_moments` | `""` | Optional path to reference truth moments `.txt` file for closure comparison plots (omit on real data). |
| `--out_dir` | *(required)* | Output directory for `extracted_moments.txt` and JSON diagnostics. |
| `--plot_dir` | *(required)* | Output directory for final moment grids and `diagnostics/` plots. |
| `--dependents` | `"Pi0Pi0_M"` | Comma-separated kinematic conditional branches (e.g. `"Pi0Pi0_M"` or `"Pi0Pi0_M,t"`). |
| `--weight_col` | `None` | Shared event weight branch name if present in both `--mc_data` and `--real_data`. |
| `--real_weight_col` | `None` | Event weight branch in `--real_data` (supports signed `sWeights` or positive `drWeights`). |
| `--mc_weight_col` | `None` | Event weight branch in `--mc_data` (generator or efficiency weights). |
| `--real_sweight_col` | `None` | Original signed `sWeights` branch in `--real_data` for exact $\sum w_{\text{sw}}^2$ uncertainty propagation when `--real_weight_col` uses positive `drWeights`. |
| `--clip_weight_percentile` | `100.0` | Symmetric $|w|$ outlier clipping percentile (`< 100` clips outliers; default `100.0` preserves exact `sWeights`). |
| `--max_mc_events` | `None` | Optional cap on total ROOT entries read from `--mc_data`. |
| `--max_real_events` | `None` | Optional cap on total ROOT entries read from `--real_data`. |
| `--out_of_core` | `False` | Enable disk-backed `np.memmap` storage for 50M–100M+ event runs on limited system RAM. |
| `--mmap_dir` | `None` | Custom directory for `np.memmap` files (defaults to `<out_dir>/_mmap_cache` when `--out_of_core` is set). |
| `--mass_min` | `0.28` | Lower selection bound [GeV] applied to the primary kinematic variable. |
| `--mass_max` | `2.0` | Upper selection bound [GeV] applied to the primary kinematic variable. |
| `--n_bins` | `100` | Number of evaluation grid points along the primary mass axis at extraction time. |
| `--eval_t` | `None` | Fixed value for the secondary kinematic variable (e.g. `t`) during primary extraction (defaults to weighted data mean). |
| `--eval_t_slices` | `None` | Space-separated list of secondary kinematic slice values (e.g. `0.15 0.45 0.75`) to extract into `<out_dir>/t_*` subdirectories. |
| `--truth_t_slices` | `None` | Space-separated truth moment files matching each entry of `--eval_t_slices`. |
| `--no_integrate_secondary` | `False` | Evaluate top-level multi-D moments at fixed mean secondary kinematics $\langle t \rangle$ instead of integrating over secondary phase space. |
| `--plot_l_scale` | `"2L+1"` | Visual display scaling for moment plots: `"2L+1"`, `"sqrt_2L+1"`, or `"none"`. |

#### Branch Mapping, Beam Polarization & Generator Truth Branches
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--cos_th_col` | `"costheta_GJ_new"` | Reconstructed polar decay angle $\cos\theta \in [-1, 1]$ branch name. |
| `--phi_col` | `"Phi_GJ_new"` | Reconstructed azimuthal decay angle $\phi \in [-\pi, \pi]$ [rad] branch name. |
| `--pol_phi_col` | `"polPhi"` | Reconstructed photon polarization angle $\Phi \in [-\pi, \pi]$ [rad] branch name. |
| `--helicity_col` | `None` | Per-event photon beam helicity $\lambda_\gamma \in \{-1, +1\}$ branch name (auto-detects `"helicity"` when `--use_circular_pol` is set). |
| `--use_circular_pol` | `False` | Enable circular beam polarization and extract $\alpha = 3$ ($H^3$) moments. |
| `--l_max` | `6` | Maximum spherical-harmonic angular momentum $L_{\max}$ ($2 \times L_{\text{wave,max}}$). |
| `--p_gamma_lin` | `0.35` | Degree of linear photon beam polarization $P_\gamma^{\text{lin}} \in (0, 1]$. |
| `--p_gamma_circ` | `0.65` | Degree of circular photon beam polarization $P_\gamma^{\text{circ}} \in (0, 1]$. |
| `--ignore_truth_branches` | `False` | Ignore generator-level truth branches on `--mc_data` and fit reconstructed kinematics directly. |
| `--truth_prefix` | `""` | Prefix for auto-discovering generator truth branches on `--mc_data` (e.g. `"true_"` or `"mc_"`). |
| `--truth_suffix` | `"_true"` | Suffix for auto-discovering generator truth branches on `--mc_data` (e.g. `"_true"`, `"_gen"`, or `""`). |
| `--cos_th_true_col` | `None` | Explicit override for the MC truth $\cos\theta$ branch name. |
| `--phi_true_col` | `None` | Explicit override for the MC truth $\phi$ branch name. |
| `--pol_phi_true_col` | `None` | Explicit override for the MC truth $\Phi$ branch name. |
| `--helicity_true_col` | `None` | Explicit override for the MC truth beam helicity branch name. |
| `--mse_eval_space` | `"reco"` | Coordinates (`"reco"` or `"truth"`) used when `--step2_loss mse` is run on smeared MC. |

#### Step-1 Classifier & Differentiable Residual Boosting
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--pure_mlp_classifier` | `False` | Disable the physics-informed semiparametric harmonic Step-1 branch and use an unstructured MLP. |
| `--step1_loss` | `"auto"` | Step-1 Bregman–Riesz divergence: `"auto"` (`"bce"` for $w \ge 0$, `"riesz_ls"` for signed/negative `sWeights`), `"bce"` (Negative-Binomial BRR), `"riesz_ls"` (Least-Squares Riesz BRR), or `"kl"` (KLIEP BRR). |
| `--calibrate_step1` | `True` | Apply zero-detriment 2-parameter post-hoc Bregman logit calibration on the held-out Step-1 validation split. |
| `--no_calibrate_step1` | `False` | Disable post-hoc Step-1 Bregman validation calibration. |
| `--no_periodic_embedding` | `False` | Disable smooth $S^2 \times S^1$ unit-vector periodic angle embedding in Step 1. |
| `--kin_hidden_units` | `256 128` | Hidden layer widths of the semiparametric Step-1 kinematic harmonic trunk. |
| `--joint_hidden_units` | `192 96` | Hidden layer widths of the semiparametric Step-1 joint angle–kinematic residual branch. |
| `--dnn_hidden_units` | `1024 512 256 128` | Hidden layer widths for the unstructured MLP classifier (`--pure_mlp_classifier`). |
| `--dnn_activation` | `"silu"` | Step-1 activation function: `"silu"`, `"swish"`, `"gelu"`, `"relu"`, or `"tanh"`. |
| `--dnn_dropout_1` | `0.0` | Dropout rate after the first hidden layer in `--pure_mlp_classifier` mode. |
| `--dnn_dropout_2` | `0.0` | Dropout rate after the second hidden layer in `--pure_mlp_classifier` mode. |
| `--dnn_use_batchnorm` | `False` | Enable `BatchNorm1d` on the first two hidden layers in `--pure_mlp_classifier` mode. |
| `--residual_stages` | `5` | Number of differentiable residual boosting stages enforced after Step 1 (`0` disables). |
| `--gate_residual_stages` | `False` | Opt-in held-out pointwise validation pruning of residual stages (disabled by default so all `--residual_stages` are enforced). |
| `--residual_type` | `"soft_trees"` | Differentiable residual booster architecture: `"soft_trees"` (smooth NODE oblivious trees) or `"harmonic_mlp"`. |
| `--residual_trees` | `64` | Number of oblivious soft trees per boosting stage (`--residual_type soft_trees`). |
| `--residual_depth` | `3` | Split depth of each oblivious soft tree ($2^d$ leaves per tree). |
| `--residual_epochs` | `12` | Training epochs per residual boosting stage. |
| `--residual_lr` | `3e-3` | Peak AdamW learning rate for residual boosting stages. |
| `--residual_shrinkage` | `0.35` | Boosting shrinkage factor $\eta$ multiplying each accepted residual stage. |
| `--residual_reg_lambda` | `3e-4` | $L_2$ leaf/weight regularization strength for residual boosting stages. |
| `--enable_stage1_deconv` | `False` | Experimental opt-in 1-step Empirical-Bayes Stage-1 smearing deconvolution. |
| `--no_stage1_deconv` | `False` | Explicitly keep post-hoc Stage-1 smearing deconvolution disabled (default). |
| `--stage1_deconv_tau` | `2.6` | Wiener SNR threshold $\tau$ for $\alpha = 0$ channels when `--enable_stage1_deconv` is active. |

#### Step-2 Unfolder, Loss Objectives, Optimization & Uncertainties
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--step2_loss` | `"autodiff"` | Step-2 objective: `"autodiff"` (Riemannian score+value matching; auto-upgrades to `"aussie_autodiff"` when truth branches exist), `"aussie_autodiff"` (characteristic-kernel $\times$ ZCA-AutoDiff U-statistic deconvolution), `"spatial_autodiff"`, `"mse"`, `"gaussian"`, `"imq"`, or `"aussie_ntk"`. |
| `--kernel_scale` | `1.0` | Kernel bandwidth scale $\Lambda$ for `"gaussian"` or `"imq"` kernel U-statistic losses. |
| `--unfolder_hidden_units` | `512 256 128` | Hidden layer widths of the Step-2 conditional moment MLP. |
| `--unfolder_activation` | `"silu"` | Step-2 activation function: `"silu"`, `"gelu"`, `"relu"`, or `"tanh"`. |
| `--no_preconditioning` | `False` | Disable empirical acceptance-whitened matrix preconditioning $\mathbf{W}_{\text{acc}}$ in Step 2. |
| `--no_multiscale_kinematics` | `False` | Disable multi-scale Gaussian RBF kinematic encoding in Step 2. |
| `--max_step2_restarts` | `2` | Maximum automatic fresh-seed Step-2 restarts if `S1-S2` deconvergence is detected. |
| `--positivity_weight` | `0.05` | Weight $\gamma_{\text{pos}}$ on the uniform-$4\pi$ intensity positivity penalty in Step 2 (`0.0` disables). |
| `--dnn_batch_size` | `16384` | Requested Step-1 batch size (automatically scaled down on small samples to guarantee $\ge 64$ updates/epoch). |
| `--unfolder_batch_size` | `8192` | Requested Step-2 batch size (automatically scaled down on small samples). |
| `--max_step2_events` | `None` | Optional cap on the number of accepted MC events used in Step 2 (`None` uses all accepted MC). |
| `--epochs_step1` | `50` | Maximum training epochs for Step 1. |
| `--epochs_step2` | `60` | Maximum training epochs for Step 2. |
| `--lr_step1` | `1e-3` | Base AdamW learning rate for Step 1. |
| `--lr_step2` | `5e-3` | Peak AdamW learning rate for Step 2. |
| `--ema_decay` | `0.995` | Polyak Exponential Moving Average weight decay (auto-adjusted for short runs). |
| `--val_split` | `0.05` | Stratified held-out validation fraction (`0.0` disables validation split). |
| `--convergence_patience_step1` | `5` | Early-stopping plateau patience for Step 1 after warmup (`0` disables early stopping). |
| `--convergence_patience_step2` | `5` | Early-stopping plateau patience for Step 2 after warmup (`0` disables early stopping). |
| `--convergence_tol` | `1e-4` | Relative EMA validation loss change threshold for convergence tracking. |
| `--moment_tol` | `1e-3` | Maximum acceptance-weighted observable epoch-to-epoch moment shift $\max |\mathbf{G}_{\text{obs}}^{1/2} \Delta \boldsymbol{H}|$ required for Step-2 early stopping. |
| `--kkt_z_tol` | `None` | Optional KKT harmonic residual $Z$-score ceiling required for Step-2 early stopping. |
| `--seed` | `42` | Random seed for reproducible splits and initialization (pass `-1` for unseeded random). |
| `--diagnostic_freq` | `10` | Epoch interval for saving intermediate marginal density and moment plots. |
| `--calc-uncertainties` | `False` | Compute statistical uncertainties on all extracted moments (alias: `--calc_uncertainties`). |
| `--uncertainty_method` | `"analytic"` | Uncertainty estimator: `"analytic"` (Godambe sandwich covariance) or `"bootstrap"` (warm-started Poisson). |
| `--uncertainty_bw` | `None` | Override Gaussian mass kernel bandwidth [GeV] in the analytical uncertainty estimator (`None` auto-estimates from network hat matrix). |
| `--n_bootstraps` | `16` | Number of Poisson bootstrap replicas when `--uncertainty_method bootstrap` is selected. |
| `--boot_epochs_step1` | `6` | Step-1 fine-tuning epochs per bootstrap replica. |
| `--boot_epochs_step2` | `8` | Step-2 fine-tuning epochs per bootstrap replica. |

---

### 2. `generate_toy_data.py` (Toy Monte Carlo & Analytical Truth Generator)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--output_dir` | `"./toy_pippim_multiM_output"` | Directory where ROOT trees and truth `.txt` tables are written. |
| `--preset` | `"spdf_multi_m"` | Wave model: `"spdf_multi_m"` (all odd & even $M = 0\dots 6$ populated) or `"spdf_legacy"` ($M = 0, 2$). |
| `--target_events` | `1000000` | Number of accepted physics events per geometry (`NO_HOLES` / `WITH_HOLES`). |
| `--flat_events` | `2000000` | Number of accepted flat-phase-space MC events per geometry. |
| `--l_max` | `6` | Maximum moment $L$ exported to truth tables. |
| `--m_max` | `6` | Maximum moment $M$ exported to truth tables. |
| `--seed` | `42` | Generator random seed. |
| `--tree_name` | `"ToyTree"` | ROOT `TTree` name written to output files. |
| `--holes_only` | `False` | Generate only the `WITH_HOLES` datasets (skip `NO_HOLES` files). |
| `--enable_t` | `False` | Enable Mandelstam-$t$ generation with Regge-like exponential wave decay. |
| `--min_t` | `0.0` | Minimum $|t|$ [$\mathrm{GeV}^2$] when `--enable_t` is set. |
| `--max_t` | `1.0` | Maximum $|t|$ [$\mathrm{GeV}^2$] when `--enable_t` is set. |
| `--t_slope_scale` | `1.0` | Global multiplier on partial-wave exponential $t$-slopes. |
| `--t_truth_slices` | `0.15 0.45 0.75` | Fixed $|t|$ values [$\mathrm{GeV}^2$] at which exact slice truth tables are exported. |
| `--p_gamma_lin` | `0.35` | Linear photon beam polarization degree. |
| `--use_circular_pol` | `False` | Sample per-event `helicity` $\in \{-1, +1\}$ and include $H^3$ circular polarization intensity. |
| `--p_gamma_circ` | `0.65` | Circular photon beam polarization degree. |
| `--sigma_costh` | `0.0` | Base $\cos\theta$ resolution at $\cos\theta = -1$ (increases linearly by $2\times$ to $2\sigma_0$ at $+1$). |
| `--sigma_phi` | `0.0` | Constant Gaussian resolution [rad] in decay azimuthal angle $\phi$. |
| `--sigma_pol_phi` | `None` | Constant Gaussian resolution [rad] in polarization angle $\Phi$ (defaults to `--sigma_phi`). |
| `--sigma_mass` | `0.0` | Gaussian invariant-mass resolution [GeV]. |
| `--sigma_t` | `0.0` | Gaussian $|t|$ resolution [$\mathrm{GeV}^2$]. |
| `--write_truth_branches` | `False` | Force writing generator truth branches even when all smearing widths are `0.0`. |
| `--truth_prefix` | `""` | Prefix for generator truth branch names. |
| `--truth_suffix` | `"_true"` | Suffix for generator truth branch names. |

---

### 3. `src/utils/plot_moments.py` (Standalone Moment Canvas Plotter)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ml_moments` | *(required)* | Path to `extracted_moments.txt`. |
| `--truth_moments` | *(required)* | Path to truth moments `.txt` table. |
| `--out_dir` | *(required)* | Output directory for `canvas_alpha_*.png` grids. |
| `--l_scale` | `"2L+1"` | Display multiplier: `"2L+1"`, `"sqrt_2L+1"`, or `"none"`. |
| `--even_only` | `False` | Plot only even-$M$ moments (automatically overridden if odd-$M$ truth is non-zero). |
| `--all_m` | `False` | Force plotting all $M = 0\dots L$ moments regardless of truth values. |
| `--mass_min` | `None` | Optional lower mass bound [GeV] for plotting and MSE/$\chi^2$ evaluation. |
| `--mass_max` | `None` | Optional upper mass bound [GeV] for plotting and MSE/$\chi^2$ evaluation. |

---

## Repository Structure

```text
glamour/
├── run_aussie_moments.py         # Main CLI pipeline (Step 1 + Step 2 + Uncertainties + Plots)
├── generate_toy_data.py          # Pure-Python photoproduction toy MC & analytical truth generator
└── src/
    ├── core/
    │   ├── losses.py             # Whitened AUSSIE AutoDiff U-statistic, kernel, & positivity losses
    │   ├── trainer.py            # Step-1 (with optional residual boosting) & Step-2 trainers + EMA
    │   └── uncertainties.py      # Analytical Godambe sandwich & bootstrap uncertainty estimators
    ├── data/
    │   ├── loader.py             # ROOT TTree loader with automatic truth-branch detection
    │   ├── dataset.py            # Balanced Step-1 & paired (reco, truth) Step-2 GPU data loaders
    │   └── scaler.py             # Weighted kinematic feature standardizer
    ├── models/
    │   ├── classifier.py         # Semiparametric S²×S¹ Step-1 classifier & differentiable boosters
    │   └── jpac_2spin0.py        # Preconditioned Step-2 physical moment network
    ├── physics/
    │   ├── jpac_basis_2spin0.py  # Singularity-free Cartesian solid-harmonic JPAC basis on GPU
    │   └── toy_generator.py      # Vectorized S/P/D/F partial-wave generator with holes & smearing
    └── utils/
        ├── extraction.py         # Moment grid export utilities
        ├── plot_moments.py       # (2L+1)-scaled moment canvas plotter & systematic pull checks
        └── diagnostics.py        # Per-epoch marginal density & convergence diagnostics
```
