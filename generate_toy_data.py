#!/usr/bin/env python3
"""
generate_toy_data.py

Pure-Python CLI event generator for two-meson photoproduction closure tests in `aussieMoments`.
Supports:
  - Presets `--preset spdf_legacy` and `--preset spdf_multi_m` (all odd & even M = 0..6 non-zero).
  - Exponential Mandelstam-t amplitude decay (`--enable_t`, `--min_t`, `--max_t`, `--t_slope_scale`).
  - Circular beam polarization H^3 moments (`--use_circular_pol`, `--p_gamma_circ 0.65`) with per-event `helicity`.
  - Detector resolution smearing (`--sigma_costh` increasing linearly by 2x across cos(theta) in [-1, 1],
    constant azimuthal `--sigma_phi` & `--sigma_pol_phi`, plus optional `--sigma_mass` & `--sigma_t`),
    writing both reconstructed and `*_true` generator-level ROOT branches.
"""
import argparse
from src.physics.toy_generator import generate_complete_toy_suite


def main():
    parser = argparse.ArgumentParser(
        description="Generate two-meson photoproduction closure-test ROOT datasets."
    )
    parser.add_argument("--output_dir", type=str, default="./toy_pippim_multiM_output")
    parser.add_argument(
        "--preset",
        type=str,
        default="spdf_multi_m",
        choices=["spdf_legacy", "spdf_multi_m"],
        help="'spdf_legacy' (M=0,2 benchmark) or 'spdf_multi_m' (all M=0..6 odd & even non-zero).",
    )
    parser.add_argument("--target_events", type=int, default=1_000_000)
    parser.add_argument("--flat_events", type=int, default=2_000_000)
    parser.add_argument("--l_max", type=int, default=6)
    parser.add_argument("--m_max", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tree_name", type=str, default="ToyTree")
    parser.add_argument("--holes_only", action="store_true")

    # Mandelstam-t dependence
    parser.add_argument("--enable_t", action="store_true", help="Enable exponential t-decay in wave amplitudes.")
    parser.add_argument("--min_t", type=float, default=0.0)
    parser.add_argument("--max_t", type=float, default=1.0)
    parser.add_argument("--t_slope_scale", type=float, default=1.0)
    parser.add_argument(
        "--t_truth_slices",
        nargs="*",
        type=float,
        default=[0.15, 0.45, 0.75],
        help="Fixed t values [GeV^2] at which exact conditional truth moment tables are exported.",
    )

    # Beam polarization (linear + circular H^3)
    parser.add_argument("--p_gamma_lin", type=float, default=0.35)
    parser.add_argument("--use_circular_pol", action="store_true", help="Generate helicity in {-1,+1} and H^3 moments.")
    parser.add_argument("--p_gamma_circ", type=float, default=0.65)

    # Detector smearing (produces both reconstructed and *_true branches)
    parser.add_argument(
        "--sigma_costh",
        type=float,
        default=0.0,
        help="Base cos(theta) smearing at cos(theta)=-1; increases linearly by 2x to 2*sigma_costh at +1.",
    )
    parser.add_argument(
        "--sigma_phi",
        type=float,
        default=0.0,
        help="Constant Gaussian smearing [rad] in decay azimuthal angle phi.",
    )
    parser.add_argument(
        "--sigma_pol_phi",
        type=float,
        default=None,
        help="Constant Gaussian smearing [rad] in polarization angle polPhi (defaults to --sigma_phi if unset).",
    )
    parser.add_argument("--sigma_mass", type=float, default=0.0, help="Gaussian mass resolution [GeV].")
    parser.add_argument("--sigma_t", type=float, default=0.0, help="Gaussian |t| resolution [GeV^2].")
    parser.add_argument("--write_truth_branches", action="store_true")
    parser.add_argument(
        "--truth_prefix",
        type=str,
        default="",
        help="Prefix for generator-level truth branch names (e.g. 'true_' or 'mc_').",
    )
    parser.add_argument(
        "--truth_suffix",
        type=str,
        default="_true",
        help="Suffix for generator-level truth branch names (default: '_true'; pass '' if using prefix).",
    )

    args = parser.parse_args()

    paths = generate_complete_toy_suite(
        output_dir=args.output_dir,
        preset=args.preset,
        target_events=args.target_events,
        flat_events=args.flat_events,
        l_max=args.l_max,
        m_max=args.m_max,
        seed=args.seed,
        tree_name=args.tree_name,
        enable_t=args.enable_t,
        min_t=args.min_t,
        max_t=args.max_t,
        t_slope_scale=args.t_slope_scale,
        t_truth_slices=tuple(args.t_truth_slices) if args.t_truth_slices else (),
        use_circular_pol=args.use_circular_pol,
        p_gamma_lin=args.p_gamma_lin,
        p_gamma_circ=args.p_gamma_circ,
        sigma_costh=args.sigma_costh,
        sigma_phi=args.sigma_phi,
        sigma_pol_phi=args.sigma_pol_phi,
        sigma_mass=args.sigma_mass,
        sigma_t=args.sigma_t,
        write_truth_branches=args.write_truth_branches,
        truth_prefix=args.truth_prefix,
        truth_suffix=args.truth_suffix,
        holes_only=args.holes_only,
    )
    print("\n>>> All closure-test outputs generated and verified:")
    for k, v in paths.items():
        print(f"    {k:14s} : {v}")


if __name__ == "__main__":
    main()
