"""
src/physics/toy_generator.py

Pure-Python, vectorized Monte Carlo event generator and exact Gauss-Legendre
bin-averaged moment truth calculator for two-meson photoproduction closure tests.

Supports:
  - Presets `spdf_legacy` (M=0,2) and `spdf_multi_m` (16 S/P/D/F waves populating M=0..6 odd & even).
  - Mandelstam-`t` dependence (`enable_t=True`) with realistic wave- and naturality-dependent
    exponential amplitude decay exp(-0.5 * b_w * t), generating non-trivial (m, t) evolution.
  - Circular beam polarization (`use_circular_pol=True`, default P_gamma^circ = 0.65) with per-event
    helicity in {-1, +1} and exact JPAC H^3 moments (Mathieu et al. 2019, Eq. D12d).
  - CLI-configurable detector resolution smearing outputting both generator-level `*_true` and
    smeared reconstructed branches:
      * Constant Gaussian smearing in azimuthal angles (phi, polPhi) wrapped to [-pi, pi].
      * Linearly increasing polar smearing in cos(theta) by a factor of 2 across [-1, +1]:
        sigma_costh(c) = sigma_costh_0 * (1.5 + 0.5 * c) in [sigma_costh_0, 2 * sigma_costh_0],
        with smooth S^2 pole reflection eliminating artificial boundary pile-up.
      * Optional mass and t Gaussian resolution smearing.
"""

import os
import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np
import uproot


PI = math.pi


@dataclass
class DetectorHoleConfig:
    """Hard zero-efficiency acceptance mask matching ToyConfig in C++."""
    strip_centre: float = 0.90
    strip_half_width: float = 0.10
    central_cos_half_width: float = 0.12
    central_phi_half_width: float = 0.22
    centre_cos_half_width: float = 0.32
    centre_phi_half_width: float = 0.70
    dead_cos_centres: Tuple[float, ...] = (-0.47, 0.49)
    dead_cos_half_width: float = 0.018
    dead_phi_centres: Tuple[float, ...] = (-1.85, 1.38)
    dead_phi_half_width: float = 0.045


@dataclass
class DetectorSmearingConfig:
    """
    Detector resolution model:
      - `sigma_costh`: Base polar resolution at cos(theta) = -1; increases linearly by 2x to
        2 * sigma_costh at cos(theta) = +1.
      - `sigma_phi`: Constant Gaussian resolution [rad] in decay azimuth phi.
      - `sigma_pol_phi`: Constant Gaussian resolution [rad] in polarization azimuth Phi.
      - `sigma_mass`: Constant Gaussian resolution [GeV] in invariant mass M(pi pi).
      - `sigma_t`: Constant Gaussian resolution [GeV^2] in Mandelstam |t|.
    """
    sigma_costh: float = 0.0
    sigma_phi: float = 0.0
    sigma_pol_phi: float = 0.0
    sigma_mass: float = 0.0
    sigma_t: float = 0.0

    @property
    def is_enabled(self) -> bool:
        return any(
            v > 0.0
            for v in (
                self.sigma_costh,
                self.sigma_phi,
                self.sigma_pol_phi,
                self.sigma_mass,
                self.sigma_t,
            )
        )


@dataclass
class PartialWaveSpec:
    """Single resonant partial wave [L]^(eps)_m with Breit-Wigner, threshold, and exponential t-slopes."""
    name: str
    L: int
    m: int
    pole_mass: float
    width: float
    coup_plus: complex          # Natural reflectivity (eps = +1) complex coupling
    coup_minus: complex         # Unnatural reflectivity (eps = -1) complex coupling
    t_slope_plus: float = 3.8   # Natural-exchange intensity t-slope b_+ [GeV^-2] (amp ~ exp(-0.5 b_+ t))
    t_slope_minus: float = 6.4  # Unnatural-exchange intensity t-slope b_- [GeV^-2] (amp ~ exp(-0.5 b_- t))


@dataclass
class ToyModelConfig:
    pion_mass: float = 0.13957039
    min_mass: float = 0.28
    max_mass: float = 2.00
    flat_mass_spectrum: bool = True
    p_gamma: float = 0.35
    use_circular_pol: bool = False
    p_gamma_circ: float = 0.65
    enable_t: bool = False
    min_t: float = 0.0
    max_t: float = 1.0
    t_slope_scale: float = 1.0
    n_mass_bins: int = 100
    envelope_bins: int = 200
    envelope_t_bins: int = 40
    l_max: int = 6
    m_max: int = 6
    preset: str = "spdf_multi_m"
    legacy_cosine_h2: bool = False
    write_truth_branches: bool = False
    truth_prefix: str = ""
    truth_suffix: str = "_true"
    holes: DetectorHoleConfig = field(default_factory=DetectorHoleConfig)
    smearing: DetectorSmearingConfig = field(default_factory=DetectorSmearingConfig)


def build_wave_set(preset: str = "spdf_multi_m") -> List[PartialWaveSpec]:
    """
    Returns partial-wave specifications for either the original SPDF toy
    ('spdf_legacy') or the rich multi-M S/P/D/F model ('spdf_multi_m'), including
    realistic natural/unnatural exponential t-slopes [GeV^-2].
    """
    preset = preset.lower()
    if preset == "spdf_legacy":
        s2 = math.sqrt(0.5)
        return [
            PartialWaveSpec("S0", 0, 0, 0.650, 0.500, complex(1.00, 0.00), complex(0.30, 0.10), 3.2, 6.5),
            PartialWaveSpec("P0", 1, 0, 0.775, 0.149, complex(0.35, 0.15), complex(0.15, -0.05), 4.4, 6.8),
            PartialWaveSpec("D0", 2, 0, 1.275, 0.185, complex(0.60, 0.30), complex(0.25, -0.15), 4.8, 6.2),
            PartialWaveSpec("D2", 2, 2, 1.275, 0.185, complex(0.40, -0.20) * s2, complex(0.20, 0.10) * s2, 2.7, 5.6),
            PartialWaveSpec("F0", 3, 0, 1.690, 0.161, complex(0.20, -0.10), complex(0.10, 0.05), 5.2, 6.4),
        ]
    elif preset == "spdf_multi_m":
        return [
            # S-waves (m = 0)
            PartialWaveSpec("S0_broad", 0,  0, 0.650, 0.500, complex(0.95,  0.00), complex(0.25,  0.08), 3.3, 6.6),
            PartialWaveSpec("S0_980",   0,  0, 0.980, 0.110, complex(0.38,  0.22), complex(0.10, -0.06), 4.9, 7.0),
            # P-waves (m = -1, 0, +1)
            PartialWaveSpec("P0_770",   1,  0, 0.775, 0.149, complex(0.42,  0.18), complex(0.14, -0.05), 4.6, 6.8),
            PartialWaveSpec("Pp1_770",  1, +1, 0.775, 0.149, complex(0.48, -0.16), complex(0.12,  0.07), 3.4, 6.0),
            PartialWaveSpec("Pm1_770",  1, -1, 0.775, 0.149, complex(0.22,  0.14), complex(-0.08, 0.05), 3.6, 6.2),
            PartialWaveSpec("Pp1_1560", 1, +1, 1.560, 0.280, complex(0.32,  0.24), complex(0.09, -0.06), 2.8, 5.8),
            # D-waves (m = -2, -1, 0, +1, +2)
            PartialWaveSpec("D0_1275",  2,  0, 1.275, 0.185, complex(0.58,  0.28), complex(0.22, -0.12), 5.1, 6.7),
            PartialWaveSpec("Dp1_1275", 2, +1, 1.275, 0.185, complex(0.52, -0.22), complex(0.16,  0.09), 3.7, 6.1),
            PartialWaveSpec("Dm1_1275", 2, -1, 1.275, 0.185, complex(-0.24, 0.18), complex(0.10, -0.07), 3.9, 6.3),
            PartialWaveSpec("Dp2_1275", 2, +2, 1.275, 0.185, complex(0.44, -0.20), complex(0.15,  0.08), 2.5, 5.5),
            PartialWaveSpec("Dm2_1275", 2, -2, 1.275, 0.185, complex(0.18,  0.15), complex(-0.07, 0.06), 2.7, 5.7),
            # F-waves (m = -1, 0, +1, +2, +3)
            PartialWaveSpec("F0_1690",  3,  0, 1.690, 0.161, complex(0.28, -0.12), complex(0.10,  0.05), 5.4, 6.9),
            PartialWaveSpec("Fp1_1690", 3, +1, 1.690, 0.161, complex(0.30,  0.16), complex(0.08, -0.04), 3.9, 6.2),
            PartialWaveSpec("Fm1_1690", 3, -1, 1.690, 0.161, complex(-0.15, 0.11), complex(0.05,  0.03), 4.1, 6.4),
            PartialWaveSpec("Fp2_1690", 3, +2, 1.690, 0.161, complex(0.26, -0.14), complex(0.07,  0.04), 2.9, 5.6),
            PartialWaveSpec("Fp3_1690", 3, +3, 1.690, 0.161, complex(0.24,  0.12), complex(0.06, -0.03), 2.4, 5.3),
        ]
    else:
        raise ValueError(f"Unknown wave preset '{preset}'. Choose 'spdf_legacy' or 'spdf_multi_m'.")


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return ((angle + PI) % (2.0 * PI)) - PI


def _reflect_interval(vals: np.ndarray, lo: float, hi: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reflects arbitrary real coordinates smoothly into [lo, hi] via triangle-wave folding.
    Also returns an integer bounce parity array (0 = even reflections, 1 = odd reflections).
    """
    span = hi - lo
    u = (vals - lo) / span
    fl = np.floor(u)
    odd = (np.asarray(fl, dtype=np.int64) & 1) != 0
    frac = u - fl
    folded = np.where(odd, 1.0 - frac, frac)
    out = np.clip(lo + folded * span, lo, hi)
    return out, odd


def apply_detector_smearing(
    rng: np.random.Generator,
    mass_true: np.ndarray,
    t_true: Optional[np.ndarray],
    costh_true: np.ndarray,
    phi_true: np.ndarray,
    pol_phi_true: np.ndarray,
    cfg: ToyModelConfig,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Applies forward detector resolution smearing z_true -> x_reco:
      - Polar cos(theta): Gaussian resolution increasing linearly by 2x across [-1, +1]:
            sigma_costh(c_true) = sigma_costh_0 * (1.5 + 0.5 * c_true),
        with S^2 pole reflection (flipping phi -> phi + pi on odd pole crossings).
      - Azimuthal angles phi, polPhi: constant Gaussian resolution wrapped on S^1.
      - Optional mass and t Gaussian resolution reflected at kinematic domain bounds.
    """
    sm = cfg.smearing
    n = len(mass_true)

    if sm.sigma_mass > 0.0:
        m_raw = mass_true + rng.normal(0.0, sm.sigma_mass, size=n)
        mass_reco, _ = _reflect_interval(m_raw, cfg.min_mass, cfg.max_mass)
    else:
        mass_reco = mass_true.copy()

    if t_true is not None:
        if sm.sigma_t > 0.0:
            t_raw = t_true + rng.normal(0.0, sm.sigma_t, size=n)
            t_reco, _ = _reflect_interval(t_raw, cfg.min_t, cfg.max_t)
        else:
            t_reco = t_true.copy()
    else:
        t_reco = None

    phi_shift = np.zeros(n, dtype=np.float64)
    if sm.sigma_costh > 0.0:
        # sigma(-1) = sigma_0, sigma(+1) = 2 * sigma_0 (exact linear 2x increase across [-1, 1])
        sigma_c = sm.sigma_costh * (1.5 + 0.5 * costh_true)
        c_raw = costh_true + rng.normal(0.0, 1.0, size=n) * sigma_c
        costh_reco, odd_pole_cross = _reflect_interval(c_raw, -1.0, 1.0)
        phi_shift = np.where(odd_pole_cross, PI, 0.0)
    else:
        costh_reco = costh_true.copy()

    if sm.sigma_phi > 0.0:
        phi_reco = _wrap_angle(phi_true + phi_shift + rng.normal(0.0, sm.sigma_phi, size=n))
    else:
        phi_reco = _wrap_angle(phi_true + phi_shift)

    if sm.sigma_pol_phi > 0.0:
        pol_phi_reco = _wrap_angle(pol_phi_true + rng.normal(0.0, sm.sigma_pol_phi, size=n))
    else:
        pol_phi_reco = pol_phi_true.copy()

    return mass_reco, t_reco, costh_reco, phi_reco, pol_phi_reco


def detector_efficiency(cos_theta: np.ndarray, phi: np.ndarray, cfg: DetectorHoleConfig) -> np.ndarray:
    """
    Exact vectorized binary detector acceptance mask matching DetectorEfficiency() in C++.
    Angles are in radians; phi periodicity is handled via remainder in [-pi, pi].
    """
    c = np.asarray(cos_theta, dtype=np.float64)
    p = np.asarray(phi, dtype=np.float64)
    p_wrap = p - 2.0 * PI * np.round(p / (2.0 * PI))

    reject = (
        (np.abs(c) <= cfg.central_cos_half_width)
        | (np.abs(p_wrap) <= cfg.central_phi_half_width)
        | ((np.abs(c) <= cfg.centre_cos_half_width) & (np.abs(p_wrap) <= cfg.centre_phi_half_width))
        | (np.abs(np.abs(c) - cfg.strip_centre) <= cfg.strip_half_width)
    )
    for xc in cfg.dead_cos_centres:
        reject |= np.abs(c - xc) <= cfg.dead_cos_half_width
    for xp in cfg.dead_phi_centres:
        dp = (p_wrap - xp) - 2.0 * PI * np.round((p_wrap - xp) / (2.0 * PI))
        reject |= np.abs(dp) <= cfg.dead_phi_half_width

    return np.where(reject, 0.0, 1.0)


def eval_complex_ylm_grid(l_max: int, cos_theta: np.ndarray, phi: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Vectorized Condon-Shortley complex spherical harmonics Y_L^m(theta, phi)
    for all 0 <= L <= l_max and -L <= m <= L, using the singularity-free Cartesian recurrence.
    """
    c = np.clip(np.asarray(cos_theta, dtype=np.float64), -1.0, 1.0)
    s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    p = np.asarray(phi, dtype=np.float64)
    ux = s * np.cos(p)
    uy = s * np.sin(p)
    uz = c

    z_pow = [np.ones_like(ux, dtype=np.complex128)]
    z_xy = ux + 1j * uy
    for _ in range(1, l_max + 1):
        z_pow.append(z_pow[-1] * z_xy)

    Pi = {}
    for M in range(l_max + 1):
        dfac = float(math.prod(range(1, 2 * M, 2))) if M > 0 else 1.0
        Pi[(M, M)] = np.full_like(uz, dfac)
        if M + 1 <= l_max:
            Pi[(M + 1, M)] = (2 * M + 1) * uz * Pi[(M, M)]
        for L in range(M + 2, l_max + 1):
            Pi[(L, M)] = ((2 * L - 1) * uz * Pi[(L - 1, M)] - (L + M - 1) * Pi[(L - 2, M)]) / float(L - M)

    ylm = {}
    for L in range(l_max + 1):
        kl = math.sqrt((2.0 * L + 1.0) / (4.0 * PI))
        for M in range(0, L + 1):
            phase_fac = ((-1) ** M) * math.sqrt(math.factorial(L - M) / math.factorial(L + M))
            val_pos = (kl * phase_fac * Pi[(L, M)]) * z_pow[M]
            ylm[(L, M)] = val_pos
            if M > 0:
                ylm[(L, -M)] = ((-1) ** M) * np.conj(val_pos)
    return ylm


def breakup_momentum(m: np.ndarray, pion_mass: float) -> np.ndarray:
    return 0.5 * np.sqrt(np.maximum(0.0, m * m - 4.0 * pion_mass * pion_mass))


def threshold_factor(m: np.ndarray, pole: float, L: int, pion_mass: float) -> np.ndarray:
    if L == 0:
        return np.ones_like(m, dtype=np.float64)
    q = breakup_momentum(m, pion_mass)
    q0 = float(breakup_momentum(np.array([pole]), pion_mass)[0])
    scale2 = 0.25
    return np.power((q / q0) * np.sqrt((q0 * q0 + scale2) / (q * q + scale2)), L)


def breit_wigner(m: np.ndarray, m0: float, gamma: float) -> np.ndarray:
    return (m0 * gamma) / ((m0 * m0 - m * m) - 1j * m0 * gamma)


def compute_wave_amplitudes(
    m: np.ndarray,
    waves: List[PartialWaveSpec],
    cfg: ToyModelConfig,
    t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates complex reflectivity coefficients a_plus (N, W) and a_minus (N, W)
    at mass array m (N,) and optional Mandelstam t (N,).
    At t = 0, integral_{S^2} dOmega I^0(m, t=0, Omega) == 1 in flat_mass_spectrum mode;
    for t > 0, each wave amplitude decays exponentially via exp(-0.5 * b_w * t * t_slope_scale).
    """
    m_arr = np.asarray(m, dtype=np.float64)
    N = m_arr.shape[0]
    W = len(waves)
    ap = np.zeros((N, W), dtype=np.complex128)
    am = np.zeros((N, W), dtype=np.complex128)

    for w_i, w in enumerate(waves):
        shape = breit_wigner(m_arr, w.pole_mass, w.width) * threshold_factor(
            m_arr, w.pole_mass, w.L, cfg.pion_mass
        )
        ap[:, w_i] = w.coup_plus * shape
        am[:, w_i] = w.coup_minus * shape

    if cfg.legacy_cosine_h2:
        w_norms = np.array([1.0 if w.m == 0 else 0.5 for w in waves], dtype=np.float64)[None, :]
        norm = np.sum(w_norms * (np.abs(ap) ** 2 + np.abs(am) ** 2), axis=1, keepdims=True)
    else:
        lm_keys = sorted({(w.L, w.m) for w in waves})
        norm = np.zeros((N, 1), dtype=np.float64)
        for lk in lm_keys:
            idxs = [i for i, w in enumerate(waves) if (w.L, w.m) == lk]
            cp_sum = np.sum(ap[:, idxs], axis=1)
            cm_sum = np.sum(am[:, idxs], axis=1)
            norm[:, 0] += 2.0 * (np.abs(cp_sum) ** 2 + np.abs(cm_sum) ** 2)

    if cfg.flat_mass_spectrum:
        scale = 1.0 / np.sqrt(np.maximum(norm, 1e-30))
    else:
        q = breakup_momentum(m_arr, cfg.pion_mass)
        scale = np.sqrt(2.0 * q / np.maximum(m_arr, 1e-12))[:, None]

    ap = ap * scale
    am = am * scale

    if cfg.enable_t and t is not None:
        t_arr = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        bp = np.array([w.t_slope_plus * cfg.t_slope_scale for w in waves], dtype=np.float64)[None, :]
        bm = np.array([w.t_slope_minus * cfg.t_slope_scale for w in waves], dtype=np.float64)[None, :]
        ap = ap * np.exp(-0.5 * bp * t_arr)
        am = am * np.exp(-0.5 * bm * t_arr)

    return ap, am


def compute_polarized_intensities(
    m: np.ndarray,
    cos_theta: np.ndarray,
    phi: np.ndarray,
    waves: List[PartialWaveSpec],
    cfg: ToyModelConfig,
    t: Optional[np.ndarray] = None,
    ylm_cache: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes (I0, I1, I2, I3) using exact JPAC reflectivity equations (Mathieu et al. 2019 Eqs. D11-D12):
      U^(eps)       = sum c^(eps)_{l,m} Y_l^m(theta, phi)
      U_tilde^(eps) = sum c^(eps)_{l,m} conj(Y_l^m(theta, phi))
      I0 = |U^(+)|^2 + |U_tilde^(+)|^2 + |U^(-)|^2 + |U_tilde^(-)|^2
      I1 = -2 Re( U^(+) conj(U_tilde^(+)) - U^(-) conj(U_tilde^(-)) )
      I2 = +2 Im( U^(+) conj(U_tilde^(+)) - U^(-) conj(U_tilde^(-)) )
      I3 = (|U^(+)|^2 - |U_tilde^(+)|^2) + (|U^(-)|^2 - |U_tilde^(-)|^2)
      I(Omega, Phi, hel) = I0 - P_lin * I1 * cos(2*Phi) - P_lin * I2 * sin(2*Phi) + hel * P_circ * I3
    """
    max_w_l = max(w.L for w in waves)
    ylm = ylm_cache if ylm_cache is not None else eval_complex_ylm_grid(max_w_l, cos_theta, phi)
    ap, am = compute_wave_amplitudes(m, waves, cfg, t=t)

    if cfg.legacy_cosine_h2:
        Ap = np.zeros(len(cos_theta), dtype=np.complex128)
        Am = np.zeros(len(cos_theta), dtype=np.complex128)
        for i, w in enumerate(waves):
            fac = math.sqrt(2.0) if (cfg.preset == "spdf_legacy" and w.m > 0) else 1.0
            re_y = np.real(ylm[(w.L, abs(w.m))]) if w.m >= 0 else np.imag(ylm[(w.L, abs(w.m))])
            Ap += (ap[:, i] * fac) * re_y
            Am += (am[:, i] * fac) * re_y
        I0 = np.abs(Ap) ** 2 + np.abs(Am) ** 2
        cross = Ap * np.conj(Am)
        I1 = -2.0 * np.real(cross)
        I2 = -2.0 * np.imag(cross)
        I3 = np.zeros_like(I0)
        return I0, I1, I2, I3

    Up = np.zeros(len(cos_theta), dtype=np.complex128)
    Utp = np.zeros(len(cos_theta), dtype=np.complex128)
    Um = np.zeros(len(cos_theta), dtype=np.complex128)
    Utm = np.zeros(len(cos_theta), dtype=np.complex128)

    for i, w in enumerate(waves):
        y = ylm[(w.L, w.m)]
        yc = np.conj(y)
        Up += ap[:, i] * y
        Utp += ap[:, i] * yc
        Um += am[:, i] * y
        Utm += am[:, i] * yc

    up2, utp2 = np.abs(Up) ** 2, np.abs(Utp) ** 2
    um2, utm2 = np.abs(Um) ** 2, np.abs(Utm) ** 2
    I0 = (up2 + utp2) + (um2 + utm2)
    diff_cross = Up * np.conj(Utp) - Um * np.conj(Utm)
    I1 = -2.0 * np.real(diff_cross)
    I2 = +2.0 * np.imag(diff_cross)
    I3 = (up2 - utp2) + (um2 - utm2)
    return I0, I1, I2, I3


def compute_envelope_bounds(
    waves: List[PartialWaveSpec], cfg: ToyModelConfig
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes safe piecewise upper bounds on I(m, [t], Omega, Phi, [helicity]) across
    `envelope_bins` (1D) or `envelope_bins x envelope_t_bins` (2D m x t) cells so
    exact rejection sampling retains high ~45% acceptance efficiency even under steep
    exponential t-decay.
    """
    p_lin = abs(cfg.p_gamma)
    p_circ = abs(cfg.p_gamma_circ) if cfg.use_circular_pol else 0.0
    tot_pol = math.hypot(p_lin, p_circ)
    if tot_pol >= 1.0:
        raise ValueError(
            f"Unphysical photon beam polarization sqrt(P_lin^2 + P_circ^2) = {tot_pol:.4f} >= 1.0!"
        )

    dm = (cfg.max_mass - cfg.min_mass) / cfg.envelope_bins
    c_grid = np.linspace(-1.0, 1.0, 72)
    p_grid = np.linspace(-PI, PI, 72, endpoint=False)
    cc, pp = np.meshgrid(c_grid, p_grid, indexing="ij")
    cc_f, pp_f = cc.ravel(), pp.ravel()
    max_w_l = max(w.L for w in waves)
    ylm_ang = eval_complex_ylm_grid(max_w_l, cc_f, pp_f)
    Y_mat = np.stack([ylm_ang[(w.L, w.m)] for w in waves], axis=0)
    Yc_mat = np.conj(Y_mat)

    nt = cfg.envelope_t_bins if cfg.enable_t else 1
    dt = ((cfg.max_t - cfg.min_t) / nt) if cfg.enable_t else 1.0
    bounds = np.zeros((cfg.envelope_bins, nt), dtype=np.float64)

    for ib in range(cfg.envelope_bins):
        lo_m = cfg.min_mass + ib * dm
        m_pts = np.linspace(lo_m, lo_m + dm, 4)
        ap0, am0 = compute_wave_amplitudes(m_pts, waves, cfg, t=None)  # (4, W) at t=0

        for it in range(nt):
            if cfg.enable_t:
                # Amplitudes decay monotonically with t -> maximum in cell [t_lo, t_hi] is at t_lo!
                t_lo = cfg.min_t + it * dt
                bp = np.array([w.t_slope_plus * cfg.t_slope_scale for w in waves])[None, :]
                bm = np.array([w.t_slope_minus * cfg.t_slope_scale for w in waves])[None, :]
                ap = ap0 * np.exp(-0.5 * bp * t_lo)
                am = am0 * np.exp(-0.5 * bm * t_lo)
            else:
                ap, am = ap0, am0

            Up = ap @ Y_mat
            Utp = ap @ Yc_mat
            Um = am @ Y_mat
            Utm = am @ Yc_mat

            up2, utp2 = np.abs(Up) ** 2, np.abs(Utp) ** 2
            um2, utm2 = np.abs(Um) ** 2, np.abs(Utm) ** 2
            I0 = (up2 + utp2) + (um2 + utm2)
            dc = Up * np.conj(Utp) - Um * np.conj(Utm)
            pol_lin = 2.0 * np.abs(dc)
            I3_abs = np.abs((up2 - utp2) + (um2 - utm2))
            max_val = float(np.max(I0 + p_lin * pol_lin + p_circ * I3_abs))
            bounds[ib, it] = 1.15 * max_val

    flat_bounds = bounds.ravel()
    cell_vol = dm * dt
    cdf = np.cumsum(flat_bounds * cell_vol)
    return flat_bounds, cdf, float(cdf[-1])


def export_true_moments(
    path: str,
    waves: List[PartialWaveSpec],
    cfg: ToyModelConfig,
    t_fixed: Optional[float] = None,
) -> None:
    """
    Computes exact full-acceptance, mass-bin-averaged truth moments via Gauss-Legendre quadrature.
      - If `t_fixed` is given (for 2D (m, t) slice evaluation), evaluates at exact t = t_fixed.
      - If `cfg.enable_t` and `t_fixed` is None, integrates over t in [min_t, max_t] via 16-point
        Gauss-Legendre quadrature.
      - Exports 11 columns (... H0 H1 H2 H3) when `cfg.use_circular_pol` is True, else 10 columns.
    """
    n_cos = max(36, 2 * cfg.l_max + 12)
    n_phi = max(72, 2 * (cfg.m_max + 8))
    cos_nodes, cos_weights = np.polynomial.legendre.leggauss(n_cos)
    phi_nodes = -PI + 2.0 * PI * (np.arange(n_phi) + 0.5) / n_phi
    dphi = 2.0 * PI / n_phi

    cc, pp = np.meshgrid(cos_nodes, phi_nodes, indexing="ij")
    cc_f, pp_f = cc.ravel(), pp.ravel()
    ang_w = (cos_weights[:, None] * np.full((1, n_phi), dphi)).ravel()

    ylm_full = eval_complex_ylm_grid(max(cfg.l_max, max(w.L for w in waves)), cc_f, pp_f)

    lm_pairs = [(L, M) for L in range(cfg.l_max + 1) for M in range(0, min(L, cfg.m_max) + 1)]
    re_basis = np.stack([np.real(ylm_full[(L, M)]) for (L, M) in lm_pairs], axis=0)
    im_basis = np.stack([np.imag(ylm_full[(L, M)]) for (L, M) in lm_pairs], axis=0)

    m_nodes_ref, m_weights_ref = np.polynomial.legendre.leggauss(12)
    dm = (cfg.max_mass - cfg.min_mass) / cfg.n_mass_bins

    if cfg.enable_t:
        if t_fixed is not None:
            t_nodes = np.array([float(t_fixed)], dtype=np.float64)
            t_weights = np.array([1.0], dtype=np.float64)
        else:
            tn_ref, tw_ref = np.polynomial.legendre.leggauss(12)
            t_mid = 0.5 * (cfg.min_t + cfg.max_t)
            t_half = 0.5 * (cfg.max_t - cfg.min_t)
            t_nodes = t_mid + t_half * tn_ref
            t_weights = 0.5 * tw_ref
    else:
        t_nodes = None
        t_weights = np.array([1.0], dtype=np.float64)

    Y_wave = np.stack([ylm_full[(w.L, w.m)] for w in waves], axis=0)
    Yc_wave = np.conj(Y_wave)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    t_hdr = f", t={t_fixed:.3f} GeV^2" if t_fixed is not None else (", t-integrated" if cfg.enable_t else "")
    cols_hdr = "H0_LM H1_LM H2_LM H3_LM" if cfg.use_circular_pol else "H0_LM H1_LM H2_LM"
    with open(path, "w") as f:
        f.write(f"# EXACT JPAC CONVENTIONS (Preset: {cfg.preset}{t_hdr}, H0(0,0)/K_0 = 1.0)\n")
        f.write("# FULL acceptance, GENERATOR-TRUTH projections over 4pi\n")
        f.write(f"# Bin_ID Mass_Min Mass_Max Mass_Center L M Moment {cols_hdr}\n")

        for ib in range(cfg.n_mass_bins):
            lo = cfg.min_mass + ib * dm
            hi = lo + dm
            mid = 0.5 * (lo + hi)
            m_quad = mid + 0.5 * dm * m_nodes_ref
            mw_quad = 0.5 * m_weights_ref

            if t_nodes is not None:
                mm_g, tt_g = np.meshgrid(m_quad, t_nodes, indexing="ij")
                ww_g = (mw_quad[:, None] * t_weights[None, :]).ravel()
                ap, am = compute_wave_amplitudes(mm_g.ravel(), waves, cfg, t=tt_g.ravel())
            else:
                ww_g = mw_quad
                ap, am = compute_wave_amplitudes(m_quad, waves, cfg, t=None)

            Up = ap @ Y_wave
            Utp = ap @ Yc_wave
            Um = am @ Y_wave
            Utm = am @ Yc_wave

            up2, utp2 = np.abs(Up) ** 2, np.abs(Utp) ** 2
            um2, utm2 = np.abs(Um) ** 2, np.abs(Utm) ** 2
            I0_m = (up2 + utp2) + (um2 + utm2)
            dc_m = Up * np.conj(Utp) - Um * np.conj(Utm)
            I1_m = -2.0 * np.real(dc_m)
            I2_m = +2.0 * np.imag(dc_m)
            I3_m = (up2 - utp2) + (um2 - utm2)

            I0_avg = (ww_g[:, None] * I0_m).sum(axis=0)
            I1_avg = (ww_g[:, None] * I1_m).sum(axis=0)
            I2_avg = (ww_g[:, None] * I2_m).sum(axis=0)
            I3_avg = (ww_g[:, None] * I3_m).sum(axis=0)

            h0_vec = re_basis @ (I0_avg * ang_w)
            h1_vec = re_basis @ (I1_avg * ang_w)
            h2_vec = im_basis @ (I2_avg * ang_w)
            h3_vec = im_basis @ (I3_avg * ang_w)

            norm = math.sqrt(4.0 * PI) * float(h0_vec[0])
            for k, (L, M) in enumerate(lm_pairs):
                v0 = float(h0_vec[k]) / norm
                v1 = float(h1_vec[k]) / norm
                v2 = 0.0 if M == 0 else float(h2_vec[k]) / norm
                if cfg.use_circular_pol:
                    v3 = 0.0 if M == 0 else float(h3_vec[k]) / norm
                    f.write(
                        f"{ib} {lo:.16e} {hi:.16e} {mid:.16e} {L} {M} H_{L}_{M} "
                        f"{v0:.16e} {v1:.16e} {v2:.16e} {v3:.16e}\n"
                    )
                else:
                    f.write(
                        f"{ib} {lo:.16e} {hi:.16e} {mid:.16e} {L} {M} H_{L}_{M} "
                        f"{v0:.16e} {v1:.16e} {v2:.16e}\n"
                    )


def write_sample_root(
    path: str,
    tree_name: str,
    target_events: int,
    physics: bool,
    apply_holes: bool,
    seed: int,
    waves: List[PartialWaveSpec],
    cfg: ToyModelConfig,
    batch_proposals: int = 500_000,
) -> None:
    """
    Vectorized exact rejection sampler writing standard ROOT TTree branches via uproot.recreate:
      1. Generates generator-level truth kinematics z_true (either physics intensity or flat PS).
      2. Applies forward detector smearing z_true -> x_reco when smearing is enabled.
      3. Evaluates detector acceptance holes on reconstructed detector angles x_reco.
      4. Saves reconstructed branches (and `*_true` branches whenever smearing or write_truth_branches is enabled).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dm = (cfg.max_mass - cfg.min_mass) / cfg.envelope_bins
    nt = cfg.envelope_t_bins if cfg.enable_t else 1
    dt = ((cfg.max_t - cfg.min_t) / nt) if cfg.enable_t else 1.0

    if physics:
        flat_bounds, cdf, integral_bound = compute_envelope_bounds(waves, cfg)

    save_truth = bool(cfg.smearing.is_enabled or cfg.write_truth_branches)

    acc_m_r, acc_t_r, acc_c_r, acc_p_r, acc_pol_r, acc_hel, acc_eff = [], [], [], [], [], [], []
    acc_m_t, acc_t_t, acc_c_t, acc_p_t, acc_pol_t = [], [], [], [], []
    n_acc = 0

    while n_acc < target_events:
        if physics:
            u = rng.uniform(0.0, integral_bound, size=batch_proposals)
            cell_idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(flat_bounds) - 1)
            ib = cell_idx // nt
            it = cell_idx % nt
            m_true = cfg.min_mass + (ib + rng.uniform(0.0, 1.0, size=batch_proposals)) * dm
            t_true = (
                cfg.min_t + (it + rng.uniform(0.0, 1.0, size=batch_proposals)) * dt
                if cfg.enable_t
                else None
            )
        else:
            m_true = rng.uniform(cfg.min_mass, cfg.max_mass, size=batch_proposals)
            t_true = (
                rng.uniform(cfg.min_t, cfg.max_t, size=batch_proposals) if cfg.enable_t else None
            )

        c_true = rng.uniform(-1.0, 1.0, size=batch_proposals)
        p_true = rng.uniform(-PI, PI, size=batch_proposals)
        pol_true = rng.uniform(-PI, PI, size=batch_proposals)
        hel_true = (
            np.where(rng.random(batch_proposals) < 0.5, -1.0, 1.0)
            if cfg.use_circular_pol
            else None
        )

        # Physics rejection step acts strictly on generator-level truth kinematics z_true!
        if physics:
            I0, I1, I2, I3 = compute_polarized_intensities(
                m_true, c_true, p_true, waves, cfg, t=t_true
            )
            intensity = (
                I0
                - cfg.p_gamma * np.cos(2.0 * pol_true) * I1
                - cfg.p_gamma * np.sin(2.0 * pol_true) * I2
            )
            if cfg.use_circular_pol and hel_true is not None:
                intensity = intensity + hel_true * cfg.p_gamma_circ * I3

            b_env = flat_bounds[cell_idx]
            if np.any(intensity > b_env * (1.0 + 1e-8)):
                max_ratio = float(np.max(intensity / b_env))
                raise RuntimeError(
                    f"Envelope violated (max ratio {max_ratio:.6f}): increase safety factor!"
                )
            if np.any(intensity < -1e-10 * b_env):
                raise RuntimeError("Negative physical intensity encountered!")

            keep_i = rng.uniform(0.0, b_env) < np.maximum(0.0, intensity)
            m_true = m_true[keep_i]
            if t_true is not None:
                t_true = t_true[keep_i]
            c_true = c_true[keep_i]
            p_true = p_true[keep_i]
            pol_true = pol_true[keep_i]
            if hel_true is not None:
                hel_true = hel_true[keep_i]

        if len(m_true) == 0:
            continue

        # Forward detector smearing z_true -> x_reco
        if cfg.smearing.is_enabled:
            m_reco, t_reco, c_reco, p_reco, pol_reco = apply_detector_smearing(
                rng, m_true, t_true, c_true, p_true, pol_true, cfg
            )
        else:
            m_reco, t_reco, c_reco, p_reco, pol_reco = m_true, t_true, c_true, p_true, pol_true

        # Detector acceptance mask acts on reconstructed hit coordinates (c_reco, p_reco)
        eff = detector_efficiency(c_reco, p_reco, cfg.holes)
        if apply_holes:
            keep_acc = eff == 1.0
            m_reco, c_reco, p_reco, pol_reco, eff = (
                m_reco[keep_acc],
                c_reco[keep_acc],
                p_reco[keep_acc],
                pol_reco[keep_acc],
                eff[keep_acc],
            )
            m_true, c_true, p_true, pol_true = (
                m_true[keep_acc],
                c_true[keep_acc],
                p_true[keep_acc],
                pol_true[keep_acc],
            )
            if t_reco is not None:
                t_reco = t_reco[keep_acc]
                t_true = t_true[keep_acc]
            if hel_true is not None:
                hel_true = hel_true[keep_acc]

        if len(m_reco) == 0:
            continue

        need = target_events - n_acc
        if len(m_reco) > need:
            m_reco, c_reco, p_reco, pol_reco, eff = (
                m_reco[:need],
                c_reco[:need],
                p_reco[:need],
                pol_reco[:need],
                eff[:need],
            )
            m_true, c_true, p_true, pol_true = (
                m_true[:need],
                c_true[:need],
                p_true[:need],
                pol_true[:need],
            )
            if t_reco is not None:
                t_reco = t_reco[:need]
                t_true = t_true[:need]
            if hel_true is not None:
                hel_true = hel_true[:need]

        acc_m_r.append(m_reco)
        acc_c_r.append(c_reco)
        acc_p_r.append(p_reco)
        acc_pol_r.append(pol_reco)
        acc_eff.append(eff)
        if t_reco is not None:
            acc_t_r.append(t_reco)
        if hel_true is not None:
            acc_hel.append(hel_true)

        if save_truth:
            acc_m_t.append(m_true)
            acc_c_t.append(c_true)
            acc_p_t.append(p_true)
            acc_pol_t.append(pol_true)
            if t_true is not None:
                acc_t_t.append(t_true)

        n_acc += len(m_reco)

    payload = {
        "UID": np.arange(target_events, dtype=np.int64),
        "Pi0Pi0_M": np.concatenate(acc_m_r),
    }
    if cfg.enable_t:
        payload["t"] = np.concatenate(acc_t_r)
    payload["costheta_GJ_new"] = np.concatenate(acc_c_r)
    payload["Phi_GJ_new"] = np.concatenate(acc_p_r)
    payload["polPhi"] = np.concatenate(acc_pol_r)
    if cfg.use_circular_pol:
        payload["helicity"] = np.concatenate(acc_hel)
    payload["efficiency"] = np.concatenate(acc_eff)

    if save_truth:
        tp = cfg.truth_prefix or ""
        ts = cfg.truth_suffix if cfg.truth_suffix is not None else "_true"
        if not tp and not ts:
            ts = "_true"
        payload[f"{tp}Pi0Pi0_M{ts}"] = np.concatenate(acc_m_t)
        if cfg.enable_t:
            payload[f"{tp}t{ts}"] = np.concatenate(acc_t_t)
        payload[f"{tp}costheta_GJ{ts}"] = np.concatenate(acc_c_t)
        payload[f"{tp}Phi_GJ{ts}"] = np.concatenate(acc_p_t)
        payload[f"{tp}polPhi{ts}"] = np.concatenate(acc_pol_t)
        if cfg.use_circular_pol:
            payload[f"{tp}helicity{ts}"] = payload["helicity"].copy()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    branch_types = {k: v.dtype for k, v in payload.items()}
    with uproot.recreate(path) as fout:
        fout.mktree(tree_name, branch_types)
        fout[tree_name].extend(payload)

    with uproot.open(f"{path}:{tree_name}") as t_check:
        if t_check.num_entries != target_events:
            raise RuntimeError(
                f"Verification failed on {path}: expected {target_events}, got {t_check.num_entries}"
            )
        if apply_holes:
            arrs = t_check.arrays(["costheta_GJ_new", "Phi_GJ_new", "efficiency"], library="np")
            re_eff = detector_efficiency(arrs["costheta_GJ_new"], arrs["Phi_GJ_new"], cfg.holes)
            if not (np.all(arrs["efficiency"] == 1.0) and np.all(re_eff == 1.0)):
                raise RuntimeError(
                    f"Saved WITH_HOLES event in {path} failed detector mask verification!"
                )

    print(
        f"  [VERIFIED] {os.path.basename(path):38s} | {target_events:8d} events ({time.time() - t0:.2f}s)"
    )


def generate_complete_toy_suite(
    output_dir: str,
    preset: str = "spdf_multi_m",
    target_events: int = 1_000_000,
    flat_events: int = 2_000_000,
    l_max: int = 6,
    m_max: int = 6,
    seed: int = 42,
    tree_name: str = "ToyTree",
    enable_t: bool = False,
    min_t: float = 0.0,
    max_t: float = 1.0,
    t_slope_scale: float = 1.0,
    t_truth_slices: Tuple[float, ...] = (0.15, 0.45, 0.75),
    use_circular_pol: bool = False,
    p_gamma_lin: float = 0.35,
    p_gamma_circ: float = 0.65,
    sigma_costh: float = 0.0,
    sigma_phi: float = 0.0,
    sigma_pol_phi: Optional[float] = None,
    sigma_mass: float = 0.0,
    sigma_t: float = 0.0,
    write_truth_branches: bool = False,
    truth_prefix: str = "",
    truth_suffix: str = "_true",
    holes_only: bool = False,
) -> Dict[str, str]:
    """
    Generates the closure test suite (truth tables + WITH_HOLES and optional NO_HOLES MC/Data pairs),
    supporting detector resolution smearing, exponential t-decay, and circular polarization H^3.
    """
    eff_sigma_pol = float(sigma_phi) if sigma_pol_phi is None else float(sigma_pol_phi)
    smearing = DetectorSmearingConfig(
        sigma_costh=float(sigma_costh),
        sigma_phi=float(sigma_phi),
        sigma_pol_phi=eff_sigma_pol,
        sigma_mass=float(sigma_mass),
        sigma_t=float(sigma_t),
    )
    cfg = ToyModelConfig(
        preset=preset,
        l_max=l_max,
        m_max=m_max,
        p_gamma=p_gamma_lin,
        use_circular_pol=use_circular_pol,
        p_gamma_circ=p_gamma_circ,
        enable_t=enable_t,
        min_t=min_t,
        max_t=max_t,
        t_slope_scale=t_slope_scale,
        write_truth_branches=write_truth_branches,
        truth_prefix=truth_prefix,
        truth_suffix=truth_suffix,
        smearing=smearing,
    )
    waves = build_wave_set(preset)
    os.makedirs(output_dir, exist_ok=True)

    tag = "SPDF" if preset == "spdf_legacy" else "SPDF_multiM"
    paths = {
        "truth": os.path.join(output_dir, f"generated_moments_{tag}_binAveraged.txt"),
        "mc_holes": os.path.join(output_dir, "flat_phase_space_WITH_HOLES.root"),
        "data_holes": os.path.join(output_dir, f"toy_{tag}_flatPS_holes.root"),
    }
    if not holes_only:
        paths["mc_no_holes"] = os.path.join(output_dir, "flat_phase_space_NO_HOLES.root")
        paths["data_no_holes"] = os.path.join(output_dir, f"toy_{tag}_flatPS_NO_HOLES.root")

    print(
        f">>> Exporting exact Gauss-Legendre truth moments "
        f"(preset={preset}, enable_t={enable_t}, circ_pol={use_circular_pol})..."
    )
    export_true_moments(paths["truth"], waves, cfg, t_fixed=None)
    print(f"  [SAVED] {paths['truth']}")

    if enable_t and t_truth_slices:
        for tv in t_truth_slices:
            t_key = f"truth_t{tv:.2f}"
            t_path = os.path.join(output_dir, f"generated_moments_{tag}_t{tv:.2f}.txt")
            export_true_moments(t_path, waves, cfg, t_fixed=float(tv))
            paths[t_key] = t_path
            print(f"  [SAVED] {t_path}")

    if smearing.is_enabled:
        print(
            f">>> Detector Smearing ACTIVE: sigma_costh in [{smearing.sigma_costh:.3f}, "
            f"{2.0 * smearing.sigma_costh:.3f}] (linear 2x), sigma_phi={smearing.sigma_phi:.3f} rad, "
            f"sigma_polPhi={smearing.sigma_pol_phi:.3f} rad, sigma_m={smearing.sigma_mass:.4f} GeV, "
            f"sigma_t={smearing.sigma_t:.4f} GeV^2"
        )

    print(f">>> Generating ROOT event samples in {output_dir}...")
    write_sample_root(paths["mc_holes"], tree_name, flat_events, False, True, seed + 1, waves, cfg)
    write_sample_root(paths["data_holes"], tree_name, target_events, True, True, seed, waves, cfg)
    if not holes_only:
        write_sample_root(
            paths["mc_no_holes"], tree_name, flat_events, False, False, seed + 2, waves, cfg
        )
        write_sample_root(
            paths["data_no_holes"], tree_name, target_events, True, False, seed + 3, waves, cfg
        )
    return paths
