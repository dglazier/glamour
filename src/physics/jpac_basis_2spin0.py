import math
import torch
import torch.nn as nn
import numpy as np


def angles_to_uv(cos_theta, phi, pol_phi):
    """
    Maps (cos_theta, phi, pol_phi) to smooth unit-manifold vectors:
      u_hat = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta)) in S^2
      v_hat = (cos(pol_phi), sin(pol_phi)) in S^1
    """
    cos_c = torch.clamp(cos_theta, -1.0, 1.0)
    sin_theta = torch.sqrt(torch.clamp(1.0 - cos_c * cos_c, min=0.0))
    u_hat = torch.stack(
        [sin_theta * torch.cos(phi), sin_theta * torch.sin(phi), cos_c], dim=-1
    )
    v_hat = torch.stack([torch.cos(pol_phi), torch.sin(pol_phi)], dim=-1)
    return u_hat, v_hat


class DifferentiableJPACBasis(nn.Module):
    """
    Computes JPAC Spherical Harmonics natively within the PyTorch computational graph
    using an exact square-root-free Cartesian solid-harmonic polynomial recurrence on
    u_hat = (u_x, u_y, u_z) in S^2 and v_hat = (cos(Phi), sin(Phi)) in S^1.

    Eliminates the d/d(cos_theta) sqrt(1 - cos^2(theta)) pole singularity at
    cos(theta) = +/- 1 analytically without coordinate clamping.
    """

    def __init__(self, l_max, use_circular_pol=False):
        super().__init__()
        self.l_max = l_max
        self.use_circular_pol = use_circular_pol
        self.num_moments = (l_max + 1) * (l_max + 2) // 2

        # Precompute Condon-Shortley phases and factorial ratios: (-1)^M * sqrt((L-M)! / (L+M)!)
        norms = {}
        for L in range(self.l_max + 1):
            for M in range(0, L + 1):
                coeff = ((-1) ** M) * math.sqrt(
                    math.factorial(L - M) / math.factorial(L + M)
                )
                norms[(L, M)] = coeff
        self.norms = norms

    def forward_manifold(
        self, u_hat, v_hat, helicity=None, p_gamma_lin=0.35, p_gamma_circ=0.65
    ):
        """
        Evaluates basis functions smoothly from Cartesian unit vectors u_hat (N, 3)
        and v_hat (N, 2) with C^infinity derivatives everywhere, including both poles.
        """
        ux = u_hat[:, 0]
        uy = u_hat[:, 1]
        uz = u_hat[:, 2]

        # Complex azimuthal power recurrence: (ux + i uy)^M = C_M + i S_M
        C = [torch.ones_like(ux)]
        S = [torch.zeros_like(ux)]
        for _ in range(1, self.l_max + 1):
            c_prev, s_prev = C[-1], S[-1]
            C.append(ux * c_prev - uy * s_prev)
            S.append(uy * c_prev + ux * s_prev)

        # Derivative Legendre polynomial recurrence: Pi_L^M(uz) = d^M P_L(uz) / d(uz)^M
        Pi = {}
        for M in range(self.l_max + 1):
            dfac = float(math.prod(range(1, 2 * M, 2))) if M > 0 else 1.0
            Pi[(M, M)] = torch.full_like(ux, dfac)
            if M + 1 <= self.l_max:
                Pi[(M + 1, M)] = (2 * M + 1) * uz * Pi[(M, M)]
            for L in range(M + 2, self.l_max + 1):
                term1 = (2 * L - 1) * uz * Pi[(L - 1, M)]
                term2 = (L + M - 1) * Pi[(L - 2, M)]
                Pi[(L, M)] = (term1 - term2) / float(L - M)

        c_pol = v_hat[:, 0]
        s_pol = v_hat[:, 1]
        cos_2Phi = c_pol * c_pol - s_pol * s_pol
        sin_2Phi = 2.0 * s_pol * c_pol

        safe_plin = max(float(p_gamma_lin), 1e-6)
        safe_pcirc = max(float(p_gamma_circ), 1e-6)

        f0_list, f1_list, f2_list, f3_list = [], [], [], []
        for L in range(self.l_max + 1):
            for M in range(0, L + 1):
                norm_val = self.norms[(L, M)]
                pi_val = Pi[(L, M)]

                re_y_over_kl = norm_val * pi_val * C[M]
                im_y_over_kl = norm_val * pi_val * S[M]

                f0_list.append(re_y_over_kl)
                f1_list.append(2.0 * cos_2Phi * re_y_over_kl / safe_plin)
                f2_list.append(-2.0 * sin_2Phi * im_y_over_kl / safe_plin)
                if self.use_circular_pol:
                    f3_list.append((helicity / safe_pcirc) * im_y_over_kl)

        bases = {
            "f0": torch.stack(f0_list, dim=1),
            "f1": torch.stack(f1_list, dim=1),
            "f2": torch.stack(f2_list, dim=1),
        }
        if self.use_circular_pol:
            bases["f3"] = torch.stack(f3_list, dim=1)

        return bases

    def forward(
        self, cos_theta, phi, pol_phi, helicity=None, p_gamma_lin=0.35, p_gamma_circ=0.65
    ):
        u_hat, v_hat = angles_to_uv(cos_theta, phi, pol_phi)
        return self.forward_manifold(
            u_hat, v_hat, helicity=helicity, p_gamma_lin=p_gamma_lin, p_gamma_circ=p_gamma_circ
        )


# Kept for dataset pre-computation compatibility (used by kernel / NTK losses)
try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y

    def sph_harm(m, n, phi, theta):
        return sph_harm_y(n, m, theta, phi)


class JPACBasisGenerator:
    def __init__(self, l_max, use_circular_pol=False):
        self.l_max = l_max
        self.use_circular_pol = use_circular_pol
        self.num_moments = (l_max + 1) * (l_max + 2) // 2

    def compute(
        self, cos_theta, phi, pol_phi, helicity=None, p_gamma_lin=0.35, p_gamma_circ=0.65
    ):
        N = len(cos_theta)
        theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))

        f0 = np.zeros((N, self.num_moments), dtype=np.float32)
        f1 = np.zeros((N, self.num_moments), dtype=np.float32)
        f2 = np.zeros((N, self.num_moments), dtype=np.float32)
        if self.use_circular_pol:
            f3 = np.zeros((N, self.num_moments), dtype=np.float32)

        cos_2Phi = np.cos(2.0 * pol_phi)
        sin_2Phi = np.sin(2.0 * pol_phi)

        idx = 0
        for L in range(self.l_max + 1):
            K_L = np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))
            for M in range(0, L + 1):
                Y_LM = sph_harm(M, L, phi, theta)
                Re_Y = np.real(Y_LM)
                Im_Y = np.imag(Y_LM)

                f0[:, idx] = Re_Y / K_L
                f1[:, idx] = 2.0 * cos_2Phi * Re_Y / (p_gamma_lin * K_L)
                f2[:, idx] = -2.0 * sin_2Phi * Im_Y / (p_gamma_lin * K_L)
                if self.use_circular_pol:
                    f3[:, idx] = (helicity / p_gamma_circ) * Im_Y / K_L
                idx += 1

        bases = {"f0": f0, "f1": f1, "f2": f2}
        if self.use_circular_pol:
            bases["f3"] = f3
        return bases
