import numpy as np
import scipy.special as sc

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
        # FIXED: M only goes from 0 to L. Eliminates perfect collinearity.
        self.num_moments = (l_max + 1) * (l_max + 2) // 2
        self.num_alphas = 4 if use_circular_pol else 3

    def compute(self, cos_theta, phi, pol_phi, helicity=None, p_gamma_lin=0.35, p_gamma_circ=0.85):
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
            for M in range(0, L + 1):  # STRICTLY M >= 0
                Y_LM = sph_harm(M, L, phi, theta)
                Re_Y = np.real(Y_LM)
                Im_Y = np.imag(Y_LM)
                K_L = np.sqrt((2.0 * L + 1.0) / (4.0 * np.pi))
                
                f0[:, idx] = Re_Y / K_L
                f1[:, idx] = 2.0 * cos_2Phi * Re_Y / (p_gamma_lin * K_L)
                f2[:, idx] = -2.0 * sin_2Phi * Im_Y / (p_gamma_lin * K_L)
                if self.use_circular_pol:
                    f3[:, idx] = (helicity / p_gamma_circ) * Im_Y / K_L
                idx += 1
                
        bases = {'f0': f0, 'f1': f1, 'f2': f2}
        if self.use_circular_pol: bases['f3'] = f3
        return bases
