import torch
import torch.nn as nn

class JPAC2Spin0Net(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.l_max = getattr(args, 'l_max', 6)
        self.num_dependents = getattr(args, 'num_dependents', 1)
        self.use_circular_pol = getattr(args, 'use_circular_pol', False)
        
        self.p_lin = getattr(args, 'p_gamma_lin', 0.35)
        self.p_circ = getattr(args, 'p_gamma_circ', 0.85)
        
        self.num_moments_per_alpha = (self.l_max + 1) * (self.l_max + 2) // 2
        self.num_alphas = 4 if self.use_circular_pol else 3
        self.total_moment_nodes = self.num_alphas * self.num_moments_per_alpha
        
        # Build the exact analytical norm inverses
        self._build_norm_inv()
        
        hidden_units = getattr(args, 'unfolder_hidden_units', [128, 128, 64])
        layers = []
        in_dim = self.num_dependents
        for out_dim in hidden_units:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.SiLU())
            in_dim = out_dim
            
        layers.append(nn.Linear(in_dim, self.total_moment_nodes))
        self.dependent_mlp = nn.Sequential(*layers)

    def _build_norm_inv(self):
        n0 = torch.zeros(self.num_moments_per_alpha)
        n1 = torch.zeros(self.num_moments_per_alpha)
        n2 = torch.zeros(self.num_moments_per_alpha)
        n3 = torch.zeros(self.num_moments_per_alpha)
        
        pl_sq = self.p_lin ** 2
        pc_sq = self.p_circ ** 2
        
        idx = 0
        for L in range(self.l_max + 1):
            for M in range(0, L + 1):
                # Alpha 0
                n0[idx] = (2*L + 1) if M == 0 else 2*(2*L + 1)
                # Alpha 1
                n1[idx] = (pl_sq*(2*L + 1)/2.0) if M == 0 else (pl_sq*(2*L + 1))
                # Alpha 2 (M=0 is physically zero)
                if M > 0: n2[idx] = pl_sq*(2*L + 1)
                # Alpha 3
                if M > 0: n3[idx] = 2.0 * pc_sq * (2*L + 1)
                idx += 1
                
        self.register_buffer("n0", n0)
        self.register_buffer("n1", n1)
        self.register_buffer("n2", n2)
        self.register_buffer("n3", n3)

    def forward(self, dependents_x, jpac_bases_dict):
        coeffs = self.dependent_mlp(dependents_x)
        sz = self.num_moments_per_alpha
        
        h0 = coeffs[:, :sz]
        h1 = coeffs[:, sz:2*sz]
        h2 = coeffs[:, 2*sz:3*sz]
        
        # Scale bases internally by inverse norms so the network learns true integrals
        f_dr_0 = torch.sum(h0 * (jpac_bases_dict['f0'] * self.n0), dim=1, keepdim=True)
        f_dr_1 = torch.sum(h1 * (jpac_bases_dict['f1'] * self.n1), dim=1, keepdim=True)
        f_dr_2 = torch.sum(h2 * (jpac_bases_dict['f2'] * self.n2), dim=1, keepdim=True)
        
        density_ratio = f_dr_0 + f_dr_1 + f_dr_2
        if self.use_circular_pol:
            h3 = coeffs[:, 3*sz:]
            density_ratio += torch.sum(h3 * (jpac_bases_dict['f3'] * self.n3), dim=1, keepdim=True)
            
        return density_ratio, None
