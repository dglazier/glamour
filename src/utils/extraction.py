import os
import pandas as pd

def save_extracted_moments(predicted_coefficients, mass_grid, l_max, num_alphas, out_dir):
    """
    Unflattens the ML node predictions and saves them to the legacy space-delimited format.
    
    Args:
        predicted_coefficients (np.ndarray): Shape (len(mass_grid), num_alphas * (L_max+1)^2)
        mass_grid (np.ndarray): 1D array of mass points.
        l_max (int): Maximum angular momentum.
        num_alphas (int): Number of polarization states (3 or 4).
        out_dir (str): Output directory path.
    """
    results = []
    
    # Reconstruct the exact nested structure used to build the network's final layer
    keys = []
    for alpha in range(num_alphas):
        for L in range(l_max + 1):
            for M in range(0, L + 1):
                keys.append((alpha, L, M))
                
    for i, mass_val in enumerate(mass_grid.flatten()):
        for node_idx, (alpha, L, M) in enumerate(keys):
            val = predicted_coefficients[i, node_idx]
            results.append((mass_val, alpha, L, M, val))
            
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "extracted_moments.txt")
    
    df = pd.DataFrame(results, columns=["mass", "alpha", "L", "M", "value"])
    df.to_csv(out_file, sep=" ", index=False)
    
    return out_file
