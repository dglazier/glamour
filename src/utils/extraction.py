import os
import pandas as pd


def save_extracted_moments(
    predicted_coefficients, mass_grid, l_max, num_alphas, out_dir, uncertainties=None
):
    """
    Unflattens the ML node predictions (and optional statistical uncertainties)
    and saves them to the space-delimited format.
    """
    results = []

    keys = []
    for alpha in range(num_alphas):
        for L in range(l_max + 1):
            for M in range(0, L + 1):
                keys.append((alpha, L, M))

    has_unc = uncertainties is not None
    for i, mass_val in enumerate(mass_grid.flatten()):
        for node_idx, (alpha, L, M) in enumerate(keys):
            val = float(predicted_coefficients[i, node_idx])
            if has_unc:
                err = float(uncertainties[i, node_idx])
                results.append((mass_val, alpha, L, M, val, err))
            else:
                results.append((mass_val, alpha, L, M, val))

    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "extracted_moments.txt")

    cols = ["mass", "alpha", "L", "M", "value", "uncertainty"] if has_unc else ["mass", "alpha", "L", "M", "value"]
    df = pd.DataFrame(results, columns=cols)
    df.to_csv(out_file, sep=" ", index=False)

    return out_file
