import numpy as np
import uproot


def sanitize_weights(weights, clip_percentile=99.0, max_val=1e6):
    """
    Cleans event weights (e.g., drSignal): removes non-finite values and extreme outliers,
    and applies symmetric clipping at the given percentile of positive weights.
    """
    w = np.asarray(weights, dtype=np.float32).copy()
    invalid = ~np.isfinite(w) | (np.abs(w) >= max_val)
    w[invalid] = 0.0

    pos_w = w[w > 0]
    if len(pos_w) > 0 and clip_percentile is not None:
        bound = np.percentile(pos_w, clip_percentile)
        w = np.clip(w, -bound, bound)

    return w


def load_root_data(
    file_path,
    dependent_cols,
    cos_th_col="CosTh",
    phi_col="Phi",
    pol_phi_col="PolPhi",
    helicity_col=None,
    weight_col=None,
    tree_name=None,
    max_events=None,
    clip_percentile=99.0,
):
    """
    Loads kinematic arrays from a ROOT file into contiguous float32 NumPy arrays.

    Returns:
        dict with keys:
            'dependents': (N, D) float32 array
            'angles':     (N, 3) or (N, 4) float32 array [CosTh, Phi, PolPhi, (Helicity)]
            'cos_th':     (N,) float32 array
            'phi':        (N,) float32 array
            'pol_phi':    (N,) float32 array
            'helicity':   (N,) float32 array or None
            'weights':    (N,) float32 array
    """
    branches = list(dependent_cols) + [cos_th_col, phi_col, pol_phi_col]
    if helicity_col is not None:
        branches.append(helicity_col)

    with uproot.open(file_path) as f:
        if tree_name is None:
            # Auto-select the first TTree in the file
            trees = [k.split(";")[0] for k, v in f.classnames().items() if "TTree" in v]
            if not trees:
                raise ValueError(f"No TTree found in {file_path}")
            tree_name = trees[0]

        tree = f[tree_name]
        available_branches = set(tree.keys())

        has_weights = weight_col is not None and weight_col in available_branches
        if has_weights:
            branches.append(weight_col)

        arrays = tree.arrays(branches, entry_stop=max_events, library="np")

    cos_th = np.clip(arrays[cos_th_col].astype(np.float32), -1.0, 1.0)
    phi = ((arrays[phi_col].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi
    pol_phi = ((arrays[pol_phi_col].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi

    angle_list = [cos_th, phi, pol_phi]
    helicity = None
    if helicity_col is not None:
        helicity = arrays[helicity_col].astype(np.float32)
        angle_list.append(helicity)

    angles = np.column_stack(angle_list).astype(np.float32)
    dependents = np.column_stack(
        [arrays[col].astype(np.float32) for col in dependent_cols]
    ).astype(np.float32)

    if has_weights:
        weights = sanitize_weights(arrays[weight_col], clip_percentile=clip_percentile)
    else:
        weights = np.ones(len(cos_th), dtype=np.float32)

    return {
        "dependents": dependents,
        "angles": angles,
        "cos_th": cos_th,
        "phi": phi,
        "pol_phi": pol_phi,
        "helicity": helicity,
        "weights": weights,
    }
