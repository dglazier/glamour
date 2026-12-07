import os
import numpy as np
import uproot


def sanitize_weights(weights, clip_percentile=100.0, max_val=1e6):
    """
    Cleans event weights (signed sWeights, positive drWeights, or MC generator weights):
      - Removes non-finite values and extreme corrupt outliers (|w| >= max_val).
      - Preserves negative sWeights without asymmetric clipping when clip_percentile >= 100.0
        (critical for high-background sPlot samples where |w_min| > w_max!).
      - When clip_percentile < 100.0, clips symmetrically at that percentile of |w|.
    """
    w = np.asarray(weights, dtype=np.float32).copy()
    invalid = ~np.isfinite(w) | (np.abs(w) >= max_val)
    w[invalid] = 0.0

    if clip_percentile is not None and float(clip_percentile) < 100.0 and len(w) > 0:
        abs_nz = np.abs(w[w != 0.0])
        if len(abs_nz) > 0:
            bound = float(np.percentile(abs_nz, float(clip_percentile)))
            if bound > 0.0:
                w = np.clip(w, -bound, bound)

    return w


def summarize_weights(weights, label="Sample"):
    """
    Computes Kish / sPlot effective sample statistics for logging and validation.
    """
    w64 = np.asarray(weights, dtype=np.float64)
    n_tot = len(w64)
    w_sum = float(np.sum(w64))
    w_sq_sum = float(np.sum(w64 * w64))
    w_min = float(np.min(w64)) if n_tot > 0 else 0.0
    w_max = float(np.max(w64)) if n_tot > 0 else 0.0
    n_neg = int(np.sum(w64 < 0.0))
    n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-15)
    return {
        "label": label,
        "n_tot": n_tot,
        "w_sum": w_sum,
        "w_sq_sum": w_sq_sum,
        "w_min": w_min,
        "w_max": w_max,
        "n_neg": n_neg,
        "frac_neg": float(n_neg / max(n_tot, 1)),
        "n_eff": float(n_eff),
        "has_negative": bool(n_neg > 0),
    }


def _infer_truth_col_name(
    reco_col,
    available_branches,
    truth_prefix="",
    truth_suffix="_true",
    explicit_override=None,
):
    """
    Infers the matching generator-level truth branch name in a ROOT tree if present.
    Checks explicit override first, then `<truth_prefix><col><truth_suffix>` and stem variants
    where common reconstructed tags (`_new`, `_reco`, `_rec`, `_meas`, `reco_`, `rec_`) are stripped
    (e.g. `costheta_GJ_new` -> `costheta_GJ_true` or `true_costheta_GJ`).
    """
    if explicit_override is not None:
        if explicit_override in available_branches:
            return explicit_override
        raise ValueError(
            f"Explicit truth branch override '{explicit_override}' not found in ROOT tree. "
            f"Available branches: {sorted(available_branches)}"
        )

    prefix = str(truth_prefix or "")
    suffix = str(truth_suffix or "")
    if not prefix and not suffix:
        return None

    stems = [reco_col]
    for reco_sfx in ("_new", "_reco", "_rec", "_meas"):
        if reco_col.endswith(reco_sfx) and len(reco_col) > len(reco_sfx):
            stems.append(reco_col[: -len(reco_sfx)])
    for reco_pfx in ("reco_", "rec_", "meas_"):
        if reco_col.startswith(reco_pfx) and len(reco_col) > len(reco_pfx):
            stems.append(reco_col[len(reco_pfx) :])

    for stem in stems:
        cand = f"{prefix}{stem}{suffix}"
        if cand != reco_col and cand in available_branches:
            return cand
    return None


def _concat_or_mmap(chunks, shape_tail, mmap_path=None):
    total_n = sum(len(c) for c in chunks)
    full_shape = (total_n,) + shape_tail
    if mmap_path is not None:
        os.makedirs(os.path.dirname(mmap_path), exist_ok=True)
        out = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=full_shape)
    else:
        out = np.empty(full_shape, dtype=np.float32)
    offset = 0
    for c in chunks:
        k = len(c)
        if k > 0:
            out[offset : offset + k] = c
            offset += k
    if mmap_path is not None:
        out.flush()
    return out


def load_root_data(
    file_path,
    dependent_cols,
    cos_th_col="CosTh",
    phi_col="Phi",
    pol_phi_col="PolPhi",
    helicity_col=None,
    use_circular_pol=False,
    weight_col=None,
    sweight_col=None,
    tree_name=None,
    max_events=None,
    clip_percentile=100.0,
    mass_col=None,
    mass_min=None,
    mass_max=None,
    load_truth_branches=False,
    truth_prefix="",
    truth_suffix="_true",
    cos_th_true_col=None,
    phi_true_col=None,
    pol_phi_true_col=None,
    helicity_true_col=None,
    step_size="128 MB",
    mmap_dir=None,
    mmap_tag="data",
):
    """
    Streams kinematic arrays from a ROOT file in bounded `step_size` chunks (memory-safe
    to 100M+ events without full-tree float64 RAM spikes), applies invariant mass cuts per
    chunk, stores angles with zero-copy 1D column views, supports optional `np.memmap`
    out-of-core backing (`mmap_dir`), and tracks both training weights (`weight_col`, e.g.
    sWeights or drWeights) and optional variance weights (`sweight_col` when training on
    positive drWeights while propagating exact sum(sWeight^2) uncertainties).
    """
    with uproot.open(file_path) as f:
        if tree_name is None:
            trees = [
                k.split(";")[0]
                for k, v in f.classnames().items()
                if ("TTree" in v or "RNTuple" in v)
            ]
            if not trees:
                raise ValueError(f"No TTree found in {file_path}")
            tree_name = trees[0]

        tree = f[tree_name]
        available_branches = set(tree.keys())

        if use_circular_pol and helicity_col is None:
            if "helicity" in available_branches:
                helicity_col = "helicity"
            else:
                raise ValueError(
                    f"--use_circular_pol enabled, but no 'helicity' branch found in {file_path}. "
                    "Specify --helicity_col explicitly."
                )

        branches = list(dependent_cols) + [cos_th_col, phi_col, pol_phi_col]
        if helicity_col is not None and helicity_col not in branches:
            branches.append(helicity_col)
        if mass_col is not None and mass_col not in branches:
            branches.append(mass_col)

        has_weights = False
        if weight_col is not None:
            if weight_col in available_branches:
                has_weights = True
                if weight_col not in branches:
                    branches.append(weight_col)
            else:
                raise ValueError(
                    f"Requested weight branch '{weight_col}' not found in {file_path}. "
                    f"Available branches: {sorted(available_branches)}"
                )

        has_sweights = False
        if sweight_col is not None:
            if sweight_col in available_branches:
                has_sweights = True
                if sweight_col not in branches:
                    branches.append(sweight_col)
            else:
                raise ValueError(
                    f"Requested sWeight uncertainty branch '{sweight_col}' not found in {file_path}. "
                    f"Available branches: {sorted(available_branches)}"
                )

        truth_dep_cols = []
        c_true_name = p_true_name = pol_true_name = h_true_name = None
        truth_branch_map = {}
        if load_truth_branches:
            truth_dep_cols = [
                _infer_truth_col_name(
                    col, available_branches, truth_prefix=truth_prefix, truth_suffix=truth_suffix
                )
                for col in dependent_cols
            ]
            c_true_name = _infer_truth_col_name(
                cos_th_col,
                available_branches,
                truth_prefix=truth_prefix,
                truth_suffix=truth_suffix,
                explicit_override=cos_th_true_col,
            )
            p_true_name = _infer_truth_col_name(
                phi_col,
                available_branches,
                truth_prefix=truth_prefix,
                truth_suffix=truth_suffix,
                explicit_override=phi_true_col,
            )
            pol_true_name = _infer_truth_col_name(
                pol_phi_col,
                available_branches,
                truth_prefix=truth_prefix,
                truth_suffix=truth_suffix,
                explicit_override=pol_phi_true_col,
            )
            if helicity_col is not None:
                h_true_name = _infer_truth_col_name(
                    helicity_col,
                    available_branches,
                    truth_prefix=truth_prefix,
                    truth_suffix=truth_suffix,
                    explicit_override=helicity_true_col,
                )

            for rcol, tcol in (
                list(zip(dependent_cols, truth_dep_cols))
                + [
                    (cos_th_col, c_true_name),
                    (phi_col, p_true_name),
                    (pol_phi_col, pol_true_name),
                ]
                + ([(helicity_col, h_true_name)] if helicity_col is not None else [])
            ):
                if tcol is not None:
                    truth_branch_map[rcol] = tcol
                    if tcol not in branches:
                        branches.append(tcol)

        check_truth = load_truth_branches and (
            any(tc is not None for tc in truth_dep_cols)
            or c_true_name is not None
            or p_true_name is not None
            or pol_true_name is not None
        )

        dep_chunks, ang_chunks, w_chunks, sw_chunks = [], [], [], []
        tdep_chunks, tang_chunks = [], []
        max_diff_dep = 0.0
        max_diff_ang = 0.0

        for arrays in tree.iterate(
            branches, step_size=step_size, entry_stop=max_events, library="np"
        ):
            if mass_col is not None and mass_min is not None and mass_max is not None:
                m_arr = arrays[mass_col]
                vmask = (m_arr >= mass_min) & (m_arr <= mass_max)
                if not np.any(vmask):
                    continue
            else:
                vmask = slice(None)

            c_ch = np.clip(arrays[cos_th_col][vmask].astype(np.float32), -1.0, 1.0)
            p_ch = ((arrays[phi_col][vmask].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi
            pol_ch = ((arrays[pol_phi_col][vmask].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi
            alist = [c_ch, p_ch, pol_ch]
            if helicity_col is not None:
                h_ch = arrays[helicity_col][vmask].astype(np.float32)
                alist.append(h_ch)
            ang_ch = np.column_stack(alist).astype(np.float32)
            dep_ch = np.column_stack(
                [arrays[col][vmask].astype(np.float32) for col in dependent_cols]
            ).astype(np.float32)

            ang_chunks.append(ang_ch)
            dep_chunks.append(dep_ch)

            if has_weights:
                w_chunks.append(arrays[weight_col][vmask].astype(np.float32))
            if has_sweights:
                sw_chunks.append(arrays[sweight_col][vmask].astype(np.float32))

            if check_truth:
                td_ch = np.column_stack(
                    [
                        arrays[tcol if tcol is not None else col][vmask].astype(np.float32)
                        for col, tcol in zip(dependent_cols, truth_dep_cols)
                    ]
                ).astype(np.float32)
                tc_ch = (
                    np.clip(arrays[c_true_name][vmask].astype(np.float32), -1.0, 1.0)
                    if c_true_name is not None
                    else c_ch
                )
                tp_ch = (
                    ((arrays[p_true_name][vmask].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi
                    if p_true_name is not None
                    else p_ch
                )
                tpol_ch = (
                    ((arrays[pol_true_name][vmask].astype(np.float32) + np.pi) % (2.0 * np.pi)) - np.pi
                    if pol_true_name is not None
                    else pol_ch
                )
                talist = [tc_ch, tp_ch, tpol_ch]
                if helicity_col is not None:
                    th_ch = (
                        arrays[h_true_name][vmask].astype(np.float32)
                        if h_true_name is not None
                        else alist[3]
                    )
                    talist.append(th_ch)
                ta_ch = np.column_stack(talist).astype(np.float32)
                if len(td_ch) > 0:
                    max_diff_dep = max(max_diff_dep, float(np.max(np.abs(td_ch - dep_ch))))
                    max_diff_ang = max(max_diff_ang, float(np.max(np.abs(ta_ch - ang_ch))))
                tdep_chunks.append(td_ch)
                tang_chunks.append(ta_ch)

    if not ang_chunks:
        raise ValueError(
            f"Mass cut [{mass_min}, {mass_max}] completely emptied the dataset in {file_path}"
        )

    num_ang_cols = 4 if helicity_col is not None else 3
    num_dep_cols = len(dependent_cols)
    mp = (lambda name: os.path.join(mmap_dir, f"{mmap_tag}_{name}.mmap")) if mmap_dir else (lambda _: None)

    dependents = _concat_or_mmap(dep_chunks, (num_dep_cols,), mp("deps"))
    del dep_chunks
    angles = _concat_or_mmap(ang_chunks, (num_ang_cols,), mp("angles"))
    del ang_chunks

    # Zero-copy 1D column views eliminate 2.4 GB of duplicate arrays at 100M events!
    cos_th = angles[:, 0]
    phi = angles[:, 1]
    pol_phi = angles[:, 2]
    helicity = angles[:, 3] if helicity_col is not None else None

    has_any_truth = check_truth and ((max_diff_dep > 1e-7) or (max_diff_ang > 1e-7))
    if has_any_truth:
        true_dependents = _concat_or_mmap(tdep_chunks, (num_dep_cols,), mp("true_deps"))
        true_angles = _concat_or_mmap(tang_chunks, (num_ang_cols,), mp("true_angles"))
        true_cos_th = true_angles[:, 0]
        true_phi = true_angles[:, 1]
        true_pol_phi = true_angles[:, 2]
        true_helicity = true_angles[:, 3] if helicity_col is not None else None
    else:
        true_dependents = dependents
        true_angles = angles
        true_cos_th = cos_th
        true_phi = phi
        true_pol_phi = pol_phi
        true_helicity = helicity
    del tdep_chunks, tang_chunks

    n_retained = len(angles)
    if has_weights:
        raw_w = _concat_or_mmap(w_chunks, (), None)
        del w_chunks
        weights = sanitize_weights(raw_w, clip_percentile=clip_percentile)
    else:
        weights = np.ones(n_retained, dtype=np.float32)

    if has_sweights:
        raw_sw = _concat_or_mmap(sw_chunks, (), None)
        del sw_chunks
        var_weights = sanitize_weights(raw_sw, clip_percentile=clip_percentile)
    else:
        var_weights = weights

    w_stats = summarize_weights(weights, label=os.path.basename(file_path))
    if w_stats["w_sum"] <= 0.0:
        raise ValueError(
            f"Net sum of event weights in {file_path} must be strictly positive "
            f"(got sum(w) = {w_stats['w_sum']:.4f})."
        )

    return {
        "dependents": dependents,
        "angles": angles,
        "cos_th": cos_th,
        "phi": phi,
        "pol_phi": pol_phi,
        "helicity": helicity,
        "true_dependents": true_dependents,
        "true_angles": true_angles,
        "true_cos_th": true_cos_th,
        "true_phi": true_phi,
        "true_pol_phi": true_pol_phi,
        "true_helicity": true_helicity,
        "has_truth_branches": has_any_truth,
        "truth_branch_map": truth_branch_map,
        "weights": weights,
        "var_weights": var_weights,
        "has_custom_weights": bool(has_weights),
        "has_custom_sweights": bool(has_sweights),
        "weight_stats": w_stats,
    }
