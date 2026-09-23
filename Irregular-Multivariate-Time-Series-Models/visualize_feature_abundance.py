r"""
Visualize the most and least abundant OTU features from an evaluation directory.

For each selected feature, predictions are overlaid on the complete ground-truth
trajectory.  The first predicted step of every window (across train, val, and test)
is connected into one continuous line, coloured by split (green/orange/red) using
LineCollection segments.  The last test window additionally shows all pred_len steps.

Usage:
    python visualize_feature_abundance.py <eval_dir>

Example:
    python visualize_feature_abundance.py \
        storage/results/EastSound/CRU/CRU_EastSound_RelAbund_revin1/36_3/best_d_model256/iter0/eval_2026_0518_1546
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_eval_dir(eval_dir: str) -> str:
    """Return absolute path; try relative to script dir if not absolute."""
    if os.path.isabs(eval_dir):
        return eval_dir
    if os.path.isdir(eval_dir):
        return os.path.abspath(eval_dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, eval_dir)
    if os.path.isdir(candidate):
        return candidate
    return os.path.abspath(eval_dir)


def derive_output_stem(eval_dir: str) -> str:
    """
    Build a descriptive stem from the path structure:
    .../storage/results/{dataset}/{model}/{model_id}/{seq_pred}/{hyperparam}/{iter}/{eval_ts}/
    """
    remaining = os.path.normpath(eval_dir)
    segments = remaining.split(os.sep)
    try:
        idx = [s.lower() for s in segments].index("results")
        relevant = segments[idx + 1 :]
    except ValueError:
        relevant = segments[-8:]
    parts = [s for s in relevant if s]
    return "_".join(parts) + "_feature_abundance"


def _is_transposed_csv(csv_path: str) -> bool:
    """Return True if the CSV is transposed: dates as column headers, features as row index."""
    try:
        df = pd.read_csv(csv_path, index_col=0, nrows=0)
        if len(df.columns) > 0:
            pd.to_datetime(df.columns[0])
            return True
    except (ValueError, TypeError, Exception):
        pass
    return False


def load_feature_names(csv_path: str, n_features: int) -> list:
    """Load feature names from the dataset CSV."""
    try:
        if _is_transposed_csv(csv_path):
            df_idx = pd.read_csv(csv_path, usecols=[0], header=0)
            otu_cols = list(df_idx.iloc[:n_features, 0])
        else:
            df_header = pd.read_csv(csv_path, nrows=1)
            _NON_FEAT = {"collection_timestamp", "date", "TimepointDate",
                         "sample_name", "days_since_experiment_start", "Date"}
            # Keep only columns whose first value can be parsed as float, then limit
            otu_cols = []
            for c in df_header.columns:
                if c in _NON_FEAT or str(c).startswith('Unnamed'):
                    continue
                try:
                    float(df_header[c].iloc[0])
                    otu_cols.append(c)
                except (ValueError, TypeError):
                    pass
            otu_cols = otu_cols[:n_features]  # slice after filtering
        if len(otu_cols) == n_features:
            return [str(c) for c in otu_cols]
    except Exception as e:
        print(f"  [warn] Could not load feature names from CSV: {e}")
    return [str(i) for i in range(n_features)]


def _smooth_1d(values: np.ndarray, factor: int) -> np.ndarray:
    """Causal moving-average smooth along axis 0 (time).
    Matches smooth() in MC-prediction/load_data.py (scipy lfilter)."""
    from scipy.signal import lfilter
    if factor <= 1:
        return values
    b = [1.0 / factor] * factor
    return lfilter(b, [1], values.astype("float32")).astype("float32")


def _smooth_2d(arr: np.ndarray, factor: int) -> np.ndarray:
    """Apply _smooth_1d to every column of a (T, V) array."""
    if factor <= 1:
        return arr
    out = arr.copy().astype("float32")
    for col in range(out.shape[1]):
        out[:, col] = _smooth_1d(out[:, col], factor)
    return out


def _load_run_cfg(eval_dir: str) -> dict:
    """Load configs.yaml from the iter* folder (one level above eval_dir)."""
    import yaml
    configs_path = os.path.join(os.path.dirname(eval_dir), "configs.yaml")
    if os.path.isfile(configs_path):
        try:
            with open(configs_path) as fh:
                return yaml.safe_load(fh) or {}
        except Exception as e:
            print(f"  [warn] Could not parse configs.yaml: {e}")
    return {}


def _load_raw_gt(
    csv_path: str,
    n_features: int,
    smoothing_factor: int = 0,
) -> tuple[np.ndarray, list] | None:
    """
    Load the complete feature matrix from the raw dataset CSV, optionally smooth it,
    then simplex-project it.  Rows where all features are NaN are dropped to match
    each dataset class's preprocessing (e.g. SPOT dropna(how='all')).

    Returns (raw_gt, timestamps) where:
        raw_gt     — (T_valid, n_features) float32 array
        timestamps — list of datetime objects aligned with raw_gt rows, or [] if unavailable
    Returns None on failure.

    Row ordering matches the dataset class:
      • Main CSV has a timestamp column → sort by it, drop all-NaN rows.
      • Companion metadata.csv exists   → reindex by sorted metadata dates, drop all-NaN rows.
      • Transposed CSV (Limony-style)   → columns are dates; no row filtering needed.
    """
    _NON_FEATURE_COLS = {
        "collection_timestamp", "date", "TimepointDate",
        "sample_name", "days_since_experiment_start",
    }
    _TS_CANDIDATES = ["collection_timestamp", "date", "TimepointDate", "Date"]
    try:
        if _is_transposed_csv(csv_path):
            # Limony-style: features are rows, dates are columns — already time-ordered
            df = pd.read_csv(csv_path, index_col=0)
            raw = df.T.values[:, :n_features].astype(float)
            try:
                ts = sorted(pd.to_datetime(df.columns).tolist())
            except Exception:
                ts = []
        else:
            # Read without index_col so no feature column is silently consumed as the row index.
            # (e.g. EastSound has Alphaproteobacteria as column 0, not a date/index.)
            df = pd.read_csv(csv_path)

            # Sort rows chronologically and capture timestamps before dropping the date col
            row_dates = None
            _ts_col_main = next((c for c in _TS_CANDIDATES if c in df.columns), None)
            if _ts_col_main is not None:
                df[_ts_col_main] = pd.to_datetime(df[_ts_col_main])
                df = df.sort_values(_ts_col_main)
                row_dates = df[_ts_col_main].tolist()
                df = df.drop(columns=[_ts_col_main])
                print(f"  [info] _load_raw_gt: rows sorted by '{_ts_col_main}' in main CSV")
            else:
                # Check if the first column is unnamed and date-parseable (e.g. SPOT where
                # the date column has no header and appears as 'Unnamed: 0').
                _first_col = df.columns[0]
                if str(_first_col).startswith('Unnamed') or _first_col == '':
                    try:
                        _idx_dates = pd.to_datetime(df[_first_col])
                        df[_first_col] = _idx_dates
                        df = df.sort_values(_first_col)
                        row_dates = df[_first_col].tolist()
                        df = df.drop(columns=[_first_col])
                        print(f"  [info] _load_raw_gt: rows sorted by unnamed first column (dates)")
                    except Exception:
                        pass
            if row_dates is None:
                _meta_path = os.path.join(os.path.dirname(csv_path), "metadata.csv")
                if os.path.isfile(_meta_path):
                    _meta_hdr = pd.read_csv(_meta_path, index_col=0, nrows=0).columns.tolist()
                    _ts_col   = next((c for c in _TS_CANDIDATES if c in _meta_hdr), None)
                    if _ts_col is not None:
                        _meta = pd.read_csv(_meta_path, index_col=0, parse_dates=[_ts_col])
                        _meta = _meta.sort_values(_ts_col)
                        # If the first column of the abundance CSV is non-numeric (e.g. sample IDs),
                        # use it as the row index so reindex aligns with metadata.index correctly.
                        _first = df.columns[0]
                        if df[_first].dtype == object:
                            df = df.set_index(_first)
                        df = df.reindex(index=_meta.index)
                        row_dates = _meta[_ts_col].tolist()
                        print(f"  [info] _load_raw_gt: rows sorted by metadata.csv '{_ts_col}'")

            # Filter non-feature and non-numeric columns first, then limit to n_features
            parseable = []
            for c in df.columns:
                if c in _NON_FEATURE_COLS or str(c).startswith('Unnamed'):
                    continue
                try:
                    df[c].astype(float)
                    parseable.append(c)
                except (ValueError, TypeError):
                    pass
            feat_cols = parseable[:n_features]
            raw = df[feat_cols].values.astype(float)

            # Drop rows where all features are NaN — matches dataset dropna(how='all')
            valid_mask = ~np.all(~np.isfinite(raw), axis=1)
            if not valid_mask.all():
                n_dropped = (~valid_mask).sum()
                print(f"  [info] _load_raw_gt: dropping {n_dropped} all-NaN rows")
                raw = raw[valid_mask]
                if row_dates is not None:
                    row_dates = [d for d, keep in zip(row_dates, valid_mask) if keep]

            ts = row_dates if row_dates is not None else []

        # Replace remaining NaN with 0, then smooth and simplex-project
        raw = np.where(np.isfinite(raw), raw, 0.0)
        if smoothing_factor > 1:
            raw = _smooth_2d(raw, smoothing_factor)
        row_sums = raw.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        return (raw / row_sums).astype("float32"), ts
    except Exception as e:
        print(f"  [warn] Could not load raw ground truth: {e}")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize(eval_dir: str, smoothing_factor: int | None = None) -> None:
    """
    Generate the feature-abundance visualization PDF for a given eval_dir.
    Can be called programmatically (e.g. from exp_main.py) or via main().

    smoothing_factor: if provided, overrides the value in configs.yaml.
    """
    eval_dir = resolve_eval_dir(eval_dir)
    if not os.path.isdir(eval_dir):
        print(f"ERROR: eval_dir not found: {eval_dir}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load arrays
    # ------------------------------------------------------------------
    def load(name):
        path = os.path.join(eval_dir, name)
        if not os.path.exists(path):
            print(f"ERROR: {name} not found in {eval_dir}", file=sys.stderr)
            sys.exit(1)
        arr = np.load(path)
        print(f"  Loaded {name}: shape={arr.shape}, dtype={arr.dtype}")
        return arr

    def try_load(name):
        path = os.path.join(eval_dir, name)
        if not os.path.exists(path):
            return None
        arr = np.load(path)
        print(f"  Loaded {name}: shape={arr.shape}, dtype={arr.dtype}")
        return arr

    print("\n=== Loading data ===")
    input_x    = load("input_x.npy")          # (N_test, seq_len, V)
    input_y    = load("input_y.npy")          # (N_test, pred_len, V)
    pred_test  = load("output_pred.npy")      # (N_test, pred_len, V)

    input_x_mask = try_load("input_x_mask.npy")
    input_y_mask = try_load("input_y_mask.npy")

    # Train / val split predictions (saved when save_split_arrays=1)
    pred_train  = try_load("output_pred_train.npy")   # (N_train, pred_len, V) or None
    pred_val    = try_load("output_pred_val.npy")     # (N_val,   pred_len, V) or None
    ids_train   = try_load("input_sample_ID_train.npy")
    ids_val     = try_load("input_sample_ID_val.npy")
    mask_train  = try_load("input_x_mask_train.npy")  # saved by exp_main save_split_arrays
    mask_val    = try_load("input_x_mask_val.npy")

    n_samples, n_features = input_x.shape[0], input_x.shape[2]
    # seq_len / pred_len are resolved from configs.yaml below (after run_cfg loads).
    # Array shapes reflect padded patch dims for patch-based collates, not config values.

    # Test sample IDs
    sample_id_arr = try_load("input_sample_ID.npy")
    sample_ids = sample_id_arr.astype(int).tolist() if sample_id_arr is not None else list(range(n_samples))

    # Fall back to sequential IDs for splits without saved IDs
    if pred_train is not None and ids_train is None:
        ids_train = np.arange(len(pred_train))
    if pred_val is not None and ids_val is None:
        ids_val = np.arange(len(pred_val))

    # ------------------------------------------------------------------
    # Actual window length per test sample (from mask)
    #
    # For patch-based collate functions (e.g. collate_fn_patch / tPatchGNN),
    # the saved mask interleaves real observations with per-patch padding:
    # each patch block contains its observations first, then zeros.  The last
    # non-zero row is therefore further right than the actual observation count.
    # Summing all non-zero rows gives the true count for both dense and patched
    # layouts and maps sid + actual_obs to the correct first-prediction row.
    # ------------------------------------------------------------------
    if input_x_mask is not None:
        row_has_obs = (input_x_mask.max(axis=-1) > 0)   # (N_test, padded_seq_len)
        n_wins_test = [int(row_has_obs[s].sum()) if row_has_obs[s].any() else seq_len
                       for s in range(n_samples)]
    else:
        n_wins_test = [seq_len] * n_samples

    # For train/val, derive actual observation count from mask when available
    # (same row_has_obs.sum() approach as test).  Falls back to seq_len when
    # input_x_mask_{train,val}.npy are absent (older runs without save_split_arrays).
    def _n_wins_from_mask(mask, n_split):
        if mask is not None:
            rho = mask.max(axis=-1) > 0
            return [int(rho[s].sum()) if rho[s].any() else seq_len for s in range(n_split)]
        return [seq_len] * n_split

    n_wins_train = _n_wins_from_mask(mask_train, len(pred_train) if pred_train is not None else 0)
    n_wins_val   = _n_wins_from_mask(mask_val,   len(pred_val)   if pred_val   is not None else 0)

    # ------------------------------------------------------------------
    # Run config + feature names + timestamps
    # ------------------------------------------------------------------
    run_cfg      = _load_run_cfg(eval_dir)

    # True seq_len / pred_len from configs (array dims are padded for patch-based collates:
    # input_x.shape[1] = n_patch × patch_len_max_irr, not seq_len).
    seq_len  = int(run_cfg.get('seq_len',  input_x.shape[1]))
    pred_len = int(run_cfg.get('pred_len', input_y.shape[1]))
    dataset_name = run_cfg.get("dataset_name", "")
    # CLI / caller override takes priority over configs.yaml
    if smoothing_factor is None:
        smoothing_factor = int(run_cfg.get("smoothing_factor", 0))
    else:
        smoothing_factor = int(smoothing_factor)
        print(f"  [info] smoothing_factor overridden to {smoothing_factor}")
    _csv_root    = run_cfg.get("dataset_root_path", "")
    _csv_name    = run_cfg.get("dataset_file_name", "")
    csv_path     = os.path.join(_csv_root, _csv_name) if _csv_root and _csv_name else None
    if csv_path and not os.path.isfile(csv_path):
        csv_path = None
    # Fallback: for MC_Microbiome the dataset class hardcodes abundances.csv in dataset_root_path
    if csv_path is None and _csv_root and dataset_name == "MC_Microbiome":
        _fallback = os.path.join(_csv_root, "abundances.csv")
        if os.path.isfile(_fallback):
            csv_path = _fallback
            print(f"  [info] dataset_file_name not set; falling back to {csv_path}")

    timestamps = None
    if csv_path:
        print(f"  Feature names CSV: {csv_path}")
        feature_names = load_feature_names(csv_path, n_features)
        try:
            if _is_transposed_csv(csv_path):
                _df_t = pd.read_csv(csv_path, index_col=0, nrows=0)
                timestamps = sorted(pd.to_datetime(_df_t.columns).tolist())
                print(f"  Timestamps: {len(timestamps)} timepoints, "
                      f"{timestamps[0].date()} … {timestamps[-1].date()}")
            else:
                _ts_candidates = ["collection_timestamp", "date", "TimepointDate", "Date"]
                _header = pd.read_csv(csv_path, nrows=0).columns.tolist()
                _ts_col = next((c for c in _ts_candidates if c in _header), None)
                # Fallback: look for a companion metadata.csv in the same directory
                if _ts_col is None:
                    _meta_path = os.path.join(os.path.dirname(csv_path), "metadata.csv")
                    if os.path.isfile(_meta_path):
                        _meta_header = pd.read_csv(_meta_path, index_col=0, nrows=0).columns.tolist()
                        _meta_ts_col = next((c for c in _ts_candidates if c in _meta_header), None)
                        if _meta_ts_col is not None:
                            _meta_df = pd.read_csv(_meta_path, index_col=0, parse_dates=[_meta_ts_col])
                            _meta_df = _meta_df.sort_values(_meta_ts_col)
                            timestamps = _meta_df[_meta_ts_col].dropna().tolist()
                            print(f"  Timestamps: {len(timestamps)} rows from metadata.csv '{_meta_ts_col}', "
                                  f"{timestamps[0].date()} … {timestamps[-1].date()}")
                if _ts_col is not None:
                    ts_col = pd.read_csv(csv_path, usecols=[_ts_col])
                    timestamps = sorted(pd.to_datetime(ts_col[_ts_col]).tolist())
                    print(f"  Timestamps: {len(timestamps)} rows from '{_ts_col}', "
                          f"{timestamps[0].date()} … {timestamps[-1].date()}")
                elif timestamps is None:
                    raise ValueError(f"No timestamp column found; tried {_ts_candidates}")
        except Exception as e:
            print(f"  [warn] Could not load timestamps: {e}")
    else:
        print("  [warn] Dataset CSV not found; using numeric feature indices.")
        feature_names = [str(i) for i in range(n_features)]

    # ------------------------------------------------------------------
    # Full ground truth from raw CSV (simplex-projected)
    # Falls back to test-window reconstruction when CSV not available.
    # ------------------------------------------------------------------
    raw_gt = None
    if csv_path:
        _gt_result = _load_raw_gt(csv_path, n_features, smoothing_factor)
        if _gt_result is not None:
            raw_gt, _gt_timestamps = _gt_result
            smooth_tag = f" (smoothed, factor={smoothing_factor})" if smoothing_factor > 1 else ""
            print(f"  Raw ground truth: shape={raw_gt.shape}{smooth_tag}")
            # Use timestamps aligned with the filtered (non-NaN) rows
            if _gt_timestamps:
                timestamps = _gt_timestamps
                print(f"  Timestamps aligned to {len(timestamps)} non-NaN rows: "
                      f"{timestamps[0].date() if hasattr(timestamps[0], 'date') else timestamps[0]} "
                      f"… {timestamps[-1].date() if hasattr(timestamps[-1], 'date') else timestamps[-1]}")

    # ------------------------------------------------------------------
    # Identify most/least abundant features (use raw_gt if available)
    # ------------------------------------------------------------------
    print("\n=== Identifying features ===")
    if raw_gt is not None:
        feature_means = raw_gt.mean(axis=0)
        feature_vars  = raw_gt.var(axis=0)
    else:
        feature_means = input_x.mean(axis=(0, 1))
        feature_vars  = input_x.var(axis=(0, 1))

    most_idx  = int(np.argmax(feature_means))
    var_order = np.argsort(feature_vars)[::-1]
    variance_idx = int(var_order[0]) if int(var_order[0]) != most_idx else int(var_order[1])

    most_name     = feature_names[most_idx]
    variance_name = feature_names[variance_idx]

    print(f"  Most     abundant — OTU: {most_name:>12s}  index: {most_idx:3d}  mean: {feature_means[most_idx]:.6f}")
    print(f"  Highest variance  — OTU: {variance_name:>12s}  index: {variance_idx:3d}  var:  {feature_vars[variance_idx]:.6f}")

    # ------------------------------------------------------------------
    # Build output name and paths
    # ------------------------------------------------------------------
    output_stem = derive_output_stem(eval_dir)
    out_pdf = os.path.join(eval_dir, output_stem + ".pdf")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    print("\n=== Creating figure ===")

    OBS_COLOR   = "#1f77b4"   # blue   — ground truth
    TRAIN_COLOR = "#2ca02c"   # green  — train predictions
    VAL_COLOR   = "#ff7f0e"   # orange — val predictions
    TEST_COLOR  = "#d62728"   # red    — test predictions

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    feature_pairs = [
        (most_idx,     most_name,     feature_means[most_idx],     "Most Abundant",   "mean relative abundance"),
        (variance_idx, variance_name, feature_vars[variance_idx],  "Highest Variance","variance"),
    ]

    def to_x(idx_list):
        """Map row indices to actual dates when timestamps are available."""
        if timestamps is not None:
            n_ts = len(timestamps)
            result = []
            for i in idx_list:
                lo = int(i)
                frac = float(i) - lo
                if lo >= n_ts:
                    dt_last = timestamps[n_ts - 1]
                    interval = (timestamps[n_ts - 1] - timestamps[n_ts - 2]) if n_ts >= 2 else __import__("datetime").timedelta(days=1)
                    result.append(dt_last + interval * (lo - (n_ts - 1) + frac))
                elif frac == 0.0:
                    result.append(timestamps[lo])
                else:
                    hi = lo + 1
                    if hi < n_ts:
                        dt_lo, dt_hi = timestamps[lo], timestamps[hi]
                        result.append(dt_lo + (dt_hi - dt_lo) * frac)
                    else:
                        result.append(timestamps[lo])
            return result
        return list(idx_list)

    for ax, (feat_idx, feat_name, feat_stat, label, stat_label) in zip(axes, feature_pairs):

        # --------------------------------------------------------------
        # Ground truth: full trajectory from raw CSV (preferred) or
        # first-sample-wins reconstruction from test input_x / input_y.
        # --------------------------------------------------------------
        if raw_gt is not None:
            gt_row_idx = list(range(len(raw_gt)))
            gt_vals    = raw_gt[:, feat_idx]
            valid      = np.isfinite(gt_vals)
            gt_row_idx = [gt_row_idx[i] for i in range(len(gt_row_idx)) if valid[i]]
            gt_vals    = gt_vals[valid]
        else:
            all_by_time     = {}
            all_obs_by_time = {}
            for s in range(n_samples):
                sid  = sample_ids[s]
                n_in = n_wins_test[s]
                for j in range(n_in):
                    t = sid + j
                    if t not in all_by_time:
                        all_by_time[t] = abs(float(input_x[s, j, feat_idx]))
                        all_obs_by_time[t] = (
                            input_x_mask[s, j, feat_idx] == 1
                            if input_x_mask is not None else True
                        )
                for j in range(pred_len):
                    t = sid + n_in + j
                    if t not in all_by_time:
                        all_by_time[t] = abs(float(input_y[s, j, feat_idx]))
                        all_obs_by_time[t] = True
                    elif not all_obs_by_time.get(t, True):
                        all_by_time[t] = abs(float(input_y[s, j, feat_idx]))
                        all_obs_by_time[t] = True
            gt_row_idx = sorted(t for t in all_by_time if all_obs_by_time.get(t, True))
            gt_vals    = np.array([all_by_time[t] for t in gt_row_idx])

        ax.plot(
            to_x(gt_row_idx), gt_vals,
            color=OBS_COLOR, linewidth=1.5, alpha=0.9,
            marker="o", markersize=3, markeredgewidth=0, zorder=2,
        )

        # --------------------------------------------------------------
        # Predictions:
        #   • Collect the first predicted step from every window across
        #     all splits (train / val / test except the last test window),
        #     sort globally by time, and draw as one continuous line
        #     coloured by split using LineCollection segments.
        #   • For the last test window only, plot all pred_len steps.
        # --------------------------------------------------------------
        from matplotlib.collections import LineCollection

        splits = [
            (pred_train, ids_train, n_wins_train, TRAIN_COLOR, "Train"),
            (pred_val,   ids_val,   n_wins_val,   VAL_COLOR,   "Val"),
            (pred_test,  np.array(sample_ids), n_wins_test, TEST_COLOR, "Test"),
        ]

        # Gather all first-step prediction points (time, value, color)
        all_first_pts = []
        last_test_pred = None
        for split_pred, split_ids, split_nwins, color, split_name in splits:
            if split_pred is None or split_ids is None:
                continue
            n_windows = len(split_ids)
            is_test   = split_name == "Test"
            n_first   = n_windows
            for s in range(n_first):
                sid  = int(split_ids[s])
                n_in = split_nwins[s]
                all_first_pts.append((sid + n_in, float(split_pred[s, 0, feat_idx]), color))
            if is_test and n_windows > 0:
                s    = n_windows - 1
                sid  = int(split_ids[s])
                n_in = split_nwins[s]
                last_test_pred = (sid, n_in, split_pred[s, :, feat_idx])

        # Sort all collected points by time index
        all_first_pts.sort(key=lambda p: p[0])

        # Deduplicate: multiple windows can share the same first-prediction row
        # (e.g. when a data gap causes consecutive windows to all predict at the
        # same observation).  Average the predicted values so only one dot appears.
        if all_first_pts:
            from collections import defaultdict
            _grp: dict = defaultdict(list)
            _col: dict = {}
            for t, val, col in all_first_pts:
                _grp[(t, col)].append(val)
                _col[(t, col)] = col
            all_first_pts = sorted(
                [(t, float(np.mean(vals)), col)
                 for (t, col), vals in _grp.items()],
                key=lambda p: p[0],
            )

        # Apply smoothing to assembled prediction trajectory (preserves split colours)
        if all_first_pts and smoothing_factor > 1:
            _ys = _smooth_1d(np.array([p[1] for p in all_first_pts]), smoothing_factor)
            all_first_pts = [(p[0], float(_ys[i]), p[2]) for i, p in enumerate(all_first_pts)]

        if last_test_pred is not None and smoothing_factor > 1:
            sid, n_in, last_vals = last_test_pred
            last_test_pred = (sid, n_in, _smooth_1d(last_vals, smoothing_factor))

        if all_first_pts:
            xs_all = to_x([p[0] for p in all_first_pts])
            ys_all = [p[1] for p in all_first_pts]
            colors_all = [p[2] for p in all_first_pts]

            # Build segments between consecutive points, coloured by the
            # earlier point's split colour.
            # LineCollection needs numeric x-values; convert Timestamps if needed.
            xs_num = mdates.date2num(xs_all) if hasattr(xs_all[0], 'year') else xs_all
            segments = [
                [(xs_num[i], ys_all[i]), (xs_num[i + 1], ys_all[i + 1])]
                for i in range(len(xs_num) - 1)
            ]
            if segments:
                lc = LineCollection(
                    segments,
                    colors=colors_all[:-1],
                    linewidths=1.0,
                    alpha=0.6,
                    zorder=3,
                )
                ax.add_collection(lc)
            # Draw the point markers so isolated windows are still visible
            ax.scatter(
                xs_all, ys_all,
                c=colors_all, s=6, zorder=3, linewidths=0,
            )

        # Full pred_len forecast for the last test window
        # Limit to real (non-padded) steps using input_y_mask if available.
        if last_test_pred is not None:
            sid, n_in, last_vals = last_test_pred
            s_last = n_samples - 1
            if input_y_mask is not None:
                y_row_has_obs = input_y_mask[s_last].max(axis=-1) > 0  # (padded_pred_len,)
                n_real_pred = int(y_row_has_obs.sum())
            else:
                n_real_pred = pred_len
            times = [sid + n_in + j for j in range(n_real_pred)]
            ax.plot(
                to_x(times), last_vals[:n_real_pred],
                color=TEST_COLOR, linewidth=1.2, alpha=0.85, zorder=4,
            )

        # Forecast zone shading: from the first test prediction through the last.
        sid0      = sample_ids[0]
        sid_last  = sample_ids[-1]
        n_in_0    = n_wins_test[0]
        n_in_last = n_wins_test[-1]
        fc_start = to_x([sid0 + n_in_0])[0]
        # Use n_real_pred (actual unpadded targets) for the zone end if available
        _n_real = n_real_pred if last_test_pred is not None else pred_len
        fc_end   = to_x([sid_last + n_in_last + _n_real - 1])[0]
        ax.axvspan(fc_start, fc_end, color="gray", alpha=0.08)
        ax.text(0.78, 0.97, "← Forecast zone →",
                transform=ax.transAxes, fontsize=8, color="gray",
                ha="center", va="top")

        ax.set_title(
            f"{label} OTU: {feat_name}  ({stat_label} = {feat_stat:.6f})",
            fontsize=11, fontweight="bold",
        )
        ax.set_ylabel("Relative Abundance", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[-1].set_xlabel("Date" if timestamps is not None else "Row Index", fontsize=10)

    if timestamps is not None:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
        axes[-1].xaxis.set_major_locator(locator)
        # ConciseDateFormatter auto-selects year / month / day labels based on span,
        # avoiding the "%b %d" problem where all year-boundary ticks show "Jan 01"
        # with no year information on multi-year datasets (e.g. SPOT 2005-2018).
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.autofmt_xdate(rotation=30, ha="right")

    # Legend
    legend_handles = [
        mlines.Line2D([], [], color=OBS_COLOR,   linewidth=1.5,
                      marker="o", markersize=4, label="Ground truth"),
    ]
    for color, label, arr in [
        (TRAIN_COLOR, "Train pred", pred_train),
        (VAL_COLOR,   "Val pred",   pred_val),
        (TEST_COLOR,  "Test pred",  pred_test),
    ]:
        if arr is not None:
            legend_handles.append(
                mlines.Line2D([], [], color=color, linewidth=1.5, alpha=0.7, label=label)
            )
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.7)

    n_train_str  = f"train={len(pred_train)}, " if pred_train is not None else ""
    n_val_str    = f"val={len(pred_val)}, "     if pred_val   is not None else ""
    title_ds     = f" — {dataset_name}" if dataset_name else ""
    smooth_str   = f"  |  smooth={smoothing_factor}" if smoothing_factor > 1 else ""
    fig.suptitle(
        f"Feature Abundance Visualization{title_ds}\n"
        f"{n_train_str}{n_val_str}test={n_samples} windows  |  "
        f"seq_len={seq_len}, pred_len={pred_len}{smooth_str}",
        fontsize=12, y=1.01,
    )

    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Saved: {out_pdf}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize most/least abundant features across all rolling window predictions."
    )
    parser.add_argument(
        "eval_dir",
        help=(
            "Path to the evaluation output directory containing "
            "input_x.npy, input_y.npy, output_pred.npy"
        ),
    )
    parser.add_argument(
        "--smoothing_factor", type=int, default=None,
        help="Override the smoothing_factor from configs.yaml. "
             "Causal moving-average window applied to both ground truth and predictions. "
             "0 or 1 = no smoothing.",
    )
    args = parser.parse_args()
    visualize(args.eval_dir, smoothing_factor=args.smoothing_factor)


if __name__ == "__main__":
    main()
