r"""
Visualize the most abundant and highest-variance OTU features from a TSLib
evaluation directory (iter{N}/).

For each selected feature, predictions are overlaid on the complete ground-truth
trajectory.  The first predicted step of every window (across train, val, and test)
is connected into one continuous line, coloured by split (green/orange/red) using
LineCollection segments.  The last test window additionally shows all pred_len steps.

TSLib result directory layout:
    {storage}/{base_setting}/iter{N}/
        pred.npy          — (N_test, pred_len, V) test predictions
        true.npy          — (N_test, pred_len, V) test ground-truth targets
        input.npy         — (N_test, seq_len,  V) test input windows
        pred_train.npy    — (N_train, pred_len, V) train predictions (if save_split_arrays=1)
        pred_val.npy      — (N_val,   pred_len, V) val   predictions (if save_split_arrays=1)
        metrics.json      — evaluation metrics

Usage:
    python visualize_feature_abundance.py <iter_dir> [--csv_path PATH]

Example:
    python visualize_feature_abundance.py \
        storage/long_term_forecast_DLinear_EastSound_NaN_36_3.../iter0 \
        --csv_path $DATA_ROOT/Metagenomics_Sci_Data/mts_preprocessed.csv
"""

import argparse
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))


# ---------------------------------------------------------------------------
# Dataset CSV map: data-flag prefix → (root_path, csv_file)
# Mirrors DATASET_DIRS in scripts/microbiome/generate_scripts.py.
# ---------------------------------------------------------------------------

BASE_DATA = _DATA_ROOT

DATASET_CSV_MAP = {
    "EastSound": (
        f"{BASE_DATA}/Metagenomics_Sci_Data",
        "mts_preprocessed.csv",
    ),
    # Limony taxonomic levels
    "Kingdom_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Kingdom_table_standard.csv",
    ),
    "Phylum_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Phylum_table_standard.csv",
    ),
    "Class_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Class_table_standard.csv",
    ),
    "Order_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Order_table_standard.csv",
    ),
    "Family_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Family_Lineage_table_standard.csv",
    ),
    "Genus_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Genus_Clade_table_standard.csv",
    ),
    "Species_Limony": (
        f"{BASE_DATA}/limony/mts_preprocessed",
        "Species_Tribe_table_standard.csv",
    ),
    # SPOT
    "Eukaryotic18S": (
        f"{BASE_DATA}/SPOT/mts_preprocessed",
        "Eukaryotic18S.csv",
    ),
    "FreelivingProkaryotic16S": (
        f"{BASE_DATA}/SPOT/mts_preprocessed",
        "FreelivingProkaryotic16S.csv",
    ),
    "ParticleAssociatedProkaryotic16S": (
        f"{BASE_DATA}/SPOT/mts_preprocessed",
        "ParticleAssociatedProkaryotic16S.csv",
    ),
    "PhytoplanktonChloroplast16S": (
        f"{BASE_DATA}/SPOT/mts_preprocessed",
        "PhytoplanktonChloroplast16S.csv",
    ),
    # MovingQiita Tongue
    "F4_Tongue": (
        f"{BASE_DATA}/moving_qiita/split_by_host_site_relative_abundance/padded",
        "F4_Tongue_otu_table_padded.csv",
    ),
    "M3_Tongue": (
        f"{BASE_DATA}/moving_qiita/split_by_host_site_relative_abundance/padded",
        "M3_Tongue_otu_table_padded.csv",
    ),
    # Chrismas (Christmas et al. 2023) — taxonomic levels
    "Chrismas_Genus": (
        f"{BASE_DATA}/chrismas_et_al_2023/mts_preprocessed",
        "Genus_table.csv",
    ),
    "Chrismas_Species": (
        f"{BASE_DATA}/chrismas_et_al_2023/mts_preprocessed",
        "Species_table.csv",
    ),
    # MC_Microbiome
    "MC_Microbiome": (
        os.path.join(_BENCHMARK_ROOT, "MC-prediction/results/data_reformatted"),
        "mts_preprocessed.csv",
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_iter_dir(iter_dir: str) -> str:
    """Return absolute path; try relative to script dir if not absolute."""
    if os.path.isabs(iter_dir):
        return iter_dir
    if os.path.isdir(iter_dir):
        return os.path.abspath(iter_dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, iter_dir)
    if os.path.isdir(candidate):
        return candidate
    return os.path.abspath(iter_dir)


def derive_output_stem(iter_dir: str) -> str:
    """
    Build a descriptive stem from the TSLib path structure:
    {storage}/{base_setting}/iter{N}/
    """
    parts = os.path.normpath(iter_dir).split(os.sep)
    # Use the last 2 meaningful segments: base_setting + iter_dir_name
    relevant = [p for p in parts[-3:] if p]
    return "_".join(relevant) + "_feature_abundance"


def _parse_run_cfg(eval_dir: str) -> dict:
    """
    Parse seq_len, pred_len, and data flag from the base_setting directory.
    base_setting format: {task}_{model_id}_{model}_{data}_ft{feat}_sl{S}_ll{L}_pl{P}_...

    Works for both old layout ({base_setting}/iter{N}/) and new layout
    ({base_setting}/iter{N}/eval_{flags}_{ts}/) by walking up the tree until a
    directory matching the base_setting pattern is found.
    """
    cfg = {}
    # Keep the full path so auto-discovery can fall back to scanning path
    # components for a known dataset key (new storage layout below).
    cfg['iter_path'] = os.path.normpath(eval_dir)
    # Walk up from eval_dir until we find a dir whose name encodes _sl{N}_ and _pl{N}_
    current = os.path.dirname(os.path.normpath(eval_dir))
    base_setting = None
    for _ in range(5):
        name = os.path.basename(current)
        if re.search(r'_sl\d+_', name) and re.search(r'_pl\d+_', name):
            base_setting = name
            break
        current = os.path.dirname(current)
    if base_setting is None:
        # New nested layout (run.py build_setting):
        #   storage/{data}/{model_id}/{seq_len}_{pred_len}/{timestamp}/iter{N}[/eval_...]
        # There is no _sl/_pl token; recover seq/pred from the {S}_{P} component
        # and use {model_id} as the base_setting for titles.
        parts = cfg['iter_path'].split(os.sep)
        for i, p in enumerate(parts):
            m = re.fullmatch(r'(\d+)_(\d+)', p)
            if m and i >= 1:
                cfg['seq_len'] = int(m.group(1))
                cfg['pred_len'] = int(m.group(2))
                cfg['base_setting'] = parts[i - 1]
                break
        return cfg
    m_sl = re.search(r'_sl(\d+)_', base_setting)
    m_pl = re.search(r'_pl(\d+)_', base_setting)
    if m_sl:
        cfg['seq_len'] = int(m_sl.group(1))
    if m_pl:
        cfg['pred_len'] = int(m_pl.group(1))
    # data flag is between the third underscore-separated token and _ft{X}_sl
    m_data = re.search(r'^[^_]+_[^_]+_[^_]+_(.+)_ft[A-Z]_sl', base_setting)
    if m_data:
        cfg['data_flag'] = m_data.group(1)
    cfg['base_setting'] = base_setting
    return cfg


def _auto_csv_path(run_cfg: dict) -> str | None:
    """
    Try to auto-discover the dataset CSV path from DATASET_CSV_MAP
    using the data flag embedded in the base_setting.
    """
    data_flag = run_cfg.get('data_flag', '')
    # Strip trailing _NaN or _Masked suffix to get the short_id
    short_id = re.sub(r'_(NaN|Masked)$', '', data_flag)
    entry = DATASET_CSV_MAP.get(short_id)
    if entry is None:
        # Try prefix match (e.g. data_flag may include normalization suffix)
        for key in DATASET_CSV_MAP:
            if short_id.startswith(key) or key in short_id:
                entry = DATASET_CSV_MAP[key]
                break
    if entry is None:
        # New storage layout has no data_flag; scan the output path components
        # for a known dataset key (longest match wins to avoid e.g. matching a
        # substring key inside a longer one).
        path = run_cfg.get('iter_path', '')
        if path:
            matches = [k for k in DATASET_CSV_MAP if k in path]
            if matches:
                entry = DATASET_CSV_MAP[max(matches, key=len)]
    if entry:
        root, fname = entry
        candidate = os.path.join(root, fname)
        if os.path.isfile(candidate):
            return candidate
    return None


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
            otu_cols = []
            for c in df_header.columns:
                if c in _NON_FEAT or str(c).startswith('Unnamed'):
                    continue
                try:
                    float(df_header[c].iloc[0])
                    otu_cols.append(c)
                except (ValueError, TypeError):
                    pass
            otu_cols = otu_cols[:n_features]
        if len(otu_cols) == n_features:
            return [str(c) for c in otu_cols]
    except Exception as e:
        print(f"  [warn] Could not load feature names from CSV: {e}")
    return [str(i) for i in range(n_features)]


def _smooth_1d(values: np.ndarray, factor: int) -> np.ndarray:
    """Causal moving-average smooth along axis 0 (time)."""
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


def _load_raw_gt(
    csv_path: str,
    n_features: int,
    smoothing_factor: int = 0,
) -> tuple[np.ndarray, list] | None:
    """
    Load the complete feature matrix from the raw dataset CSV, optionally smooth it,
    then simplex-project it.

    Unlike the PyOmniTS version, all-NaN rows are NOT dropped.  TSLib border1 offsets
    index into the original unfiltered dataset, so raw_gt must be full-length
    (T_orig rows) for row indices in to_x() to align with prediction positions.
    Originally-missing cells are restored to NaN after normalization so the plotter
    can skip them via np.isfinite().

    Returns (raw_gt, timestamps) where:
        raw_gt     — (T_orig, n_features) float32; NaN where data was originally missing
        timestamps — list of T_orig datetimes (one per original row), or []
    Returns None on failure.
    """
    _NON_FEATURE_COLS = {
        "collection_timestamp", "date", "TimepointDate",
        "sample_name", "days_since_experiment_start",
    }
    _TS_CANDIDATES = ["collection_timestamp", "date", "TimepointDate", "Date"]
    try:
        if _is_transposed_csv(csv_path):
            df = pd.read_csv(csv_path, index_col=0)
            raw = df.T.values[:, :n_features].astype(float)
            try:
                ts = sorted(pd.to_datetime(df.columns).tolist())
            except Exception:
                ts = []
        else:
            df = pd.read_csv(csv_path)

            row_dates = None
            _ts_col_main = next((c for c in _TS_CANDIDATES if c in df.columns), None)
            if _ts_col_main is not None:
                df[_ts_col_main] = pd.to_datetime(df[_ts_col_main])
                df = df.sort_values(_ts_col_main)
                row_dates = df[_ts_col_main].tolist()
                df = df.drop(columns=[_ts_col_main])
                print(f"  [info] _load_raw_gt: rows sorted by '{_ts_col_main}' in main CSV")
            else:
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
                        _first = df.columns[0]
                        if df[_first].dtype == object:
                            df = df.set_index(_first)
                        df = df.reindex(index=_meta.index)
                        row_dates = _meta[_ts_col].tolist()
                        print(f"  [info] _load_raw_gt: rows sorted by metadata.csv '{_ts_col}'")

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

            n_all_nan = np.all(~np.isfinite(raw), axis=1).sum()
            if n_all_nan:
                print(f"  [info] _load_raw_gt: {n_all_nan} all-NaN rows kept (indices preserved for border1 alignment)")

            ts = row_dates if row_dates is not None else []

        # Remember which cells were originally missing before filling for normalization
        originally_nan = ~np.isfinite(raw)

        raw_filled = np.where(np.isfinite(raw), raw, 0.0)
        if smoothing_factor > 1:
            raw_filled = _smooth_2d(raw_filled, smoothing_factor)
        row_sums = raw_filled.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        raw_norm = (raw_filled / row_sums).astype("float32")

        # Restore NaN at originally-missing cells so np.isfinite() in the plotter
        # correctly skips them — only valid observations are shown
        raw_norm[originally_nan] = np.nan

        return raw_norm, ts
    except Exception as e:
        print(f"  [warn] Could not load raw ground truth: {e}")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize(iter_dir: str, csv_path: str | None = None,
              smoothing_factor: int | None = None) -> None:
    """
    Generate the feature-abundance visualization PDF for a given TSLib iter_dir.

    iter_dir:        path to {storage}/{base_setting}/iter{N}/
    csv_path:        optional override for the dataset CSV (auto-discovered otherwise)
    smoothing_factor: causal moving-average window (0 = no smoothing)
    """
    iter_dir = resolve_iter_dir(iter_dir)
    if not os.path.isdir(iter_dir):
        raise FileNotFoundError(f"iter_dir not found: {iter_dir}")

    # ------------------------------------------------------------------
    # Load arrays (TSLib naming: input.npy, pred.npy, true.npy)
    # ------------------------------------------------------------------
    def load(name, *fallbacks):
        for candidate in (name,) + fallbacks:
            path = os.path.join(iter_dir, candidate)
            if os.path.exists(path):
                arr = np.load(path)
                print(f"  Loaded {candidate}: shape={arr.shape}, dtype={arr.dtype}")
                return arr
        tried = ', '.join((name,) + fallbacks)
        raise FileNotFoundError(f"{tried} not found in {iter_dir}")

    def try_load(name):
        path = os.path.join(iter_dir, name)
        if not os.path.exists(path):
            return None
        arr = np.load(path)
        print(f"  Loaded {name}: shape={arr.shape}, dtype={arr.dtype}")
        return arr

    print("\n=== Loading data ===")
    input_x   = load("input.npy", "input_x.npy")          # compute_baselines: input.npy; exp: input_x.npy
    input_y   = load("true.npy", "input_y.npy")           # compute_baselines: true.npy;  exp: input_y.npy
    pred_test = load("pred.npy", "output_pred.npy")        # compute_baselines: pred.npy;  exp: output_pred.npy

    pred_train = try_load("pred_train.npy")
    if pred_train is None:
        pred_train = try_load("output_pred_train.npy")
    pred_val = try_load("pred_val.npy")
    if pred_val is None:
        pred_val = try_load("output_pred_val.npy")

    # Load split border1 offsets (saved alongside split arrays so predictions can be
    # placed at the correct absolute time position rather than all starting from 0).
    def load_border1(name, default=0):
        path = os.path.join(iter_dir, name)
        if os.path.exists(path):
            return int(np.load(path)[0])
        return default

    border1_train = load_border1("border1_train.npy", default=0)
    border1_val   = load_border1("border1_val.npy",   default=0)
    border1_test  = load_border1("border1_test.npy",  default=0)

    n_samples, n_features = input_x.shape[0], input_x.shape[2]

    # Sample IDs are the absolute starting positions of each input window in the full dataset.
    # For train: starts at border1_train=0, so ids are just [0, 1, ..., N_train-1].
    # For val/test: start at border1_val/border1_test, so ids are offset accordingly.
    sample_ids = [border1_test + i for i in range(n_samples)]
    ids_train  = border1_train + np.arange(len(pred_train)) if pred_train is not None else None
    ids_val    = border1_val   + np.arange(len(pred_val))   if pred_val   is not None else None

    # ------------------------------------------------------------------
    # Parse run config from path
    # ------------------------------------------------------------------
    run_cfg = _parse_run_cfg(iter_dir)
    seq_len  = int(run_cfg.get('seq_len',  input_x.shape[1]))
    pred_len = int(run_cfg.get('pred_len', input_y.shape[1]))

    if smoothing_factor is None:
        smoothing_factor = 0
    else:
        smoothing_factor = int(smoothing_factor)
        print(f"  [info] smoothing_factor = {smoothing_factor}")

    # ------------------------------------------------------------------
    # CSV path: explicit arg > auto-discovery > None
    # ------------------------------------------------------------------
    if csv_path is None:
        csv_path = _auto_csv_path(run_cfg)
        if csv_path:
            print(f"  [info] Auto-discovered CSV: {csv_path}")
    if csv_path and not os.path.isfile(csv_path):
        print(f"  [warn] CSV not found: {csv_path}")
        csv_path = None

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
            if _gt_timestamps:
                timestamps = _gt_timestamps
                n_valid_ts = sum(1 for t in timestamps if t is not None)
                print(f"  Timestamps: {len(timestamps)} rows total ({n_valid_ts} with valid dates), "
                      f"{timestamps[0].date() if hasattr(timestamps[0], 'date') else timestamps[0]} "
                      f"… {timestamps[-1].date() if hasattr(timestamps[-1], 'date') else timestamps[-1]}")

    # ------------------------------------------------------------------
    # Route B alignment: place predictions at their TRUE absolute grid rows.
    #
    # Under Route B (microbiome loaders) every split sets border1=0 and the real
    # window positions live in window_starts (observation-anchored, NaN rows
    # skipped), which are NOT contiguous and span the whole series.  Using
    # border1 + arange(N) would stack train/val/test all at the left edge and
    # misalign them with the raw ground-truth trajectory.  We recompute the
    # authoritative window positions (and per-step target rows) from the raw GT
    # via the same routine the loader uses, then match by window count.
    # ------------------------------------------------------------------
    rb_pidx = {'train': None, 'val': None, 'test': None}
    route_b = (border1_train == 0 and border1_val == 0 and border1_test == 0)
    if route_b and raw_gt is not None:
        try:
            from data_provider.micro_loader import compute_route_b_windows
            sl_rows = int(input_x.shape[1])
            pl_rows = int(input_y.shape[1])
            valid_idx = np.where(~np.isnan(raw_gt).any(axis=1))[0]
            _, _splits = compute_route_b_windows(valid_idx, len(raw_gt), sl_rows, pl_rows)
            counts_ok = (
                (pred_train is None or len(_splits['train']['window_starts']) == len(pred_train)) and
                (pred_val   is None or len(_splits['val']['window_starts'])   == len(pred_val))   and
                len(_splits['test']['window_starts']) == len(pred_test)
            )
            if counts_ok:
                ids_train = _splits['train']['window_starts'] if pred_train is not None else None
                ids_val   = _splits['val']['window_starts']   if pred_val   is not None else None
                sample_ids = list(_splits['test']['window_starts'])
                rb_pidx = {
                    'train': _splits['train']['pred_indices'] if pred_train is not None else None,
                    'val':   _splits['val']['pred_indices']   if pred_val   is not None else None,
                    'test':  _splits['test']['pred_indices'],
                }
                print(f"  [info] Route B alignment: recomputed window positions "
                      f"(test windows span grid rows "
                      f"{int(sample_ids[0])}..{int(sample_ids[-1])} of {len(raw_gt)})")
            else:
                print("  [warn] Route B window counts mismatch "
                      f"(recomputed train/val/test="
                      f"{len(_splits['train']['window_starts'])}/"
                      f"{len(_splits['val']['window_starts'])}/"
                      f"{len(_splits['test']['window_starts'])}); "
                      "keeping default positions.")
        except Exception as e:
            print(f"  [warn] Route B window recompute failed: {e}")

    # ------------------------------------------------------------------
    # Identify most abundant and highest-variance features
    # ------------------------------------------------------------------
    print("\n=== Identifying features ===")
    if raw_gt is not None:
        feature_means = np.nanmean(raw_gt, axis=0)
        feature_vars  = np.nanvar(raw_gt, axis=0)
    else:
        feature_means = np.nanmean(input_x, axis=(0, 1))
        feature_vars  = np.nanvar(input_x, axis=(0, 1))

    most_idx  = int(np.argmax(feature_means))
    var_order = np.argsort(feature_vars)[::-1]
    variance_idx = int(var_order[0]) if int(var_order[0]) != most_idx else int(var_order[1])

    most_name     = feature_names[most_idx]
    variance_name = feature_names[variance_idx]

    print(f"  Most     abundant — OTU: {most_name:>12s}  index: {most_idx:3d}  mean: {feature_means[most_idx]:.6f}")
    print(f"  Highest variance  — OTU: {variance_name:>12s}  index: {variance_idx:3d}  var:  {feature_vars[variance_idx]:.6f}")

    # ------------------------------------------------------------------
    # Build output path
    # ------------------------------------------------------------------
    output_stem = derive_output_stem(iter_dir)
    out_pdf = os.path.join(iter_dir, output_stem + ".pdf")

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
        (most_idx,     most_name,     feature_means[most_idx],    "Most Abundant",   "mean relative abundance"),
        (variance_idx, variance_name, feature_vars[variance_idx], "Highest Variance","variance"),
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

        # Ground truth: full trajectory from raw CSV or reconstructed from windows
        if raw_gt is not None:
            gt_row_idx = list(range(len(raw_gt)))
            gt_vals    = raw_gt[:, feat_idx]
            valid      = np.isfinite(gt_vals)
            gt_row_idx = [gt_row_idx[i] for i in range(len(gt_row_idx)) if valid[i]]
            gt_vals    = gt_vals[valid]
        else:
            # Fallback when no CSV is available.
            # TSLib forward-fills NaN positions, so input_x contains repeated values
            # at originally-missing timepoints.  Detect forward-filled positions by
            # scanning from the end of each window: a trailing run of identical values
            # is treated as forward-fill and excluded from the GT trajectory.
            # input_y (ground-truth targets) contains real observations and is always shown.
            all_by_time = {}
            for s in range(n_samples):
                sid  = sample_ids[s]
                col  = input_x[s, :, feat_idx]
                # Find how many positions from the end are forward-filled:
                # walk backward while consecutive values are equal (and nonzero to
                # avoid masking legitimate zero observations).
                n_valid = seq_len
                for j in range(seq_len - 1, 0, -1):
                    if col[j] == col[j - 1] and col[j] != 0.0:
                        n_valid = j
                    else:
                        break
                for j in range(n_valid):
                    t = sid + j
                    if t not in all_by_time:
                        all_by_time[t] = abs(float(col[j]))
                for j in range(pred_len):
                    t = sid + seq_len + j
                    if t not in all_by_time:
                        all_by_time[t] = abs(float(input_y[s, j, feat_idx]))
            gt_row_idx = sorted(all_by_time)
            gt_vals    = np.array([all_by_time[t] for t in gt_row_idx])

        ax.plot(
            to_x(gt_row_idx), gt_vals,
            color=OBS_COLOR, linewidth=1.5, alpha=0.9,
            marker="o", markersize=3, markeredgewidth=0, zorder=2,
        )

        # Predictions: first step from every window, coloured by split
        from matplotlib.collections import LineCollection

        splits = [
            (pred_train, ids_train, rb_pidx['train'], TRAIN_COLOR, "Train"),
            (pred_val,   ids_val,   rb_pidx['val'],   VAL_COLOR,   "Val"),
            (pred_test,  np.array(sample_ids), rb_pidx['test'], TEST_COLOR, "Test"),
        ]

        all_first_pts = []
        last_test_vals  = None
        last_test_times = None
        for split_pred, split_ids, split_pidx, color, split_name in splits:
            if split_pred is None or split_ids is None:
                continue
            n_windows = len(split_ids)
            is_test   = split_name == "Test"
            for s in range(n_windows):
                sid = int(split_ids[s])
                # First predicted step sits at its true target row when available
                # (Route B: first observed row after the input window), else at
                # the contiguous sid+seq_len position.
                x0 = int(split_pidx[s][0]) if split_pidx is not None else sid + seq_len
                all_first_pts.append((x0, float(split_pred[s, 0, feat_idx]), color))
            if is_test and n_windows > 0:
                s   = n_windows - 1
                sid = int(split_ids[s])
                last_test_vals = split_pred[s, :, feat_idx]
                if split_pidx is not None:
                    last_test_times = [int(x) for x in split_pidx[s][:pred_len]]
                else:
                    last_test_times = [sid + seq_len + j for j in range(pred_len)]

        all_first_pts.sort(key=lambda p: p[0])

        if all_first_pts:
            from collections import defaultdict
            _grp: dict = defaultdict(list)
            for t, val, col in all_first_pts:
                _grp[(t, col)].append(val)
            all_first_pts = sorted(
                [(t, float(np.mean(vals)), col)
                 for (t, col), vals in _grp.items()],
                key=lambda p: p[0],
            )

        if all_first_pts and smoothing_factor > 1:
            _ys = _smooth_1d(np.array([p[1] for p in all_first_pts]), smoothing_factor)
            all_first_pts = [(p[0], float(_ys[i]), p[2]) for i, p in enumerate(all_first_pts)]

        if last_test_vals is not None and smoothing_factor > 1:
            last_test_vals = _smooth_1d(last_test_vals, smoothing_factor)

        if all_first_pts:
            xs_all     = to_x([p[0] for p in all_first_pts])
            ys_all     = [p[1] for p in all_first_pts]
            colors_all = [p[2] for p in all_first_pts]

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
            ax.scatter(xs_all, ys_all, c=colors_all, s=6, zorder=3, linewidths=0)

        # Full pred_len forecast for the last test window
        if last_test_vals is not None:
            ax.plot(
                to_x(last_test_times), last_test_vals[:pred_len],
                color=TEST_COLOR, linewidth=1.2, alpha=0.85, zorder=4,
            )

        # Forecast zone shading: span from the first test target row to the last.
        if rb_pidx['test'] is not None and len(rb_pidx['test']) > 0:
            fc_start = to_x([int(rb_pidx['test'][0][0])])[0]
            fc_end   = to_x([int(rb_pidx['test'][-1][-1])])[0]
        else:
            sid0     = int(sample_ids[0])
            sid_last = int(sample_ids[-1])
            fc_start = to_x([sid0 + seq_len])[0]
            fc_end   = to_x([sid_last + seq_len + pred_len - 1])[0]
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
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.autofmt_xdate(rotation=30, ha="right")

    # Legend
    legend_handles = [
        mlines.Line2D([], [], color=OBS_COLOR, linewidth=1.5,
                      marker="o", markersize=4, label="Ground truth"),
    ]
    for color, lbl, arr in [
        (TRAIN_COLOR, "Train pred", pred_train),
        (VAL_COLOR,   "Val pred",   pred_val),
        (TEST_COLOR,  "Test pred",  pred_test),
    ]:
        if arr is not None:
            legend_handles.append(
                mlines.Line2D([], [], color=color, linewidth=1.5, alpha=0.7, label=lbl)
            )
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.7)

    n_train_str = f"train={len(pred_train)}, " if pred_train is not None else ""
    n_val_str   = f"val={len(pred_val)}, "     if pred_val   is not None else ""
    smooth_str  = f"  |  smooth={smoothing_factor}" if smoothing_factor > 1 else ""
    base_setting = run_cfg.get('base_setting', '')
    fig.suptitle(
        f"Feature Abundance Visualization\n"
        f"{n_train_str}{n_val_str}test={n_samples} windows  |  "
        f"seq_len={seq_len}, pred_len={pred_len}{smooth_str}\n"
        f"{base_setting}",
        fontsize=10, y=1.01,
    )

    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Saved: {out_pdf}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize most/highest-variance features across all rolling window predictions."
    )
    parser.add_argument(
        "iter_dir",
        help=(
            "Path to the TSLib iteration output directory containing "
            "input.npy, true.npy, pred.npy  "
            "(e.g. storage/{base_setting}/iter0/)"
        ),
    )
    parser.add_argument(
        "--csv_path", type=str, default=None,
        help="Path to the dataset CSV for feature names and raw ground truth. "
             "Auto-discovered from DATASET_CSV_MAP if omitted.",
    )
    parser.add_argument(
        "--smoothing_factor", type=int, default=None,
        help="Causal moving-average window applied to both ground truth and predictions. "
             "0 or 1 = no smoothing.",
    )
    args = parser.parse_args()
    visualize(args.iter_dir, csv_path=args.csv_path, smoothing_factor=args.smoothing_factor)


if __name__ == "__main__":
    main()
