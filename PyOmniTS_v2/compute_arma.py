"""
Compute per-variable (per-taxon) ARMA(p,q) baselines: one independent
univariate ARMA model is fit per taxon, so this scales to any number of taxa
and is applicable to every dataset. Data is loaded directly from the raw CSV
files using the same 80/10/10 split and forward-fill pipeline as the
Time-Series-Library reference, so results are directly comparable.

ARMA is the only classical baseline in the benchmark, labelled "ARMA"
everywhere (on disk and in analyze_results.py).

Output layout (compatible with analyze_results.py):

  storage/results/{top_dataset}/ARMA_{dataset_name}/{seq_pred}/
          p{p}_q{q}/
              iter0/
                  configs.yaml
                  eval_loss_bray_curtis_softmax0_simplexproj1_{ts}/
                      metric.json
                      input_x.npy
                      input_y.npy
                      output_pred.npy
                      input_y_mask.npy

After all (p,q) are written, best_p{p}_q{q}/ is created (lowest BrayCurtis)
and all individual p{p}_q{q}/ grid dirs are removed, leaving only the winner
for analyze_results.py to discover.

Usage:
    python compute_arma.py [--results-dir PATH] [--data-root-dir PATH]
                           [--datasets d1 d2 ...] [--p-max 2] [--q-max 2]
                           [--n-eval-steps 10]

Defaults:
    --results-dir    storage/results  (relative to this script)
    --data-root-dir  ../../Data       (relative to this script)
    --datasets       EastSound Limony SPOT moving_tongue Chrismas
    --p-max          2
    --q-max          2
    --n-eval-steps   10
"""

import argparse
import json
import shutil
import sys
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from utils.metrics import metric as compute_metrics
from utils.tools import simplex_project_np, simplex_project_observations_np

# Eval folder tag — must match _EVAL_TAG_RE in analyze_results.py so ARMA
# appears alongside neural models trained with BrayCurtis loss.
_EVAL_TAG = 'eval_loss_bray_curtis_softmax0_simplexproj1'


# ---------------------------------------------------------------------------
# Dataset configuration  (mirrors Time-Series-Library/_DATASET_CSV_MAP)
# ---------------------------------------------------------------------------

DatasetConfig = namedtuple(
    'DatasetConfig',
    ['csv_rel', 'n_skip', 'seq_len', 'pred_len', 'impute', 'min_obs_frac'],
)

# Keys are V2 dataset names; csv_rel is relative to --data-root-dir.
_DATASET_CSV_MAP: dict[str, DatasetConfig] = {
    # EastSound
    'EastSound_RelAbund': DatasetConfig(
        # hourly-padded grid: seq_len rows = seq_len hours (matches neural unit);
        # ~4-hourly obs on a 1h grid → ~25% observed, so min_obs_frac < 0.25.
        'Metagenomics_Sci_Data/mts_preprocessed.csv', 1, 36, 10, 'forward_fill', 0.1),
    'EastSound_RelAbund_4h': DatasetConfig(
        # Original 4-hourly padded grid (pre-2026-06 repad, kept as *_4h_backup).
        # Each row = 4 h, so a span-matched window uses seq_len/4 rows:
        # 3/6/9/12 rows = 12/24/36/48 h. Grid is ~97% observed (obs are 4-hourly),
        # so the 0.3 gate is comfortably passed.
        'Metagenomics_Sci_Data/mts_preprocessed_4h_backup.csv', 1, 9, 10, 'forward_fill', 0.3),

    # SPOT (4 communities)
    'SPOT_Eukaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/Eukaryotic18S.csv', 1, 36, 10, 'forward_fill', 0.3),
    'SPOT_FreelivingProkaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/FreelivingProkaryotic16S.csv', 1, 36, 10, 'forward_fill', 0.3),
    'SPOT_ParticleAssociatedProkaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/ParticleAssociatedProkaryotic16S.csv', 1, 36, 10, 'forward_fill', 0.3),
    'SPOT_PhytoplanktonChloroplast_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/PhytoplanktonChloroplast16S.csv', 1, 36, 10, 'forward_fill', 0.3),

    # Limony (7 taxonomy levels) — daily-padded, ~10-day actual sampling interval
    'Limony_Class_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Class_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Family_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Family_Lineage_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Genus_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Genus_Clade_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Kingdom_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Kingdom_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Order_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Order_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Phylum_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Phylum_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),
    'Limony_Species_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Species_Tribe_table_standard.csv', 1, 366, 10, 'forward_fill', 0.05),

    # MovingQiita Tongue (2 subjects; 2 header cols: timestamp + days)
    'moving_tongue_F4_Tongue_RelAbund': DatasetConfig(
        'moving_qiita/split_by_host_site_relative_abundance/padded/F4_Tongue_otu_table_padded.csv',
        2, 36, 10, 'forward_fill', 0.3),
    'moving_tongue_M3_Tongue_RelAbund': DatasetConfig(
        'moving_qiita/split_by_host_site_relative_abundance/padded/M3_Tongue_otu_table_padded.csv',
        2, 36, 10, 'forward_fill', 0.3),

    # Chrismas (2 taxonomy levels) — daily-padded, ~weekly/monthly actual sampling.
    # Neural Chrismas runs use pred_len=3 (seq_pred *_3); match that horizon.
    'Chrismas_Genus_RelAbund': DatasetConfig(
        'chrismas_et_al_2023/mts_preprocessed/Genus_table.csv', 1, 360, 3, 'forward_fill', 0.05),
    'Chrismas_Species_RelAbund': DatasetConfig(
        'chrismas_et_al_2023/mts_preprocessed/Species_table.csv', 1, 360, 3, 'forward_fill', 0.05),
}

# Top-level results folder for each dataset (must match storage/results layout).
_TOP_DATASET: dict[str, str] = {
    'EastSound_RelAbund':                          'EastSound',
    'EastSound_RelAbund_4h':                       'EastSound',
    'SPOT_Eukaryotic_RelAbund':                    'SPOT',
    'SPOT_FreelivingProkaryotic_RelAbund':          'SPOT',
    'SPOT_ParticleAssociatedProkaryotic_RelAbund':  'SPOT',
    'SPOT_PhytoplanktonChloroplast_RelAbund':       'SPOT',
    'Limony_Class_standard_RelAbund':              'Limony',
    'Limony_Family_standard_RelAbund':             'Limony',
    'Limony_Genus_standard_RelAbund':              'Limony',
    'Limony_Kingdom_standard_RelAbund':            'Limony',
    'Limony_Order_standard_RelAbund':              'Limony',
    'Limony_Phylum_standard_RelAbund':             'Limony',
    'Limony_Species_standard_RelAbund':            'Limony',
    'moving_tongue_F4_Tongue_RelAbund':            'moving_tongue',
    'moving_tongue_M3_Tongue_RelAbund':            'moving_tongue',
    'Chrismas_Genus_RelAbund':                     'Chrismas',
    'Chrismas_Species_RelAbund':                   'Chrismas',
}

# (seq_len, pred_len) windows to evaluate per family — identical to the neural
# scripts (scripts/<Model>/<dataset>.sh), so ARMA lines up cell-for-cell.
# seq_len is in the family's own unit (days, except EastSound=hours on the hourly
# grid, SPOT=months on the monthly grid); see WINDOW_PROTOCOL.md §7-§9.
#   Chrismas / Limony / moving_tongue : seq_len {15,30,180,360} x pred {3,5,10}
#   EastSound / SPOT                  : seq_len {12,24}         x pred {3,5,10}
_SEQ_PRED_BY_TOP: dict[str, list[tuple[int, int]]] = {
    'Chrismas':      [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'Limony':        [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'moving_tongue': [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'EastSound':     [(s, p) for s in (12, 24)           for p in (3, 5, 10)],
    'SPOT':          [(s, p) for s in (12, 24)           for p in (3, 5, 10)],
}


# ---------------------------------------------------------------------------
# Preprocessing helpers  (mirrors Time-Series-Library/compute_arma.py)
# ---------------------------------------------------------------------------

def _simplex_projection(data):
    """Clip negatives to 0 then L1-normalise each valid row to sum to 1. NaN rows unchanged."""
    return simplex_project_observations_np(data)


def _forward_impute(data):
    """Fill each NaN row with the most recent valid row."""
    out = data.copy().astype(float)
    last = None
    for i in range(len(out)):
        if np.isnan(out[i]).any():
            if last is not None:
                out[i] = last
        else:
            last = out[i].copy()
    return out


def _fwd_fill_mask(arr):
    """
    (N, T, F) → (N, T) bool — True = observed (non-forward-filled) step.
    A step is forward-filled when all features equal the previous step.
    """
    mask = np.ones((arr.shape[0], arr.shape[1]), dtype=bool)
    mask[:, 1:] = (arr[:, 1:, :] != arr[:, :-1, :]).any(axis=-1)
    return mask


def _first_k_valid_mask(mask_2d, k=10):
    """
    (N, T) bool → (N, T) bool — True only at the first k observed steps per row.
    """
    out = np.zeros_like(mask_2d)
    for n in range(mask_2d.shape[0]):
        idx = np.where(mask_2d[n])[0][:k]
        if idx.size:
            out[n, idx] = True
    return out


# ---------------------------------------------------------------------------
# Dataset loader  (mirrors Time-Series-Library/_load_dataset exactly)
# ---------------------------------------------------------------------------

def _load_dataset(data_root: Path, dataset_name: str, pred_len_override: int | None = None,
                  seq_len_override: int | None = None):
    """
    Load all test-split windows from the raw CSV using the same pipeline as TSL.

    Returns a dict with keys:
      input_x    : (N, seq_len, F)  simplex-projected, forward-filled input windows
      inp_mask_2d: (N, seq_len) bool — True = originally observed (non-forward-filled)
      input_y    : (N, pred_len, F) — next pred_len valid obs per sample (padded if needed)
      y_mask     : (N, pred_len) bool — True = truly observed (not padding)
      seq_pred   : str  e.g. "36_10"
    or None on failure.
    """
    cfg = _DATASET_CSV_MAP.get(dataset_name)
    if cfg is None:
        return None

    csv_path = data_root / cfg.csv_rel
    if not csv_path.exists():
        print(f"  [skip] CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    raw = df.iloc[:, cfg.n_skip:].values.astype(float)
    n_rows, F = raw.shape

    seq_len  = seq_len_override if seq_len_override is not None else cfg.seq_len
    pred_len = pred_len_override if pred_len_override is not None else cfg.pred_len

    simplex_data   = _simplex_projection(raw)
    orig_valid_mask = ~np.isnan(simplex_data).any(axis=1)

    if cfg.impute == 'forward_fill':
        data = _forward_impute(simplex_data)
    else:
        data = simplex_data

    # ---- Route B windowing (WINDOW_PROTOCOL.md §5.2) -----------------------
    # Observation-anchored windows over the FULL series: a window starts at each
    # observed grid row (stride = 1 observation), spans seq_len grid rows of the
    # dense forward-filled grid, and targets the next pred_len *observed* rows.
    # The 80/10/10 chronological split is taken over the observation-window list
    # (NOT over raw grid rows), with the identical ceil-based split formula the
    # TSL Route B loader uses — so ARMA scores the same test windows as the
    # regular-grid models. Only the test split is materialised here.
    valid_indices = np.where(orig_valid_mask)[0]          # full-series observed rows
    if len(valid_indices) < pred_len:
        print(f"  [skip] Not enough valid obs ({len(valid_indices)} < {pred_len})")
        return None

    starts = []
    for r in valid_indices:
        s_end = int(r) + seq_len
        if s_end > n_rows:
            break
        if int((valid_indices >= s_end).sum()) >= pred_len:
            starts.append(int(r))
    starts = np.array(starts, dtype=int)
    n = len(starts)
    if n == 0:
        print(f"  [skip] n_samples=0 for {dataset_name}")
        return None

    n_test  = int(np.ceil(0.1 * n))
    n_val   = int(np.ceil((1.0 / 9.0) * (n - n_test)))
    n_train = n - n_test - n_val
    test_starts = starts[n_train + n_val:]                # chronological last 10%

    input_x_list = []
    input_y_list = []
    y_mask_list  = []

    for r in test_starts:
        s_end = int(r) + seq_len
        input_x_list.append(data[r:s_end])                # dense forward-filled window
        sel = valid_indices[valid_indices >= s_end][:pred_len]   # next pred_len observed (guaranteed)
        input_y_list.append(data[sel])
        y_mask_list.append(np.ones(pred_len, dtype=bool))

    input_x = np.stack(input_x_list, axis=0)  # (N, seq_len, F)
    input_y = np.stack(input_y_list, axis=0)  # (N, pred_len, F)
    y_mask  = np.stack(y_mask_list,  axis=0)  # (N, pred_len)

    inp_mask_2d = _fwd_fill_mask(input_x)     # (N, seq_len) — for obs_frac check

    return {
        'input_x':      input_x,
        'inp_mask_2d':  inp_mask_2d,
        'input_y':      input_y,
        'y_mask':       y_mask,
        'seq_pred':     f"{seq_len}_{pred_len}",
    }


# ---------------------------------------------------------------------------
# ARMA forecasting — pure numpy, vectorised across samples and features
# ---------------------------------------------------------------------------

def _build_lag_matrix(ts, p):
    """
    ts : (M, T)  — M series of length T
    Returns X: (M, T-p, p), Y: (M, T-p)
    """
    T = ts.shape[1]
    cols = [ts[:, p - k - 1: T - k - 1] for k in range(p)]
    X = np.stack(cols, axis=2)
    Y = ts[:, p:]
    return X, Y


def _fit_ols(X, Y, ridge=1e-6):
    """
    X : (M, n_obs, n_coef)
    Y : (M, n_obs)
    Returns coefs (M, n_coef) and fitted values (M, n_obs).
    """
    M, n_obs, n_coef = X.shape
    XtX = np.einsum("moi,moj->mij", X, X)
    XtY = np.einsum("moi,mo->mi",   X, Y)
    reg = ridge * np.eye(n_coef)[np.newaxis]
    coefs = np.linalg.solve(XtX + reg, XtY[..., np.newaxis])
    coefs = coefs[..., 0]
    fitted = np.einsum("moi,mi->mo", X, coefs)
    return coefs, fitted


def _arma_forecast(x, p, q, pred_len):
    """
    Per-variable ARMA(p,q) multi-step forecast on the full imputed series.

    x      : (N, T, F) — imputed input (forward-filled as-is)
    Returns  (N, pred_len, F)

    ARMA fits on all T timesteps of the imputed series.  Evaluation against
    truly-observed targets is handled separately via y_mask in compute_metrics.
    """
    N, T, F = x.shape
    ts = x.transpose(0, 2, 1).reshape(N * F, T)

    def _mean_pred():
        mean = ts.mean(axis=1, keepdims=True)
        return np.broadcast_to(mean, (N * F, pred_len)).copy()

    if p == 0 and q == 0:
        return _mean_pred().reshape(N, F, pred_len).transpose(0, 2, 1)

    residuals = np.zeros_like(ts)
    if q > 0:
        K_init = min(max(p + q, 4), T // 2)
        if K_init > 0 and T > K_init + 1:
            X_init, Y_init = _build_lag_matrix(ts, K_init)
            _, fitted_init = _fit_ols(X_init, Y_init)
            residuals[:, K_init:] = Y_init - fitted_init

    start = max(p, q)
    if T <= start:
        return _mean_pred().reshape(N, F, pred_len).transpose(0, 2, 1)

    cols = []
    for k in range(p):
        cols.append(ts[:, start - k - 1: T - k - 1])
    for k in range(q):
        cols.append(residuals[:, start - k - 1: T - k - 1])

    X_joint = np.stack(cols, axis=2)
    Y_joint  = ts[:, start:]
    coefs, _ = _fit_ols(X_joint, Y_joint)
    ar_coefs  = coefs[:, :p]
    ma_coefs  = coefs[:, p:]

    history  = ts.copy()
    res_hist = residuals.copy()

    preds = []
    for _ in range(pred_len):
        ar_part = (history[:, -p:][:, ::-1]  * ar_coefs).sum(axis=1) if p > 0 else 0.0
        ma_part = (res_hist[:, -q:][:, ::-1] * ma_coefs).sum(axis=1) if q > 0 else 0.0
        next_val = ar_part + ma_part
        preds.append(next_val)
        history  = np.concatenate([history,  next_val[:, np.newaxis]], axis=1)
        if q > 0:
            res_hist = np.concatenate([res_hist, np.zeros((N * F, 1))], axis=1)

    pred_flat = np.stack(preds, axis=1)
    return pred_flat.reshape(N, F, pred_len).transpose(0, 2, 1)


# ---------------------------------------------------------------------------
# Core: write one (p,q) result
# ---------------------------------------------------------------------------

def _write_arma_eval(
    *,
    p: int,
    q: int,
    input_x: np.ndarray,
    input_y: np.ndarray,
    y_mask_3d: np.ndarray,
    dataset_name: str,
    cfg: DatasetConfig,
    data_root: Path,
    top_dataset: str,
    seq_pred: str,
    results_dir: Path,
    eval_ts: str,
):
    """Compute ARMA(p,q) forecast and write one grid result to disk."""
    N, seq_len, F = input_x.shape
    pred_len = input_y.shape[1]

    pred = _arma_forecast(input_x, p, q, pred_len=pred_len)

    pred = simplex_project_np(pred)

    try:
        metrics = compute_metrics(pred=pred, y=input_y, y_mask=y_mask_3d)
    except Exception as e:
        print(f"  [warn] Metrics failed for ARMA({p},{q}): {e}")
        metrics = {}

    out_iter_dir = (
        results_dir
        / top_dataset
        / f"ARMA_{dataset_name}"
        / seq_pred
        / f"p{p}_q{q}"
        / "iter0"
    )
    out_eval_dir = out_iter_dir / f"{_EVAL_TAG}_{eval_ts}"
    out_eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_eval_dir / "input_x.npy",      input_x)
    np.save(out_eval_dir / "input_y.npy",      input_y)
    np.save(out_eval_dir / "output_pred.npy",  pred)
    np.save(out_eval_dir / "input_y_mask.npy", y_mask_3d)

    with open(out_eval_dir / "metric.json", "w") as fh:
        json.dump({k: float(v) for k, v in metrics.items()}, fh, indent=2)

    out_cfg = {
        "model":             "ARMA",
        "model_id":          f"ARMA_{dataset_name}",
        "arma_p":           p,
        "arma_q":           q,
        "dataset_name":      dataset_name,
        "dataset_root_path": str(data_root),
        "dataset_file_name": cfg.csv_rel,
        "seq_len":           seq_len,
        "pred_len":          pred_len,
        "label_len":         0,
        "enc_in":            F,
        "c_out":             F,
        "features":          "M",
        "use_norm":          0,
    }
    with open(out_iter_dir / "configs.yaml", "w") as fh:
        yaml.dump(out_cfg, fh, default_flow_style=False, sort_keys=True)

    print(
        f"  [ARMA({p},{q})] {dataset_name} {seq_pred} "
        f"→ {out_eval_dir.relative_to(results_dir.parent)}"
    )  # directory and model label are both ARMA (per-taxon univariate ARMA)
    for k, v in metrics.items():
        print(f"      {k}: {v:.6f}")

    try:
        from visualize_feature_abundance import visualize as _visualize
        _visualize(str(out_eval_dir))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Best-hyperparam selection
# ---------------------------------------------------------------------------

def _select_best_hyperparams(arma_model_id_dir: Path, p_max: int, q_max: int):
    """
    Find the p{p}_q{q} with lowest BrayCurtis, copy to best_p{p}_q{q}/,
    then delete all individual p{p}_q{q}/ dirs so analyze_results.py sees
    only the winner.
    """
    if not arma_model_id_dir.is_dir():
        return

    for seq_pred_dir in sorted(arma_model_id_dir.iterdir()):
        if not seq_pred_dir.is_dir():
            continue

        best_metric = float("inf")
        best_p, best_q = None, None
        best_src = None

        for p in range(p_max + 1):
            for q in range(q_max + 1):
                hp_dir = seq_pred_dir / f"p{p}_q{q}"
                if not hp_dir.is_dir():
                    continue
                iter0 = hp_dir / "iter0"
                if not iter0.is_dir():
                    continue
                eval_dirs = sorted(
                    [d for d in iter0.iterdir()
                     if d.is_dir() and d.name.startswith("eval_")
                     and not d.name.startswith("eval_permuted_")
                     and not d.name.startswith("eval_col_permuted_")],
                    key=lambda d: d.name,
                )
                if not eval_dirs:
                    continue
                metric_path = eval_dirs[-1] / "metric.json"
                if not metric_path.exists():
                    continue
                try:
                    val = json.loads(metric_path.read_text()).get("BrayCurtis", float("inf"))
                except Exception:
                    continue
                if val < best_metric:
                    best_metric = val
                    best_p, best_q = p, q
                    best_src = hp_dir

        if best_src is None:
            continue

        best_name = f"best_p{best_p}_q{best_q}"
        best_dst  = seq_pred_dir / best_name

        for stale in seq_pred_dir.iterdir():
            if stale.is_dir() and stale.name.startswith("best_"):
                shutil.rmtree(stale)

        shutil.copytree(best_src, best_dst)

        for d in seq_pred_dir.iterdir():
            if d.is_dir() and not d.name.startswith("best_"):
                shutil.rmtree(d)

        print(
            f"  [best] {arma_model_id_dir.name}/{seq_pred_dir.name}"
            f" → {best_name}  (BrayCurtis={best_metric:.6f})"
        )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def compute_and_save_arma(
    results_dir: Path,
    data_root: Path,
    dataset_families: list[str],
    p_max: int,
    q_max: int,
    dataset_names: list[str] | None = None,
    n_eval_steps: int = 10,
    pred_len_override: int | None = None,
    seq_len_override: int | None = None,
    max_mem_gb: float = 8.0,
):
    eval_ts = datetime.now().strftime("%Y_%m%d_%H%M")
    grid    = [(p, q) for p in range(p_max + 1) for q in range(q_max + 1)]

    # Filter _DATASET_CSV_MAP to requested families.
    target_datasets = [
        ds for ds in _DATASET_CSV_MAP
        if _TOP_DATASET[ds] in dataset_families
        and (dataset_names is None or ds in dataset_names)
    ]

    arma_model_id_dirs: list[Path] = []

    for dataset_name in target_datasets:
        cfg = _DATASET_CSV_MAP[dataset_name]
        top_dataset = _TOP_DATASET[dataset_name]

        print(f"\n{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*70}")

        ds = _load_dataset(data_root, dataset_name,
                           pred_len_override=pred_len_override,
                           seq_len_override=seq_len_override)
        if ds is None:
            continue

        input_x     = ds['input_x']      # (N, seq_len, F)
        inp_mask_2d = ds['inp_mask_2d']  # (N, seq_len) bool
        input_y     = ds['input_y']      # (N, pred_len, F)
        y_mask      = ds['y_mask']       # (N, pred_len) bool
        seq_pred    = ds['seq_pred']

        N, seq_len, F = input_x.shape
        pred_len = input_y.shape[1]

        print(f"  CSV: {cfg.csv_rel}")
        print(f"  Samples={N}  seq_len={seq_len}  pred_len={pred_len}  features={F}")

        obs_frac = float(inp_mask_2d.mean())
        print(f"  obs_input={obs_frac:.3f}  min_obs_frac={cfg.min_obs_frac}")
        if obs_frac < cfg.min_obs_frac:
            print(f"  [skip] obs_frac {obs_frac:.3f} < threshold {cfg.min_obs_frac}")
            continue

        # Restrict evaluation to first n_eval_steps truly observed targets,
        # matching the TSL reference evaluation protocol.
        tru_mask_2d = _first_k_valid_mask(y_mask, k=n_eval_steps)  # (N, pred_len)
        # Expand to 3D for compute_metrics (N, pred_len, F).
        y_mask_3d = np.broadcast_to(
            tru_mask_2d[:, :, np.newaxis], (N, pred_len, F)
        ).copy()

        print(f"  Fitting ARMA grid ({len(grid)} combinations)...")

        arma_seq_dir = (
            results_dir / top_dataset / f"ARMA_{dataset_name}" / seq_pred
        )

        # Skip entire dataset if best-selection already ran for this seq_pred.
        if arma_seq_dir.is_dir() and any(
            d.name.startswith("best_") for d in arma_seq_dir.iterdir() if d.is_dir()
        ):
            print(f"  [best already selected] {dataset_name} {seq_pred} — skipping grid")
            arma_mid = results_dir / top_dataset / f"ARMA_{dataset_name}"
            if arma_mid not in arma_model_id_dirs:
                arma_model_id_dirs.append(arma_mid)
            continue

        for p, q in grid:
            # ARMA fits on the full forward-filled series of length seq_len, so the
            # only requirement is enough timesteps to identify the order — not the
            # number of originally-observed (non-forward-filled) steps.
            if seq_len < max(p, q) + 3:
                print(f"    [skip] ARMA({p},{q}): seq_len {seq_len} < {max(p, q) + 3} (too short to fit)")
                continue
            # Skip if estimated X_joint memory would exceed limit (avoids OOM kill).
            if p + q > 0:
                K_init = max(p, q) + 1
                est_gb = (N * F * (seq_len - K_init) * (p + q) * 8) / 1e9
                if est_gb > max_mem_gb:
                    print(f"    [skip] ARMA({p},{q}): estimated {est_gb:.1f} GB > {max_mem_gb:.0f} GB limit")
                    continue
            # Skip if this grid point was already computed successfully.
            hp_iter0 = arma_seq_dir / f"p{p}_q{q}" / "iter0"
            if hp_iter0.is_dir():
                eval_dirs = sorted(
                    [d for d in hp_iter0.iterdir()
                     if d.is_dir() and d.name.startswith("eval_")],
                    key=lambda d: d.name,
                )
                if eval_dirs and (eval_dirs[-1] / "metric.json").exists():
                    try:
                        with open(eval_dirs[-1] / "metric.json") as _fh:
                            json.load(_fh)
                        print(f"    [done] ARMA({p},{q}) already computed — skipping")
                        continue
                    except Exception:
                        pass  # corrupt json → recompute
            try:
                _write_arma_eval(
                    p=p, q=q,
                    input_x=input_x,
                    input_y=input_y,
                    y_mask_3d=y_mask_3d,
                    dataset_name=dataset_name,
                    cfg=cfg,
                    data_root=data_root,
                    top_dataset=top_dataset,
                    seq_pred=seq_pred,
                    results_dir=results_dir,
                    eval_ts=eval_ts,
                )
            except Exception as e:
                print(f"    [warn] ARMA({p},{q}) failed: {e}")

        arma_mid = results_dir / top_dataset / f"ARMA_{dataset_name}"
        if arma_mid not in arma_model_id_dirs:
            arma_model_id_dirs.append(arma_mid)

    print(f"\n{'='*70}")
    print("Selecting best hyperparameters (lowest BrayCurtis)")
    print(f"{'='*70}")
    for arma_mid in arma_model_id_dirs:
        _select_best_hyperparams(arma_mid, p_max, q_max)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    script_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Compute per-variable ARMA(p,q) baselines from raw CSV files."
    )
    parser.add_argument(
        "--results-dir",
        default=str(script_dir / "storage" / "results"),
        help="Top-level results directory (default: storage/results)",
    )
    parser.add_argument(
        "--data-root-dir",
        default=str(script_dir.parent / "Data"),
        help="Root directory of raw CSV datasets (default: ../Data relative to this script)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["EastSound", "Limony", "SPOT", "moving_tongue", "Chrismas"],
        help="Dataset family names to process (default: all four)",
    )
    parser.add_argument(
        "--dataset-names", nargs="+", default=None,
        help="Restrict to these exact _DATASET_CSV_MAP keys (default: every dataset "
             "in the selected families)",
    )
    parser.add_argument(
        "--seq-lens", type=int, nargs="+", default=None,
        help="Restrict to these seq_len values instead of the family's full "
             "_SEQ_PRED_BY_TOP list (default: use map value)",
    )
    parser.add_argument(
        "--p-max", type=int, default=2,
        help="Maximum AR order p (inclusive, default 2)",
    )
    parser.add_argument(
        "--q-max", type=int, default=2,
        help="Maximum MA order q (inclusive, default 2)",
    )
    parser.add_argument(
        "--n-eval-steps", type=int, default=10,
        help="First N valid prediction timesteps to evaluate per sample (default 10)",
    )
    parser.add_argument(
        "--pred-len", type=int, default=None,
        help="Override pred_len from _DATASET_CSV_MAP (default: use map value)",
    )
    parser.add_argument(
        "--max-mem-gb", type=float, default=8.0,
        help="Skip grid points whose estimated X_joint exceeds this GB limit (default 8.0)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    data_root   = Path(args.data_root_dir).resolve()

    if not results_dir.is_dir():
        print(f"ERROR: results-dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)
    if not data_root.is_dir():
        print(f"ERROR: data-root-dir not found: {data_root}", file=sys.stderr)
        sys.exit(1)

    grid_size = (args.p_max + 1) * (args.q_max + 1)
    print(f"Results dir  : {results_dir}")
    print(f"Data root    : {data_root}")
    print(f"Families     : {args.datasets}")
    print(f"Grid         : p ∈ [0,{args.p_max}] × q ∈ [0,{args.q_max}] ({grid_size} combinations)")
    print(f"Eval steps   : first {args.n_eval_steps} valid timesteps per sample")

    print(f"Max mem      : {args.max_mem_gb:.1f} GB (skip if X_joint estimate exceeds)")

    # Run each family at exactly the neural (seq_len, pred_len) windows.
    for top in args.datasets:
        pairs = _SEQ_PRED_BY_TOP.get(top)
        if pairs is None:
            print(f"\n[warn] no neural seq_pred list for family '{top}' — skipping")
            continue
        if args.seq_lens is not None:
            # Keep the family's pred_len set, swap in the requested seq_lens.
            pred_lens = sorted({p for _, p in pairs})
            pairs = [(s, p) for s in args.seq_lens for p in pred_lens]
        for seq_len_o, pred_len_o in pairs:
            print(f"\n########## {top}  seq_pred={seq_len_o}_{pred_len_o} ##########")
            compute_and_save_arma(
                results_dir=results_dir,
                data_root=data_root,
                dataset_families=[top],
                p_max=args.p_max,
                q_max=args.q_max,
                dataset_names=args.dataset_names,
                n_eval_steps=args.n_eval_steps,
                pred_len_override=pred_len_o,
                seq_len_override=seq_len_o,
                max_mem_gb=args.max_mem_gb,
            )
    print("\nDone.")


if __name__ == "__main__":
    main()
