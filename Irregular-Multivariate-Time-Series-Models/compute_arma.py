"""
Compute per-variable (per-taxon) ARMA(p,q) baselines with statsmodels.

Protocol (rewritten 2026-08-13 — replaces the hand-rolled numpy estimator):

  * GLOBAL fit.  One univariate ARMA(p,q) is fit per taxon on a contiguous block
    of the series, and the frozen coefficients are then applied to each held-out
    window.  This mirrors the neural arm (global parameters, local conditioning)
    instead of re-estimating inside every test window from seq_len points.

  * NaN-AWARE.  Nothing is imputed.  The state-space form used by
    statsmodels.tsa.arima.model.ARIMA handles missing observations natively via
    the Kalman filter (the update step is skipped at unobserved rows).  This
    matters: on a 25%-observed grid, mean-filling drives the AR coefficient to
    exactly 0 (ARMA collapses into a window-mean baseline) and forward-filling
    inflates it, while the NaN-aware fit recovers the true value.

  * PER-TAXON ORDER SELECTION BY VALIDATION FORECAST SKILL.  For each taxon
    independently: fit all (p,q) on the TRAIN block, forecast the VALIDATION
    windows, and keep the order with the lowest validation MAE.  That same fit
    is then applied directly to the test windows — there is NO refit on
    TRAIN+VAL.  The model evaluated is therefore exactly the model selected: no
    assumption that the winning order transfers to a larger fit block, and no
    taxon can be lost to a refit the stationarity guard rejects (that path cost
    1 of 17 taxa on SPOT_Eukaryotic 24_3 when the refit was still in place).
    MAE is the right per-taxon criterion because the reported BrayCurtis
    numerator is exactly sum_taxa |pred - y|, so minimising each taxon's MAE
    minimises the metric the benchmark reports.  Coefficients come from the
    train block alone; test data is touched only at scoring time.

    This replaces summed-AICc selection, which (a) measures in-sample fit rather
    than forecast skill and (b) saturated at the grid maximum on every many-taxa
    dataset (Chrismas 24/24, Limony 69/84 cells chose the largest order offered).

  * TARGETS AT THEIR TRUE GRID OFFSET.  Route B targets are the next pred_len
    *observed* rows, which on a padded grid sit an irregular number of grid
    steps ahead (Limony: median 70, max 230 for pred_len=10).  The forecast is
    run out to the last required grid offset and sampled at the target rows,
    rather than taking pred_len consecutive steps.

statsmodels also supplies what the hand-rolled version lacked: an intercept
(forecasts revert to the series mean, not to 0), enforced stationarity, exact
MLE, and no fixed ridge term (the old `ridge=1e-6` annihilated any taxon with
abundance below ~1e-4).

Output layout (compatible with analyze_results.py):

  storage/results/{top_dataset}/ARMA_{dataset_name}/{seq_pred}/
          best_per_taxon/
              arma_order_selection.json    # per-taxon orders + distribution
              iter0/
                  configs.yaml
                  eval_loss_bray_curtis_softmax0_simplexproj1_{ts}/
                      metric.json
                      input_x.npy        # unobserved rows written as 0 ...
                      input_x_mask.npy   # ... and flagged here
                      input_y.npy
                      output_pred.npy
                      input_y_mask.npy

The old best_p{p}_q{q} naming is gone: there is no single order per cell any
more, so the (p,q) grid heatmap in analyze_results.py was removed with it.

Usage:
    python compute_arma.py [--results-dir PATH] [--data-root-dir PATH]
                           [--datasets d1 d2 ...] [--p-max 2] [--q-max 2]
                           [--n-jobs 32] [--force]
"""

import os

# Keep BLAS single-threaded: joblib already parallelises over taxa, and nested
# threading oversubscribes the node badly.  Must precede the numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import json
import shutil
import sys
import warnings
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).parent))

# NOTE: utils.tools imports torch (and requests/socket).  joblib's loky backend
# starts fresh processes that re-import this module, so a module-level import of
# utils.tools would make all N workers initialise torch.  The two helpers are
# only ever called from the parent process, so they are imported lazily inside
# the functions that use them and workers never load torch.

warnings.filterwarnings("ignore")

# Eval folder tag — must match _EVAL_TAG_RE in analyze_results.py so ARMA
# appears alongside neural models trained with BrayCurtis loss.
_EVAL_TAG = 'eval_loss_bray_curtis_softmax0_simplexproj1'

# Name of the run directory under {seq_pred}/.  analyze_results.py treats this
# level generically, so the name only needs to be stable.
_RUN_DIR = 'best_per_taxon'

# A taxon needs at least this many observed points in a fit block before an
# ARMA is fit; below it, the constant-mean fallback is used.
_MIN_FIT_OBS = 12


# ---------------------------------------------------------------------------
# Dataset configuration  (mirrors Regular-Multivariate-Time-Series-Models/_DATASET_CSV_MAP)
# ---------------------------------------------------------------------------

DatasetConfig = namedtuple(
    'DatasetConfig',
    ['csv_rel', 'n_skip', 'seq_len', 'pred_len', 'min_obs_frac'],
)

# Keys are V2 dataset names; csv_rel is relative to --data-root-dir.
# NOTE: the old `impute` field is gone — the fit is NaN-aware, nothing is filled.
_DATASET_CSV_MAP: dict[str, DatasetConfig] = {
    # EastSound
    'EastSound_RelAbund': DatasetConfig(
        # hourly-padded grid: seq_len rows = seq_len hours (matches neural unit);
        # ~4-hourly obs on a 1h grid → ~25% observed, so min_obs_frac < 0.25.
        'Metagenomics_Sci_Data/mts_preprocessed.csv', 1, 36, 10, 0.1),
    'EastSound_RelAbund_4h': DatasetConfig(
        # Original 4-hourly padded grid (pre-2026-06 repad, kept as *_4h_backup).
        # In _DEFAULT_SKIP: _SEQ_PRED_BY_TOP['EastSound'] is in hours on the
        # hourly grid, so running seq_len=12/24 here would mean 48/96 h, not
        # 12/24 h.  Select it explicitly with --dataset-names + --seq-lens 3 6.
        'Metagenomics_Sci_Data/mts_preprocessed_4h_backup.csv', 1, 9, 10, 0.3),

    # SPOT (4 communities)
    'SPOT_Eukaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/Eukaryotic18S.csv', 1, 36, 10, 0.3),
    'SPOT_FreelivingProkaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/FreelivingProkaryotic16S.csv', 1, 36, 10, 0.3),
    'SPOT_ParticleAssociatedProkaryotic_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/ParticleAssociatedProkaryotic16S.csv', 1, 36, 10, 0.3),
    'SPOT_PhytoplanktonChloroplast_RelAbund': DatasetConfig(
        'SPOT/mts_preprocessed/PhytoplanktonChloroplast16S.csv', 1, 36, 10, 0.3),

    # Limony (7 taxonomy levels) — daily-padded, ~10-day actual sampling interval
    'Limony_Class_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Class_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Family_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Family_Lineage_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Genus_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Genus_Clade_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Kingdom_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Kingdom_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Order_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Order_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Phylum_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Phylum_table_standard.csv', 1, 366, 10, 0.05),
    'Limony_Species_standard_RelAbund': DatasetConfig(
        'limony/mts_preprocessed/Species_Tribe_table_standard.csv', 1, 366, 10, 0.05),

    # MovingQiita Tongue (2 subjects; 2 header cols: timestamp + days)
    'moving_tongue_F4_Tongue_RelAbund': DatasetConfig(
        'moving_qiita/split_by_host_site_relative_abundance/padded/F4_Tongue_otu_table_padded.csv',
        2, 36, 10, 0.3),
    'moving_tongue_M3_Tongue_RelAbund': DatasetConfig(
        'moving_qiita/split_by_host_site_relative_abundance/padded/M3_Tongue_otu_table_padded.csv',
        2, 36, 10, 0.3),

    # Chrismas (2 taxonomy levels) — daily-padded, ~weekly/monthly actual sampling.
    'Chrismas_Genus_RelAbund': DatasetConfig(
        'chrismas_et_al_2023/mts_preprocessed/Genus_table.csv', 1, 360, 3, 0.05),
    'Chrismas_Species_RelAbund': DatasetConfig(
        'chrismas_et_al_2023/mts_preprocessed/Species_table.csv', 1, 360, 3, 0.05),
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
_SEQ_PRED_BY_TOP: dict[str, list[tuple[int, int]]] = {
    'Chrismas':      [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'Limony':        [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'moving_tongue': [(s, p) for s in (15, 30, 180, 360) for p in (3, 5, 10)],
    'EastSound':     [(s, p) for s in (12, 24)           for p in (3, 5, 10)],
    'SPOT':          [(s, p) for s in (12, 24)           for p in (3, 5, 10)],
}

# Datasets skipped unless named explicitly via --dataset-names, because the
# family's _SEQ_PRED_BY_TOP grid is in the wrong unit for them.
_DEFAULT_SKIP = {'EastSound_RelAbund_4h'}


# ---------------------------------------------------------------------------
# Dataset loader — NaN-aware, no imputation
# ---------------------------------------------------------------------------

def _first_k_valid_mask(mask_2d, k=10):
    """(N, T) bool → (N, T) bool — True only at the first k observed steps per row."""
    out = np.zeros_like(mask_2d)
    for n in range(mask_2d.shape[0]):
        idx = np.where(mask_2d[n])[0][:k]
        if idx.size:
            out[n, idx] = True
    return out


def _build_windows(series, valid_indices, starts, seq_len, pred_len):
    """Materialise (input_x, x_mask, input_y, offsets) for a list of window starts."""
    xs, ys, masks, offs = [], [], [], []
    for r in starts:
        s_end = int(r) + seq_len
        win = series[r:s_end]
        xs.append(win)
        masks.append(~np.isnan(win).any(axis=1))
        sel = valid_indices[valid_indices >= s_end][:pred_len]
        ys.append(series[sel])
        offs.append(sel - s_end)
    return (np.stack(xs, 0), np.stack(masks, 0),
            np.stack(ys, 0), np.stack(offs, 0).astype(int))


def _load_dataset(series, n_rows, obs_rows, seq_len, pred_len):
    """
    Build the Route B window list for one (seq_len, pred_len) cell.

    Route B (WINDOW_PROTOCOL.md §5.2): a window starts at each observed grid row
    (stride = 1 observation), spans seq_len grid rows, and targets the next
    pred_len *observed* rows.  The 80/10/10 chronological split is taken over the
    window list (NOT over raw grid rows), using the identical ceil-based formula
    the TSL Route B loader uses, so ARMA scores exactly the same test windows as
    the regular-grid models.

    Two boundaries are derived, both cut so a block never contains a row that a
    window scored against it would read:
      fit_end_train    = first validation window's start — the ONLY fit block.
                         Every coefficient comes from [0, fit_end_train).
      fit_end_trainval = first test window's start — recorded for provenance
                         only; no model is fit on it.
    """
    valid_indices = obs_rows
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
        print(f"  [skip] n_samples=0")
        return None

    n_test = int(np.ceil(0.1 * n))
    n_val = int(np.ceil((1.0 / 9.0) * (n - n_test)))
    n_train = n - n_test - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        print(f"  [skip] degenerate split (train={n_train} val={n_val} test={n_test})")
        return None

    val_starts = starts[n_train:n_train + n_val]
    test_starts = starts[n_train + n_val:]

    val_x, val_xmask, val_y, val_off = _build_windows(
        series, valid_indices, val_starts, seq_len, pred_len)
    test_x, test_xmask, test_y, test_off = _build_windows(
        series, valid_indices, test_starts, seq_len, pred_len)

    return {
        'fit_end_train':    int(val_starts[0]),
        'fit_end_trainval': int(test_starts[0]),
        'val_x':      val_x,   'val_y':  val_y,   'val_offsets':  val_off,
        'input_x':    test_x,  'input_y': test_y, 'offsets':      test_off,
        'x_mask':     test_xmask,
        'y_mask':     np.ones((len(test_starts), pred_len), dtype=bool),
        'n_train':    n_train, 'n_val': n_val, 'n_test': n_test,
        'seq_pred':   f"{seq_len}_{pred_len}",
    }


# ---------------------------------------------------------------------------
# Per-taxon worker (runs under joblib)
# ---------------------------------------------------------------------------

def _fit_checked(z, order, d):
    """Fit ARIMA on standardized z, rejecting degenerate/boundary solutions.

    Returns fitted params, or None.  enforce_stationarity keeps the optimizer
    inside the admissible region but it can still land exactly on the edge (e.g.
    ar2 = 1.0), where the likelihood is spuriously high and the forecast
    diverges.  The root margin is deliberately tiny: hourly/daily microbiome
    series are genuinely persistent (phi near 0.99 gives a root of 1.0101), so a
    wider margin would reject legitimate fits; degenerate solutions are caught by
    the scale checks instead.
    """
    p, q = order
    res = ARIMA(z, order=(p, d, q), trend='c').fit()
    params = np.asarray(res.params, dtype=float)
    if not np.all(np.isfinite(params)) or not np.isfinite(res.aic):
        return None
    for roots in (res.arroots, res.maroots):
        roots = np.asarray(roots)
        if roots.size and np.min(np.abs(roots)) <= 1.0 + 1e-4:
            return None
    # z is standardized: the fitted mean must sit near 0 and the innovation
    # variance near or below 1.
    if abs(float(params[0])) > 10.0 or float(params[-1]) > 10.0:
        return None
    return params


def _forecast_windows(z_fit, order, params, windows_z, offsets, d):
    """Apply frozen coefficients to each window, sampling the forecast at the
    grid offsets where that window's targets actually sit.  Returns (N, pred_len)
    in z units, or None on failure."""
    p, q = order
    res = ARIMA(z_fit, order=(p, d, q), trend='c').filter(params)
    out = np.zeros((len(windows_z), offsets.shape[1]), dtype=float)
    for i in range(len(windows_z)):
        off = offsets[i]
        try:
            fc = np.asarray(
                res.apply(windows_z[i], refit=False).forecast(int(off[-1]) + 1),
                dtype=float)
            vals = fc[off]
            out[i] = np.where(np.isfinite(vals), vals, 0.0)
        except Exception:
            out[i] = 0.0                    # z=0 → the block mean
    return out


def _select_and_forecast_taxon(y_train, val_x, val_y, val_off,
                               test_x, test_off, orders, d):
    """
    Full per-taxon pipeline: fit every candidate order on the train block, pick
    the one with the best validation forecast skill, and apply that same fit to
    the test windows.  No refit — the model evaluated is the model selected.

    Selection is by validation MAE in ABUNDANCE units.  The reported BrayCurtis
    numerator is exactly sum_taxa |pred - y|, so minimising each taxon's MAE
    minimises that taxon's contribution to the metric the benchmark reports.

    Returns (test_pred (Nt, pred_len) in abundance units, chosen_order or None,
    n_orders_failed).  A None order means the constant-mean fallback was used.
    """
    n_test, pred_len = test_x.shape[0], test_off.shape[1]

    n_obs = int(np.count_nonzero(~np.isnan(y_train)))
    mu = float(np.nanmean(y_train)) if n_obs else 0.0
    sd = float(np.nanstd(y_train)) if n_obs else 0.0
    # The fallback obeys the same data discipline as the models: train block only.
    fallback = np.full((n_test, pred_len), mu, dtype=float)
    if sd <= 0.0 or n_obs < _MIN_FIT_OBS:
        return fallback, None, 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # ---- select on validation forecast skill ----------------------------
        z = (y_train - mu) / sd
        val_x_z = (val_x - mu) / sd
        best_order, best_mae, best_params, n_failed = None, np.inf, None, 0
        for order in orders:
            try:
                params = _fit_checked(z, order, d)
                if params is None:
                    raise ValueError("rejected fit")
                pred = _forecast_windows(z, order, params, val_x_z, val_off, d) * sd + mu
                mae = float(np.mean(np.abs(pred - val_y)))
                if np.isfinite(mae) and mae < best_mae:
                    best_mae, best_order, best_params = mae, order, params
            except Exception:
                n_failed += 1
        if best_order is None:
            return fallback, None, n_failed

        # ---- apply the winning fit to the test windows ----------------------
        # best_params already describes the selected model; nothing is re-estimated.
        try:
            pred_z = _forecast_windows(
                z, best_order, best_params, (test_x - mu) / sd, test_off, d)
            return pred_z * sd + mu, best_order, n_failed
        except Exception:
            return fallback, None, n_failed


# ---------------------------------------------------------------------------
# One (dataset, seq_len, pred_len) cell
# ---------------------------------------------------------------------------

def _run_cell(
    *,
    series, n_rows, obs_rows,
    dataset_name, cfg, top_dataset, data_root,
    seq_len, pred_len, orders, d,
    results_dir, eval_ts, n_eval_steps, n_jobs, force,
):
    ds = _load_dataset(series, n_rows, obs_rows, seq_len, pred_len)
    if ds is None:
        return

    seq_pred = ds['seq_pred']
    arma_seq_dir = results_dir / top_dataset / f"ARMA_{dataset_name}" / seq_pred

    if not force and (arma_seq_dir / _RUN_DIR).is_dir():
        print(f"  [done] {dataset_name} {seq_pred} already computed — skipping "
              f"(use --force to recompute)")
        return

    input_x = ds['input_x']
    x_mask = ds['x_mask']
    input_y = ds['input_y']
    y_mask = ds['y_mask']
    offsets = ds['offsets']
    N, _, F = input_x.shape

    obs_frac = float(x_mask.mean())
    print(f"  {seq_pred}: train/val/test windows={ds['n_train']}/{ds['n_val']}/{ds['n_test']} "
          f"F={F} fit_block=[0,{ds['fit_end_train']}) test_starts={ds['fit_end_trainval']} "
          f"obs_in_window={obs_frac:.3f} (gate {cfg.min_obs_frac}) "
          f"max_horizon={int(offsets.max()) + 1} grid steps")
    if obs_frac < cfg.min_obs_frac:
        print(f"  [skip] obs_frac {obs_frac:.3f} < threshold {cfg.min_obs_frac}")
        return

    # Coefficients come from the train block alone — the validation rows are
    # used to rank orders, never to fit the model that gets evaluated.
    train_block = series[:ds['fit_end_train']]
    n_obs_tr = int(np.count_nonzero(~np.isnan(train_block).any(axis=1)))
    if n_obs_tr < _MIN_FIT_OBS:
        print(f"  [skip] only {n_obs_tr} observed rows in train block")
        return

    # Per-taxon selection is independent, so selection and forecasting collapse
    # into a single parallel pass — no global aggregation step is needed.
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_select_and_forecast_taxon)(
            train_block[:, f],
            ds['val_x'][:, :, f], ds['val_y'][:, :, f], ds['val_offsets'],
            input_x[:, :, f], offsets, orders, d)
        for f in range(F)
    )

    pred = np.empty((N, pred_len, F), dtype=float)
    chosen: dict[str, str] = {}
    order_counts: collections.Counter = collections.Counter()
    n_fallback = 0
    for f, (p_f, order_f, _) in enumerate(results):
        pred[:, :, f] = p_f
        if order_f is None:
            n_fallback += 1
            chosen[str(f)] = "fallback_mean"
            order_counts["fallback_mean"] += 1
        else:
            chosen[str(f)] = f"p{order_f[0]}_q{order_f[1]}"
            order_counts[f"p{order_f[0]}_q{order_f[1]}"] += 1

    top = ', '.join(f'{k}:{v}' for k, v in order_counts.most_common(5))
    print(f"  per-taxon orders (val MAE): {top}")
    if n_fallback:
        print(f"  [info] {n_fallback}/{F} taxa on constant-mean fallback")

    from utils.tools import simplex_project_np          # parent-only; see header
    pred = simplex_project_np(pred)

    # ---- score --------------------------------------------------------------
    tru_mask_2d = _first_k_valid_mask(y_mask, k=n_eval_steps)
    y_mask_3d = np.broadcast_to(tru_mask_2d[:, :, None], (N, pred_len, F)).copy()
    try:
        from utils.metrics import metric as compute_metrics
        metrics = compute_metrics(pred=pred, y=input_y, y_mask=y_mask_3d)
    except Exception as e:
        print(f"  [warn] Metrics failed: {e}")
        metrics = {}

    # ---- write --------------------------------------------------------------
    run_dir = arma_seq_dir / _RUN_DIR
    if arma_seq_dir.is_dir():
        for stale in arma_seq_dir.iterdir():
            if stale.is_dir():
                shutil.rmtree(stale)
    out_iter_dir = run_dir / "iter0"
    out_eval_dir = out_iter_dir / f"{_EVAL_TAG}_{eval_ts}"
    out_eval_dir.mkdir(parents=True, exist_ok=True)

    # analyze_results.py derives its MeanForecast / LastValueForecast baselines
    # from these arrays and multiplies by the mask, so unobserved rows are
    # written as 0 and flagged in input_x_mask rather than left as NaN.
    x_saved = np.where(x_mask[:, :, None], np.nan_to_num(input_x, nan=0.0), 0.0)
    np.save(out_eval_dir / "input_x.npy", x_saved)
    np.save(out_eval_dir / "input_x_mask.npy",
            np.broadcast_to(x_mask[:, :, None], input_x.shape).copy())
    np.save(out_eval_dir / "input_y.npy", input_y)
    np.save(out_eval_dir / "output_pred.npy", pred)
    np.save(out_eval_dir / "input_y_mask.npy", y_mask_3d)

    with open(out_eval_dir / "metric.json", "w") as fh:
        json.dump({k: float(v) for k, v in metrics.items()}, fh, indent=2)

    with open(run_dir / "arma_order_selection.json", "w") as fh:
        json.dump({
            "criterion": "per-taxon validation forecast MAE (abundance units)",
            "fit_scope": "every order fit on the train block and scored against "
                         "the validation windows; the winning fit is applied to "
                         "the test windows unchanged (no refit on train+val)",
            "grid": [f"p{p}_q{q}" for (p, q) in orders],
            "fit_grid_rows": [0, int(ds['fit_end_train'])],
            "test_starts_at_grid_row": int(ds['fit_end_trainval']),
            "n_windows": {"train": ds['n_train'], "val": ds['n_val'],
                          "test": ds['n_test']},
            "n_taxa_total": int(F),
            "n_taxa_fallback": int(n_fallback),
            "order_distribution": dict(order_counts),
            "per_taxon_order": chosen,
        }, fh, indent=2)

    modal = order_counts.most_common(1)[0][0] if order_counts else "none"
    out_cfg = {
        "model":             "ARMA",
        "model_id":          f"ARMA_{dataset_name}",
        "arma_order_mode":   modal,
        "arma_estimator":    "statsmodels.tsa.arima.model.ARIMA (exact MLE, trend='c')",
        "arma_fit_scope":    "per-taxon global fit on the train block; order "
                             "chosen on validation forecast MAE; no refit",
        "arma_missing_data": "native Kalman-filter NaN handling (no imputation)",
        "arma_d":            d,
        "dataset_name":      dataset_name,
        "dataset_root_path": str(data_root),
        "dataset_file_name": cfg.csv_rel,
        "seq_len":           seq_len,
        "pred_len":          pred_len,
        "label_len":         0,
        "enc_in":            int(F),
        "c_out":             int(F),
        "features":          "M",
        "use_norm":          0,
    }
    with open(out_iter_dir / "configs.yaml", "w") as fh:
        yaml.dump(out_cfg, fh, default_flow_style=False, sort_keys=True)

    print(f"  → {out_eval_dir.relative_to(results_dir.parent)}")
    for k, v in metrics.items():
        print(f"      {k}: {v:.6f}")

    try:
        from visualize_feature_abundance import visualize as _visualize
        _visualize(str(out_eval_dir))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def compute_and_save_arma(
    results_dir: Path,
    data_root: Path,
    dataset_families: list[str],
    p_max: int,
    q_max: int,
    d: int = 0,
    dataset_names: list[str] | None = None,
    seq_lens: list[int] | None = None,
    n_eval_steps: int = 10,
    n_jobs: int = 8,
    force: bool = False,
):
    eval_ts = datetime.now().strftime("%Y_%m%d_%H%M")
    orders = [(p, q) for p in range(p_max + 1) for q in range(q_max + 1)]

    target_datasets = [
        ds for ds in _DATASET_CSV_MAP
        if _TOP_DATASET[ds] in dataset_families
        and (dataset_names is None or ds in dataset_names)
        and (dataset_names is not None or ds not in _DEFAULT_SKIP)
    ]

    for dataset_name in target_datasets:
        cfg = _DATASET_CSV_MAP[dataset_name]
        top_dataset = _TOP_DATASET[dataset_name]

        print(f"\n{'=' * 70}\nDataset: {dataset_name}\n{'=' * 70}", flush=True)

        csv_path = data_root / cfg.csv_rel
        if not csv_path.exists():
            print(f"  [skip] CSV not found: {csv_path}")
            continue

        from utils.tools import simplex_project_observations_np  # parent-only
        raw = pd.read_csv(csv_path).iloc[:, cfg.n_skip:].values.astype(float)
        n_rows, F = raw.shape
        # Simplex-project observation rows; unobserved rows stay NaN and are
        # never filled — the Kalman filter consumes them directly.
        series = simplex_project_observations_np(raw)
        obs_rows = np.where(~np.isnan(series).any(axis=1))[0]
        print(f"  CSV: {cfg.csv_rel}")
        print(f"  grid rows={n_rows}  taxa={F}  observed rows={len(obs_rows)} "
              f"({len(obs_rows) / n_rows:.3f})", flush=True)

        pairs = _SEQ_PRED_BY_TOP.get(top_dataset)
        if pairs is None:
            print(f"  [warn] no neural seq_pred list for family '{top_dataset}'")
            continue
        if seq_lens is not None:
            pred_lens = sorted({p for _, p in pairs})
            pairs = [(s, p) for s in seq_lens for p in pred_lens]

        for seq_len, pred_len in pairs:
            _run_cell(
                series=series, n_rows=n_rows, obs_rows=obs_rows,
                dataset_name=dataset_name, cfg=cfg, top_dataset=top_dataset,
                data_root=data_root, seq_len=seq_len, pred_len=pred_len,
                orders=orders, d=d, results_dir=results_dir, eval_ts=eval_ts,
                n_eval_steps=n_eval_steps, n_jobs=n_jobs, force=force,
            )
            sys.stdout.flush()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    script_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Compute per-taxon ARMA(p,q) baselines with statsmodels "
                    "(NaN-aware; per-taxon order selection on validation skill)."
    )
    parser.add_argument("--results-dir", default=str(script_dir / "storage" / "results"))
    parser.add_argument("--data-root-dir", default=str(script_dir.parent / "Data"))
    parser.add_argument("--datasets", nargs="+",
                        default=["EastSound", "Limony", "SPOT", "moving_tongue", "Chrismas"],
                        help="Dataset family names to process")
    parser.add_argument("--dataset-names", nargs="+", default=None,
                        help="Restrict to these exact _DATASET_CSV_MAP keys")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=None,
                        help="Restrict to these seq_len values")
    parser.add_argument("--p-max", type=int, default=2, help="Max AR order (inclusive)")
    parser.add_argument("--q-max", type=int, default=2, help="Max MA order (inclusive)")
    parser.add_argument("--d", type=int, default=0,
                        help="Differencing order. 0 = ARMA (default; relative "
                             "abundances are bounded and have no unit root)")
    parser.add_argument("--n-eval-steps", type=int, default=10,
                        help="First N valid prediction timesteps to evaluate per sample")
    parser.add_argument("--n-jobs", type=int, default=8,
                        help="Parallel workers over taxa (default 8)")
    parser.add_argument("--force", action="store_true",
                        help="Recompute cells that already have results on disk")
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    data_root = Path(args.data_root_dir).resolve()

    if not results_dir.is_dir():
        print(f"ERROR: results-dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)
    if not data_root.is_dir():
        print(f"ERROR: data-root-dir not found: {data_root}", file=sys.stderr)
        sys.exit(1)

    print(f"Results dir  : {results_dir}")
    print(f"Data root    : {data_root}")
    print(f"Families     : {args.datasets}")
    print(f"Grid         : p ∈ [0,{args.p_max}] × q ∈ [0,{args.q_max}], d={args.d} "
          f"({(args.p_max + 1) * (args.q_max + 1)} orders)")
    print(f"Selection    : per-taxon, validation forecast MAE (no test data)")
    print(f"Missing data : native Kalman NaN handling (no imputation)")
    print(f"Workers      : {args.n_jobs}")

    compute_and_save_arma(
        results_dir=results_dir,
        data_root=data_root,
        dataset_families=args.datasets,
        p_max=args.p_max,
        q_max=args.q_max,
        d=args.d,
        dataset_names=args.dataset_names,
        seq_lens=args.seq_lens,
        n_eval_steps=args.n_eval_steps,
        n_jobs=args.n_jobs,
        force=args.force,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
