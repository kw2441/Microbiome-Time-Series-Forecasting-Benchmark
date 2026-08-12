"""
Compute LastValueForecast and MeanForecast baselines for every unique
(dataset_name, seq_len, pred_len) found under storage/, and write results
in the standard TSLib storage format so that create_dataset_figures.py
picks them up alongside neural model results.

Output layout (mirrors TSLib model runs):
  storage/long_term_forecast_{baseline}_{dataset}_{seq}_{pred}_Baselines/
      iter0/
          metrics.json
          pred.npy
          true.npy
          input.npy

Metric computation matches PyOmniTS's compute_baselines.py exactly:
- Only valid (non-padded) target time steps are included.
- Forward-filled steps are detected via _fwd_fill_mask() on true.npy
  (all features identical to the previous step → forward-filled).
- MAE / MSE use sum-over-valid / count-of-valid (element-wise mask).
- BrayCurtis / CosineSimilarity are computed per time step; padded steps
  become NaN (zero denominator after masking) and are excluded by nanmean.
- Pearson uses only elements at valid time steps.

Usage:
    python compute_baselines.py [--storage-dir PATH]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from utils.simplex import simplex_project_np

sys.path.insert(0, str(Path(__file__).parent))


# ---------------------------------------------------------------------------
# Known model names (used to parse storage folder names)
# ---------------------------------------------------------------------------

KNOWN_MODELS = [
    'Nonstationary_Transformer',
    'Autoformer', 'Crossformer', 'DLinear', 'FEDformer', 'Informer',
    'iTransformer', 'MICN', 'MambaSimple', 'PatchTST', 'Reformer',
    'TSMixer', 'TimeMixer', 'TimesNet', 'TimeXer', 'Transformer',
    'TimesFM', 'Moirai', 'Chronos', 'Chronos2', 'MOMENT', 'UniTS',
    'ForecastPFN', 'Lag-Llama', 'GPTSF', 'TiRex', 'Timer',
    'MeanForecast', 'LastValueForecast',
]

_SKIP_MODELS = {'MeanForecast', 'LastValueForecast'}


# ---------------------------------------------------------------------------
# Forward-fill mask
# ---------------------------------------------------------------------------

def _fwd_fill_mask(arr, prev_last=None):
    """
    Return boolean mask (n_samples, T) where True = observed step.

    A step is considered forward-filled when ALL feature values are
    identical to the previous step.
    """
    n_samples, T, _ = arr.shape
    mask = np.ones((n_samples, T), dtype=bool)
    if prev_last is not None:
        mask[:, 0] = (arr[:, 0, :] != prev_last).any(axis=-1)
    mask[:, 1:] = (arr[:, 1:, :] != arr[:, :-1, :]).any(axis=-1)
    return mask


# ---------------------------------------------------------------------------
# Masked metric computation — mirrors PyOmniTS utils/metrics.py exactly
# ---------------------------------------------------------------------------

def _compute_masked_metrics(pred, true, tru_mask_2d):
    """
    Compute metrics on valid (non-padded) target time steps only.

    pred / true    : (N, pred_len, F)
    tru_mask_2d    : (N, pred_len) bool — True = observed (valid) step

    Metric semantics match PyOmniTS metric(pred, y, y_mask) where
    y_mask is broadcast from the per-step boolean mask to (N, T, F) float.
    """
    N, T, F = pred.shape
    # Expand to (N, T, F) float mask, matching PyOmniTS's y_mask shape
    mask = tru_mask_2d[:, :, np.newaxis].astype(float)   # broadcasts over F

    # MAE — sum(|pred-true| * mask) / sum(mask)
    num_eval = mask.sum()
    mae = float(np.sum(np.abs(pred - true) * mask) / max(num_eval, 1))

    # MSE — sum((pred-true)^2 * mask) / sum(mask)
    mse = float(np.sum((pred - true) ** 2 * mask) / max(num_eval, 1))

    rmse = float(np.sqrt(mse))

    # BrayCurtis — per time step with masked features; padded steps → NaN
    p_m = pred * mask
    t_m = true * mask
    numerator   = np.sum(np.abs(p_m - t_m), axis=-1)      # (N, T)  NOTE: mask·|p-t|=|pm-tm|
    denominator = np.sum(p_m + t_m,          axis=-1)      # (N, T)
    valid_bc = denominator > 0
    bc_vals = np.where(valid_bc,
                       numerator / np.where(valid_bc, denominator, 1.0),
                       np.nan)
    # Explicitly NaN out padded steps (denominator may be non-zero if prediction
    # is non-zero while true is 0 at a padded step — safeguard)
    bc_vals[~tru_mask_2d] = np.nan
    bray_curtis = float(np.nanmean(bc_vals))

    # Pearson — flatten, select only elements at valid time steps
    mask_bool_3d = np.broadcast_to(tru_mask_2d[:, :, np.newaxis], (N, T, F))
    p_valid = pred[mask_bool_3d]
    t_valid = true[mask_bool_3d]
    if len(p_valid) >= 2 and np.std(p_valid) > 0 and np.std(t_valid) > 0:
        pearson = float(np.corrcoef(p_valid, t_valid)[0, 1])
    else:
        print('[Pearson] Skipped: fewer than 2 observations or constant signal.')
        pearson = float('nan')

    # CosineSimilarity — per time step with masked features; padded steps → NaN
    dot    = np.sum(p_m * t_m,   axis=-1)                  # (N, T)
    norm_p = np.sqrt(np.sum(p_m ** 2, axis=-1))
    norm_t = np.sqrt(np.sum(t_m ** 2, axis=-1))
    denom_cos = norm_p * norm_t
    valid_cos = denom_cos > 1e-12
    cos = np.where(valid_cos,
                   dot / np.where(valid_cos, denom_cos, 1.0),
                   np.nan)
    cos[~tru_mask_2d] = np.nan
    cosine = float(np.nanmean(cos))

    return {
        'mae': mae, 'mse': mse, 'rmse': rmse,
        'bray_curtis': bray_curtis, 'pearson': pearson, 'cosine': cosine,
    }


# ---------------------------------------------------------------------------
# Baseline prediction functions
# ---------------------------------------------------------------------------

def _mean_forecast(input_arr, inp_mask, pred_shape):
    """Mean over observed input steps, projected onto the simplex."""
    masked = np.where(inp_mask[:, :, np.newaxis], input_arr, np.nan)
    with np.errstate(all='ignore'):
        mean_val = np.nanmean(masked, axis=1)          # (N, F)
    mean_val = np.where(np.isnan(mean_val), 0.0, mean_val)
    mean_val = simplex_project_np(mean_val)
    return np.broadcast_to(mean_val[:, np.newaxis, :], pred_shape).copy()


def _last_value_forecast(input_arr, inp_mask, pred_shape):
    """Last *observed* input step per sample (falls back to physical last)."""
    n_samples, seq_len = inp_mask.shape
    has_valid = inp_mask.any(axis=1)
    last_idx = np.where(
        has_valid,
        seq_len - 1 - np.argmax(inp_mask[:, ::-1], axis=1),
        seq_len - 1,
    )
    last_val = input_arr[np.arange(n_samples), last_idx, :]
    return np.broadcast_to(last_val[:, np.newaxis, :], pred_shape).copy()


# ---------------------------------------------------------------------------
# Dataset name helpers
# ---------------------------------------------------------------------------

_VARIANT_SUFFIXES = ('_norm1', '_softmax1', '_divmean1')


def _base_dataset_name(name: str) -> str:
    """Strip mode suffixes (_norm1, _softmax1, _divmean1) from a dataset name.

    TSLib _norm1 datasets store z-score+NaN→0 values in input.npy (RevIN is
    applied before saving batch_x) while true.npy is always original-scale.
    Computing baselines from a z-score input then projecting onto the simplex
    produces nonsensical results (BrayCurtis > 1).  To match PyOmniTS, we
    compute baselines once per BASE dataset name and write results under that
    name; create_dataset_figures.py propagates to variant rows.
    """
    for suffix in _VARIANT_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _is_variant_dataset(name: str) -> bool:
    return any(name.endswith(s) for s in _VARIANT_SUFFIXES)


# ---------------------------------------------------------------------------
# Folder name parsing
# ---------------------------------------------------------------------------

def _parse_folder(folder_name):
    """
    Parse a TSLib storage folder name.
    Returns (model_name, dataset_name, seq_len, pred_len) or None.
    """
    if folder_name.startswith('long_term_forecast_'):
        remaining = folder_name[len('long_term_forecast_'):]
    elif folder_name.startswith('zero_shot_forecast_'):
        remaining = folder_name[len('zero_shot_forecast_'):]
    else:
        return None

    model_name = None
    for model in KNOWN_MODELS:
        if remaining.startswith(model + '_'):
            model_name = model
            remaining = remaining[len(model) + 1:]
            break
    if model_name is None:
        parts = remaining.split('_')
        model_name = parts[0]
        remaining = '_'.join(parts[1:])

    m = re.match(r'^(.+?)_(\d+)_(\d+)_', remaining)
    if not m:
        return None
    return model_name, m.group(1), int(m.group(2)), int(m.group(3))


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def compute_and_save_baselines(storage_dir: Path):
    seen = set()  # (base_dataset_name, seq_len, pred_len) already processed

    for exp_dir in sorted(storage_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        parsed = _parse_folder(exp_dir.name)
        if parsed is None:
            continue
        model_name, dataset_name, seq_len, pred_len = parsed

        if model_name in _SKIP_MODELS:
            continue

        # Skip variant datasets (_norm1, _softmax1, _divmean1).
        # Their input.npy is z-score + NaN→0 (RevIN was applied before saving),
        # which breaks simplex projection and _fwd_fill_mask.  Baselines are
        # computed once on the base dataset's original-scale input and the
        # result is identical because true.npy is the same across all variants.
        if _is_variant_dataset(dataset_name):
            continue

        base_name = _base_dataset_name(dataset_name)  # no-op for plain names
        key = (base_name, seq_len, pred_len)
        if key in seen:
            continue

        # Load arrays from the first iter that has both input.npy and true.npy
        iter_dirs = sorted(
            [d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith('iter')],
            key=lambda x: x.name,
        )
        input_arr = true_arr = None
        for it in iter_dirs:
            if (it / 'input.npy').exists() and (it / 'true.npy').exists():
                input_arr = np.load(it / 'input.npy')  # (N, seq_len, F)
                true_arr  = np.load(it / 'true.npy')   # (N, pred_len, F)
                break

        if input_arr is None:
            print(f"  [skip] No input.npy/true.npy for {dataset_name} {seq_len}_{pred_len}")
            continue

        seen.add(key)
        print(f"\n  Source: {exp_dir.name}")

        # Masks for observed (non-padded) steps
        inp_mask = _fwd_fill_mask(input_arr)           # (N, seq_len)
        tru_mask = _fwd_fill_mask(true_arr)            # (N, pred_len) — mask from true.npy directly

        valid_inp = float(inp_mask.mean())
        valid_tru = float(tru_mask.mean())
        print(f"  Dataset={base_name}  seq={seq_len}  pred={pred_len}  "
              f"obs_input={valid_inp:.3f}  obs_target={valid_tru:.3f}")

        pred_shape = true_arr.shape

        for baseline_name, pred_fn in [
            ('MeanForecast',      _mean_forecast),
            ('LastValueForecast', _last_value_forecast),
        ]:
            pred = pred_fn(input_arr, inp_mask, pred_shape)

            # Metrics computed on valid target steps only (matches PyOmniTS)
            metrics = _compute_masked_metrics(pred, true_arr, tru_mask)

            out_folder = (storage_dir /
                f'long_term_forecast_{baseline_name}_{base_name}_{seq_len}_{pred_len}_Baselines')
            out_iter = out_folder / 'iter0'
            out_iter.mkdir(parents=True, exist_ok=True)

            with open(out_iter / 'metrics.json', 'w') as fh:
                json.dump(metrics, fh, indent=2)
            np.save(out_iter / 'pred.npy',  pred)
            np.save(out_iter / 'true.npy',  true_arr)
            np.save(out_iter / 'input.npy', input_arr)

            print(f"  [{baseline_name}]  "
                  f"MSE={metrics['mse']:.6f}  MAE={metrics['mae']:.6f}  "
                  f"BrayCurtis={metrics['bray_curtis']:.6f}  "
                  f"Pearson={metrics['pearson']:.6f}")
            print(f"    → {out_iter}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Compute MeanForecast and LastValueForecast baselines for TSLib experiments.'
    )
    parser.add_argument(
        '--storage-dir',
        default=str(Path(__file__).parent / 'storage'),
        help='Path to TSLib storage directory (default: ./storage)',
    )
    args = parser.parse_args()

    storage_dir = Path(args.storage_dir).resolve()
    if not storage_dir.is_dir():
        print(f"ERROR: storage-dir not found: {storage_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Storage dir: {storage_dir}")
    compute_and_save_baselines(storage_dir)
    print("\nDone.")


if __name__ == '__main__':
    main()
