import os
import re
import sys
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from utils.simplex import simplex_project_np, simplex_project_observations
import matplotlib.patches as mpatches

# Site path: BENCHMARK_ROOT (repo root).
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

# --- Model category and display name mappings ---
MODEL_CATEGORIES = {
    'iTransformer': 'Transformer-based',
    'PatchTST': 'Transformer-based',
    'Crossformer': 'Transformer-based',
    'Autoformer': 'Transformer-based',
    'Nonstationary_Transformer': 'Transformer-based',
    'FEDformer': 'Transformer-based',
    'Transformer': 'Transformer-based',
    'TimeXer': 'Transformer-based',
    'TimesNet': 'CNN-based',
    'SCINet': 'CNN-based',
    'MambaSimple': 'RNN-based',
    'DLinear': 'MLP-based',
    'TSMixer': 'MLP-based',
    'MicroProphet': 'MLP-based',
    'MC_prediction': 'GNN-based',
    'Chronos2': 'Foundation',
    'Moirai': 'Foundation',
    'TimesFM': 'Foundation',
    'TiRex': 'Foundation',
    'MeanForecast': 'Baseline',
    'LastValueForecast': 'Baseline',
    'SeasonalNaive': 'Baseline',
}

# Ordered list of categories (controls the left-to-right grouping on the x-axis)
CATEGORY_ORDER = ['Transformer-based', 'CNN-based', 'RNN-based', 'MLP-based', 'Foundation', 'Baseline']

CATEGORY_COLORS = {
    'Transformer-based': '#1E88E5',   # vibrant blue
    'CNN-based': '#E63946',            # vibrant red
    'RNN-based': '#2A9D8F',            # vibrant green
    'MLP-based': '#E9C46A',            # vibrant gold
    'Foundation': '#9C27B0',           # vibrant purple
    'Baseline': '#9E9E9E',             # grey
}

MODEL_DISPLAY_NAMES = {
    'Nonstationary_Transformer': 'Stationary',
    # Both checkpoints are version 2 (amazon/chronos-2, Salesforce/moirai-2.0-R-small).
    'Chronos2': 'Chronos-2',
    'Moirai': 'Moirai-2',
}

# ── colour constants ─────────────────────────────────────────────────────────
_SET2 = sns.color_palette("Set2", 8)
BAR_COLORS  = {'Pearson (left)': '#7CB9E8', 'Cosine (left)': '#D1D9E1'}
LINE_COLORS = {'MAE (right)': '#FFD700', 'MSE (right)': _SET2[3], 'BrayCurtis (right)': _SET2[1]}
BAR_METRICS  = ['Pearson (left)', 'Cosine (left)']
LINE_METRICS = ['MAE (right)', 'MSE (right)', 'BrayCurtis (right)']
BAR_OFFSETS  = [-0.2, 0.2]
BAR_WIDTH    = 0.35

# Mapping from metric.json keys to display names
METRIC_NAME_MAP = {
    'mae': 'MAE (right)',
    'mse': 'MSE (right)',
    'rmse': 'RMSE',
    'bray_curtis': 'BrayCurtis (right)',
    'pearson': 'Pearson (left)',
    'cosine': 'Cosine (left)',
    'mape': 'MAPE',
    'mspe': 'MSPE',
}


def get_display_name(model_name):
    """Display name for a model (Nonstationary_Transformer -> Stationary)."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


_DATASET_DISPLAY_NAMES = {
    'F4_Tongue_NaN_norm1': 'moving_tongue_F4_Tongue',
    'M3_Tongue_NaN_norm1': 'moving_tongue_M3_Tongue',
}


def get_dataset_display_name(dataset_name):
    """Return a cleaned display name for a dataset (used in figure titles)."""
    if dataset_name in _DATASET_DISPLAY_NAMES:
        return _DATASET_DISPLAY_NAMES[dataset_name]
    return dataset_name.replace('_otu_table_padded', '')


def get_model_color(model_name):
    """Return the category color for a model, or grey if uncategorised."""
    category = MODEL_CATEGORIES.get(model_name)
    return CATEGORY_COLORS.get(category, '#999999')


def make_category_legend(ax, model_names):
    """Add a legend showing only the categories present among *model_names*."""
    seen = []
    for cat in CATEGORY_ORDER:
        if any(MODEL_CATEGORIES.get(m) == cat for m in model_names):
            seen.append(cat)
    handles = [mpatches.Patch(facecolor=CATEGORY_COLORS[c], edgecolor='black',
                              label=c) for c in seen]
    if handles:
        ax.legend(handles=handles, loc='upper right', fontsize=9, framealpha=0.9)


def sort_models_by_category(model_names):
    """Sort models by category, alphabetically within each; unknown models last."""
    def sort_key(m):
        cat = MODEL_CATEGORIES.get(m)
        cat_idx = CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else len(CATEGORY_ORDER)
        return (cat_idx, get_display_name(m).lower())
    return sorted(model_names, key=sort_key)


def classify_method_type(model_name):
    """True if the model is a zero-shot foundation model."""
    zero_shot_models = [
        'TimesFM', 'Moirai', 'Chronos', 'Chronos2', 'MOMENT', 'UniTS',
        'ForecastPFN', 'Lag-Llama', 'GPTSF', 'TiRex', 'Timer', 'Sundial'
    ]

    for zsm in zero_shot_models:
        if zsm.lower() in model_name.lower():
            return 'zero-shot'

    return 'fine-tuned'


_EVAL_TAG_RE = re.compile(
    r'^(eval_loss\w+_softmax\d+_simplexproj\d+)_\d{4}_\d{4}_\d{4}$'
)


def extract_results(base_path, exclude_models=None):
    """Mean, std and per-iteration values of each metric per (model, dataset, seq_pred).

    Returns a DataFrame: model_name, dataset_name, metric_name, mean, std, n_iters, method_type.
    """
    if exclude_models is None:
        exclude_models = []

    # Datasets to ignore
    ignore_datasets = ['Masked', 'Masked_Test']

    # Known model names (multi-word models first)
    known_models = [
        'Nonstationary_Transformer',
        'Autoformer', 'Crossformer', 'DLinear', 'FEDformer', 'Informer',
        'iTransformer', 'MICN', 'MambaSimple', 'MC_prediction', 'MicroProphet', 'PatchTST', 'Reformer',
        'TSMixer', 'TimeMixer', 'TimesNet', 'TimeXer', 'Transformer',
        'TimesFM', 'Moirai', 'Chronos', 'Chronos2', 'MOMENT', 'UniTS',
        'ForecastPFN', 'Lag-Llama', 'GPTSF', 'TiRex', 'Timer',
        'MeanForecast', 'LastValueForecast',
    ]

    results = []
    seen_metrics = defaultdict(lambda: defaultdict(list))  # (model, dataset, seq_pred, config_tag) -> metric -> [values]

    base_dir = Path(base_path)

    # Layout: {data}/{model_id}/{seq_len}_{pred_len}/{timestamp}/iter{N}/eval_*/metric.json
    for exp_dir in sorted(base_dir.glob('*/*/*/*')):
        if not exp_dir.is_dir():
            continue

        seq_pred = exp_dir.parent.name               # {seq_len}_{pred_len}
        model_id = exp_dir.parent.parent.name        # {model}_{data}_{variant}
        if not re.match(r'^\d+(_\d+)?$', seq_pred):  # confirm this is the seq_pred level
            continue

        # Skip seq_pred folders that disagree with model_id's _{seq_len}_{pred_len} suffix
        # (written when seq_len was rewritten mid-run).
        m_expected_sp = re.search(r'_(\d+_\d+)$', model_id)
        if m_expected_sp and seq_pred != m_expected_sp.group(1):
            continue

        # Derive model_name from model_id (model_id begins with the model name)
        model_name = None
        for model in known_models:
            if model_id == model or model_id.startswith(model + '_'):
                model_name = model
                break
        if model_name is None:
            model_name = model_id.split('_')[0]

        if model_name in exclude_models:
            continue

        # dataset_name = model_id minus the model prefix.
        dataset_name = (model_id[len(model_name) + 1:]
                        if model_id.startswith(model_name + '_') else model_id)

        # Strip a seq_pred suffix baked into model_id.
        if seq_pred and dataset_name.endswith('_' + seq_pred):
            dataset_name = dataset_name[:-(len(seq_pred) + 1)]

        if dataset_name in ignore_datasets:
            continue

        # Collect metrics from all iter folders
        iter_dirs = sorted(
            [d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith('iter')],
            key=lambda x: x.name,
        )

        for iter_dir in iter_dirs:
            # Look for eval subfolders first (encodes loss in folder name)
            eval_folders = [d for d in iter_dir.iterdir()
                            if d.is_dir()
                            and d.name.startswith('eval_')
                            and not d.name.startswith('eval_permuted_')
                            and not d.name.startswith('eval_col_permuted_')]

            if eval_folders:
                active_eval_folders = eval_folders
                # Every eval folder, so all config tags are represented.
                for eval_folder in active_eval_folders:
                    m = _EVAL_TAG_RE.match(eval_folder.name)
                    eval_config_tag = m.group(1) if m else 'eval_unknown'
                    metric_file = eval_folder / 'metric.json'
                    if not metric_file.exists():
                        continue
                    with open(metric_file, 'r') as f:
                        raw_metrics = json.load(f)
                    for raw_key, value in raw_metrics.items():
                        if value is None:
                            continue
                        if isinstance(value, float) and np.isnan(value):
                            continue
                        display_key = METRIC_NAME_MAP.get(raw_key, raw_key.upper())
                        seen_metrics[(model_name, dataset_name, seq_pred, eval_config_tag, exp_dir.name)][display_key].append(float(value))
            else:
                # Fall back to metric.json at iter level (old-style runs)
                eval_config_tag = 'eval_unknown'
                metric_file = iter_dir / 'metric.json'
                if not metric_file.exists():
                    continue
                with open(metric_file, 'r') as f:
                    raw_metrics = json.load(f)
                for raw_key, value in raw_metrics.items():
                    if value is None:
                        continue
                    if isinstance(value, float) and np.isnan(value):
                        continue
                    display_key = METRIC_NAME_MAP.get(raw_key, raw_key.upper())
                    seen_metrics[(model_name, dataset_name, seq_pred, eval_config_tag, exp_dir.name)][display_key].append(float(value))

    # Keep the latest run folder with metrics per (model, dataset, seq_pred, eval_config_tag),
    # as the PyOmniTS analysis does; stamps sort chronologically.
    _best_run: dict[tuple, tuple] = {}
    for (model_name, dataset_name, seq_pred, eval_config_tag, run_stamp), metric_dict in seen_metrics.items():
        if not any(len(v) > 0 for v in metric_dict.values()):
            continue
        key = (model_name, dataset_name, seq_pred, eval_config_tag)
        if key not in _best_run or run_stamp > _best_run[key][0]:
            _best_run[key] = (run_stamp, metric_dict)
    seen_metrics = {key: md for key, (_stamp, md) in _best_run.items()}

    # Build aggregated DataFrame
    for (model_name, dataset_name, seq_pred, eval_config_tag), metric_dict in seen_metrics.items():
        method_type = classify_method_type(model_name)
        for metric_name, values in metric_dict.items():
            if len(values) > 0:
                results.append({
                    'model_name': model_name,
                    'dataset_name': dataset_name,
                    'seq_pred': seq_pred,
                    'metric_name': metric_name,
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'n_iters': len(values),
                    'method_type': method_type,
                    'eval_config_tag': eval_config_tag,
                })

    return pd.DataFrame(results)


def _simplex_proj(data):
    """Normalise each non-NaN row to sum to 1; all-zero rows become NaN, as in micro_loader."""
    return simplex_project_observations(data)


def _forward_fill(data):
    """Fill each NaN row with the most recent non-NaN row (in-place on a copy)."""
    out = data.copy().astype(float)
    last_valid = None
    for i in range(len(out)):
        if np.isnan(out[i]).any():
            if last_valid is not None:
                out[i] = last_valid
        else:
            last_valid = out[i].copy()
    return out


# SeasonalNaive: computed by PyOmniTS' compute_baselines on its own test arrays.

_PYOMNITS_DIR = os.path.join(_BENCHMARK_ROOT, 'Irregular-Multivariate-Time-Series-Models')
_PYOMNITS_SN = None

# Excluded: no seasonal period is defined for these families.
_EXCLUDE_DATASET_FAMILIES = {'Chrismas', 'MC_Microbiome'}
_EXCLUDE_DATASET_PREFIXES = ('Chrismas', 'MC_Microbiome')


def _load_pyomnits_seasonal_naive():
    """Import PyOmniTS' compute_baselines with PyOmniTS' own `utils` package swapped in."""
    global _PYOMNITS_SN
    if _PYOMNITS_SN is not None:
        return _PYOMNITS_SN

    import types
    import importlib.util

    def _utils_keys():
        return [k for k in sys.modules if k == 'utils' or k.startswith('utils.')]

    saved = {k: sys.modules[k] for k in _utils_keys()}
    for k in saved:
        del sys.modules[k]
    old_path = list(sys.path)
    try:
        sys.path.insert(0, _PYOMNITS_DIR)
        shim = types.ModuleType('utils')
        shim.__path__ = [os.path.join(_PYOMNITS_DIR, 'utils')]
        sys.modules['utils'] = shim
        spec = importlib.util.spec_from_file_location(
            'pyomnits_compute_baselines',
            os.path.join(_PYOMNITS_DIR, 'compute_baselines.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules['pyomnits_compute_baselines'] = mod
        spec.loader.exec_module(mod)
        _PYOMNITS_SN = mod._seasonal_naive_forecast
    finally:
        sys.path[:] = old_path
        for k in _utils_keys():
            del sys.modules[k]
        sys.modules.update(saved)
    return _PYOMNITS_SN


def _pyomnits_seasonal_naive(input_x, x_mask, pred_shape, iter_dir, tsl_dataset):
    """SeasonalNaive on PyOmniTS arrays via PyOmniTS' implementation."""
    _sn = _load_pyomnits_seasonal_naive()

    cfg = {}
    cfg_path = Path(iter_dir) / 'configs.yaml'
    if cfg_path.exists():
        try:
            with open(cfg_path) as fh:
                cfg = yaml.safe_load(fh) or {}
        except Exception:
            cfg = {}

    family = next((f for f in ('EastSound', 'Limony', 'SPOT', 'moving_tongue',
                               'Chrismas', 'MC_Microbiome')
                   if str(tsl_dataset).startswith(f)), None)

    return _sn(input_x, x_mask, pred_shape, ctx={
        'family':    family,
        'root_path': cfg.get('dataset_root_path', ''),
        'file_name': cfg.get('dataset_file_name', ''),
        'seq_len':   cfg.get('seq_len'),
        'stats':     {},
    })


def _compute_metrics_for_baseline(pred, true, true_mask=None):
    """MAE, MSE, BrayCurtis, Pearson and Cosine for baseline arrays (N, pred_len, F).

    true_mask (N, pred_len) excludes unobserved target steps.
    """
    n = pred.shape[0] * pred.shape[1]
    p2 = pred.reshape(n, -1)
    t2 = true.reshape(n, -1)

    tp_valid = true_mask.reshape(n) if true_mask is not None else np.ones(n, dtype=bool)

    # Element-level arrays for MAE / MSE / Pearson (only observed target steps)
    elem_valid = np.broadcast_to(tp_valid[:, np.newaxis], p2.shape)
    pf = p2[elem_valid]
    tf = t2[elem_valid]

    mae = float(np.mean(np.abs(pf - tf))) if len(pf) > 0 else float('nan')
    mse = float(np.mean((pf - tf) ** 2))  if len(pf) > 0 else float('nan')

    # BrayCurtis: per observed time-point, then average
    num = np.abs(p2 - t2).sum(axis=1)
    den = (np.abs(p2) + np.abs(t2)).sum(axis=1)
    with np.errstate(invalid='ignore'):
        bc = np.where(den > 0, num / den, np.nan)
    bc[~tp_valid] = np.nan
    bray_curtis = float(np.nanmean(bc))

    if len(pf) >= 2 and np.std(pf) > 0 and np.std(tf) > 0:
        pearson = float(np.corrcoef(pf, tf)[0, 1])
    else:
        pearson = float('nan')

    # Cosine similarity: per observed time-point, then average
    num_cos = (p2 * t2).sum(axis=1)
    den_cos = np.linalg.norm(p2, axis=1) * np.linalg.norm(t2, axis=1)
    with np.errstate(invalid='ignore'):
        cos = np.where(den_cos > 0, num_cos / den_cos, np.nan)
    cos[~tp_valid] = np.nan
    cosine = float(np.nanmean(cos))

    return {'mae': mae, 'mse': mse, 'bray_curtis': bray_curtis,
            'pearson': pearson, 'cosine': cosine}


def _pyomnits_to_tsl_dataset_name(name: str) -> str:
    """Translate PyOmniTS dataset name (_RelAbund) to TSL naming convention (_NaN)."""
    return name.replace('_RelAbund', '_NaN')


def compute_pyomnits_baselines(pyomnits_results_dir: str) -> pd.DataFrame:
    """MeanForecast, LastValueForecast and SeasonalNaive from the PyOmniTS results.

    Dataset names are translated to TSL naming. Same columns as extract_results().
    """
    results = []
    seen = set()  # (tsl_dataset_name, seq_pred) already processed

    base_dir = Path(pyomnits_results_dir)
    # ARMA is not a source: its saved input_x is on a dense grid, not the observation list.
    _BASELINE_MODEL_NAMES = {'LastValueForecast', 'MeanForecast', 'SeasonalNaive', 'ARMA'}

    for dataset_family_dir in sorted(base_dir.iterdir()):
        if not dataset_family_dir.is_dir():
            continue
        if dataset_family_dir.name in _EXCLUDE_DATASET_FAMILIES:
            continue

        for model_dir in sorted(dataset_family_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            # Nested PyOmniTS layout: {dataset}/{model_id}/{seq_pred}/...
            model_name = (model_dir.name.split(f"_{dataset_family_dir.name}", 1)[0]
                          if f"_{dataset_family_dir.name}" in model_dir.name
                          else model_dir.name.split('_')[0])
            if model_name in _BASELINE_MODEL_NAMES:
                continue

            for model_id_dir in [model_dir]:
                if not model_id_dir.is_dir():
                    continue
                model_id = model_id_dir.name
                if model_id.startswith(model_name + '_'):
                    pyomnits_dataset = model_id[len(model_name) + 1:]
                else:
                    pyomnits_dataset = model_id
                tsl_dataset = _pyomnits_to_tsl_dataset_name(pyomnits_dataset)

                for seq_pred_dir in sorted(model_id_dir.iterdir()):
                    if not seq_pred_dir.is_dir():
                        continue
                    seq_pred = seq_pred_dir.name

                    key = (tsl_dataset, seq_pred)
                    if key in seen:
                        continue

                    # Pick the latest run folder
                    run_dirs = sorted(
                        [d for d in seq_pred_dir.iterdir() if d.is_dir()],
                        key=lambda d: d.name,
                    )
                    if not run_dirs:
                        continue
                    run_dir = run_dirs[-1]

                    # Use the first iter folder
                    iter_dirs = sorted(
                        [d for d in run_dir.iterdir()
                         if d.is_dir() and d.name.startswith('iter')],
                        key=lambda d: d.name,
                    )
                    if not iter_dirs:
                        continue
                    iter_dir = iter_dirs[0]

                    # Newest eval folder (exclude permuted variants)
                    eval_folders = sorted(
                        [d for d in iter_dir.iterdir()
                         if d.is_dir()
                         and d.name.startswith('eval_')
                         and not d.name.startswith('eval_permuted_')
                         and not d.name.startswith('eval_col_permuted_')],
                    )
                    if not eval_folders:
                        continue
                    eval_folder = eval_folders[-1]

                    x_path = eval_folder / 'input_x.npy'
                    y_path = eval_folder / 'input_y.npy'
                    if not (x_path.exists() and y_path.exists()):
                        continue

                    input_x = np.load(x_path)
                    input_y = np.load(y_path)
                    xm_path = eval_folder / 'input_x_mask.npy'
                    ym_path = eval_folder / 'input_y_mask.npy'
                    x_mask = np.load(xm_path) if xm_path.exists() else None
                    y_mask = np.load(ym_path) if ym_path.exists() else None

                    n_samples, seq_len, n_features = input_x.shape

                    # MeanForecast: mean over observed input steps projected onto simplex
                    if x_mask is not None:
                        mean_val = ((input_x * x_mask).sum(axis=1)
                                    / x_mask.sum(axis=1).clip(min=1))
                    else:
                        mean_val = input_x.mean(axis=1)
                    mean_val = simplex_project_np(mean_val)
                    pred_mean = np.broadcast_to(
                        mean_val[:, np.newaxis, :], input_y.shape
                    ).copy()

                    # LastValueForecast: last observed input step per sample
                    if x_mask is not None:
                        rev_mask = x_mask[:, ::-1, :]
                        first_in_rev = np.argmax(rev_mask, axis=1)
                        last_obs_idx = seq_len - 1 - first_in_rev
                        last_val = input_x[
                            np.arange(n_samples)[:, np.newaxis],
                            last_obs_idx,
                            np.arange(n_features)[np.newaxis, :],
                        ]
                        any_obs = x_mask.max(axis=1) > 0
                        last_val = np.where(any_obs, last_val, input_x[:, -1, :])
                    else:
                        last_val = input_x[:, -1, :]
                    pred_last = np.broadcast_to(
                        last_val[:, np.newaxis, :], input_y.shape
                    ).copy()

                    # SeasonalNaive from PyOmniTS' implementation on its own arrays.
                    pred_seasonal = _pyomnits_seasonal_naive(
                        input_x, x_mask, input_y.shape, iter_dir, tsl_dataset)

                    tru_mask = y_mask.any(axis=-1) if y_mask is not None else None

                    for baseline_name, pred in (('MeanForecast', pred_mean),
                                                ('LastValueForecast', pred_last),
                                                ('SeasonalNaive', pred_seasonal)):
                        raw_metrics = _compute_metrics_for_baseline(pred, input_y, true_mask=tru_mask)
                        for raw_key, value in raw_metrics.items():
                            if value is None or (isinstance(value, float) and np.isnan(value)):
                                continue
                            display_key = METRIC_NAME_MAP.get(raw_key, raw_key.upper())
                            results.append({
                                'model_name':   baseline_name,
                                'dataset_name': tsl_dataset,
                                'seq_pred':     seq_pred,
                                'metric_name':  display_key,
                                'mean':         value,
                                'std':          0.0,
                                'n_iters':      1,
                                'method_type':  'baseline',
                            })

                    seen.add(key)
                    print(f"  PyOmniTS baselines: dataset={tsl_dataset}  seq_pred={seq_pred}"
                          f"  (from {pyomnits_dataset})")

    return pd.DataFrame(results)


# ── colour constants ─────────────────────────────────────────────────────────

def _draw_mixed_panel(ax, df_dataset, dataset_name, label=None, fontsize=11):
    """Bars (Pearson, Cosine) on ax and lines (MAE, MSE, BrayCurtis) on a twin axis.

    Returns (ax, ax2).
    """
    model_names = sort_models_by_category(df_dataset['model_name'].unique())
    n_models = len(model_names)
    if n_models == 0:
        return ax, None

    x = np.arange(n_models)
    display_names = [get_display_name(m) for m in model_names]

    ax2 = ax.twinx()

    bar_handles = []
    # ── bars ────────────────────────────────────────────────────────────────
    for offset, bm in zip(BAR_OFFSETS, BAR_METRICS):
        means, stds = [], []
        for mn in model_names:
            row = df_dataset[(df_dataset['model_name'] == mn) &
                             (df_dataset['metric_name'] == bm)]
            if len(row) > 0:
                means.append(row['mean'].values[0])
                stds.append(row['std'].values[0])
            else:
                means.append(np.nan)
                stds.append(0.0)
        bars = ax.bar(x + offset, means, BAR_WIDTH,
                      yerr=stds,
                      capsize=4,
                      alpha=0.8,
                      color=BAR_COLORS[bm],
                      edgecolor='black',
                      linewidth=0.8,
                      error_kw={'linewidth': 1.2, 'elinewidth': 1.2, 'capthick': 1.2},
                      label=bm)
        bar_handles.append(bars)

    # ── lines ───────────────────────────────────────────────────────────────
    line_handles = []
    for lm in LINE_METRICS:
        means, stds = [], []
        for mn in model_names:
            row = df_dataset[(df_dataset['model_name'] == mn) &
                             (df_dataset['metric_name'] == lm)]
            if len(row) > 0:
                means.append(row['mean'].values[0])
                stds.append(row['std'].values[0])
            else:
                means.append(np.nan)
                stds.append(0.0)
        means = np.array(means, dtype=float)
        stds  = np.array(stds,  dtype=float)
        (line,) = ax2.plot(x, means, marker='o', linewidth=3.0,
                           markersize=6, color=LINE_COLORS[lm], label=lm)
        ax2.fill_between(x, means - stds, means + stds,
                         color=LINE_COLORS[lm], alpha=0.15)
        line_handles.append(line)

    # ── axes styling ────────────────────────────────────────────────────────
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=45, ha='right', fontsize=fontsize - 1)
    _baseline = {'MeanForecast', 'LastValueForecast', 'SeasonalNaive'}
    for tick, mn in zip(ax.get_xticklabels(), model_names):
        if mn in _baseline:
            tick.set_fontweight('bold')
    ax.set_ylabel('Pearson / Cosine', fontsize=fontsize)
    ax2.set_ylabel('MAE / MSE / BrayCurtis', fontsize=fontsize)

    ax.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax.grid(False)
    ax2.grid(False)

    display_dataset = get_dataset_display_name(dataset_name)
    title_str = display_dataset
    if label is not None:
        title_str = r"$\bf{" + label + "}$" + '  ' + display_dataset
    ax.set_title(title_str, fontsize=fontsize + 1, loc='left')

    # combined legend
    all_handles = [b[0] for b in bar_handles] + line_handles
    all_labels  = BAR_METRICS + LINE_METRICS
    ax.legend(all_handles, all_labels, fontsize=fontsize - 2,
              loc='upper left', framealpha=0.7)

    return ax, ax2


def create_mixed_metrics_plot(df_dataset, dataset_name, output_dir):
    """Single-dataset figure: Pearson/Cosine bars, MAE/MSE/BrayCurtis lines."""
    n_models = len(df_dataset['model_name'].unique())
    fig, ax = plt.subplots(figsize=(max(8, n_models * 1.2), 6))
    _draw_mixed_panel(ax, df_dataset, dataset_name, fontsize=11)
    plt.tight_layout()

    save_path = output_dir / f'{dataset_name}_metrics.pdf'
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Figure saved to: {save_path}")


def create_dataset_plots(df, dataset_name, output_base_dir):
    """Mixed-metrics plot for one dataset, all models together."""
    dataset_df = df[df['dataset_name'] == dataset_name].copy()

    if len(dataset_df) == 0:
        print(f"No data found for dataset: {dataset_name}")
        return

    dataset_dir = output_base_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    create_mixed_metrics_plot(dataset_df, dataset_name, dataset_dir)


def create_combined_metrics_figure(df, dataset_names, output_path, labels, ncols=2):
    """One mixed-metrics panel per dataset."""
    n_panels = len(dataset_names)
    nrows = (n_panels + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(9 * ncols, 6 * nrows))
    fig.subplots_adjust(wspace=0.35, hspace=0.45)

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)

    axes_flat = axes.flatten()

    for idx, (dataset_name, label) in enumerate(zip(dataset_names, labels)):
        ax = axes_flat[idx]
        dataset_df = df[df['dataset_name'] == dataset_name].copy()

        if len(dataset_df) == 0:
            ax.axis('off')
            continue

        _draw_mixed_panel(ax, dataset_df, dataset_name, label=label,
                          fontsize=10)

    for idx in range(len(dataset_names), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"Combined figure saved to: {output_path}")


def create_all_combined_figures(df, output_base_dir):
    """Combined multi-panel figures per dataset family."""
    import string

    all_datasets = df['dataset_name'].unique()
    groups = defaultdict(list)

    spot_communities = [
        'Eukaryotic', 'FreelivingProkaryotic',
        'ParticleAssociatedProkaryotic', 'PhytoplanktonChloroplast',
    ]

    for dataset in all_datasets:
        parts = dataset.split('_')

        if 'Limony' in dataset:
            family = 'Limony'
        elif dataset.startswith('EastSound'):
            family = 'EastSound'
        elif any(comm in dataset for comm in spot_communities):
            family = 'SPOT'
        elif parts[0] == 'MovingQiita':
            family = 'MovingPic'
        else:
            family = parts[0]

        groups[family].append(dataset)

    taxonomy_order = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
    spot_order = [
        'Eukaryotic', 'FreelivingProkaryotic',
        'ParticleAssociatedProkaryotic', 'PhytoplanktonChloroplast',
    ]

    for family, datasets in groups.items():
        if family == 'Limony':
            def get_level(d):
                for i, level in enumerate(taxonomy_order):
                    if level in d:
                        return i
                return 999
            datasets = sorted(datasets, key=get_level)
            ncols = 3
        elif family == 'SPOT':
            def get_community(d):
                for i, comm in enumerate(spot_order):
                    if comm in d:
                        return i
                return 999
            datasets = sorted(datasets, key=get_community)
            ncols = 2
        else:
            datasets = sorted(datasets)
            ncols = min(2, len(datasets))

        labels = list(string.ascii_uppercase[:len(datasets)])

        output_path = output_base_dir / f'{family}_combined.pdf'
        create_combined_metrics_figure(df, datasets, output_path, labels,
                                       ncols=ncols)
        print(f"  Created: {output_path}")


# ── canonical dataset naming ─────────────────────────────────────────────────
_TAXONOMY_LEVELS = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
_SPOT_COMMUNITIES = [
    'Eukaryotic', 'FreelivingProkaryotic',
    'ParticleAssociatedProkaryotic', 'PhytoplanktonChloroplast',
]


# Fill arms with their own panel ('mfill', 'nofill' are zero-shot only); fill-agnostic
# rows are duplicated across them. No tag is a substring of another.
_FILLS = ('ffill', 'zfill', 'mfill', 'nofill')


def _detect_fill(name):
    """Return 'ffill', 'zfill', 'mfill', 'nofill', or None (fill-agnostic)."""
    for fill in _FILLS:
        if fill in name:
            return fill
    return None


def _parse_dataset(name):
    """Return (family, key) for a microbiome dataset name, or None.

    key is the panel within a family (taxonomic level, SPOT community, tongue
    subject), or '' for single-panel families.
    """
    if 'Limony' in name:
        for lvl in _TAXONOMY_LEVELS:
            if lvl in name:
                return ('Limony', lvl)
        return ('Limony', '')
    if 'Chrismas' in name:
        for lvl in _TAXONOMY_LEVELS:
            if lvl in name:
                return ('Chrismas', lvl)
        return ('Chrismas', '')
    if any(c in name for c in _SPOT_COMMUNITIES):
        for c in _SPOT_COMMUNITIES:
            if c in name:
                return ('SPOT', c)
    # Raw and canonical tongue names.
    if '_Tongue_' in name or name.startswith('MovingTongue'):
        for subj in ('F4', 'M3'):
            if subj in name:
                return ('MovingTongue', subj)
        return ('MovingTongue', '')
    if name.startswith('EastSound'):
        return ('EastSound', '')
    if name.startswith('MovingQiita') or name.startswith('MovingPic'):
        return ('MovingPic', '')
    return None


_VARIANTS = ('revin1', 'mrevin1')

# Baselines and zero-shot models run no RevIN; they belong in every variant panel.
_BASELINE_NAMES = {'LastValueForecast', 'MeanForecast', 'SeasonalNaive'}


def _detect_variant(name):
    """Return the RevIN variant token in a dataset name, or None if variant-agnostic."""
    for suffix, token in (('_mrevin1', 'mrevin1'),
                          ('_revin0', 'revin0'),
                          ('_revin1', 'revin1'),
                          ('_norm1', 'revin1')):      # legacy spelling of _revin1
        if name.endswith(suffix):
            return token
    return None


def _canonical_name(family, key, fill, variant='revin1'):
    """Build the canonical dataset name '{family}_{key}_{fill}_{variant}'."""
    parts = [family]
    if key:
        parts.append(key)
    parts.extend([fill, variant])
    return '_'.join(parts)


def _canonicalize_datasets(df):
    """Rename microbiome datasets to '{family}_{key}_{fill}_{variant}'.

    Fill-agnostic rows are duplicated into every fill panel and variant-agnostic
    rows (baselines, zero-shot) into every variant panel.
    """
    out_rows = []
    for _, row in df.iterrows():
        parsed = _parse_dataset(row['dataset_name'])
        if parsed is None:
            out_rows.append(row)
            continue
        family, key = parsed
        fill = _detect_fill(row['dataset_name'])
        variant = _detect_variant(row['dataset_name'])
        if row['model_name'] in _BASELINE_NAMES or \
                classify_method_type(row['model_name']) == 'zero-shot':
            variant = None
        fills = [fill] if fill is not None else list(_FILLS)
        variants = [variant] if variant is not None else list(_VARIANTS)
        for f in fills:
            for v in variants:
                r = row.copy()
                r['dataset_name'] = _canonical_name(family, key, f, v)
                out_rows.append(r)

    out = pd.DataFrame(out_rows).reset_index(drop=True)
    subset = [c for c in ['model_name', 'dataset_name', 'seq_pred',
                          'metric_name', 'eval_config_tag'] if c in out.columns]
    if subset:
        out = out.drop_duplicates(subset=subset).reset_index(drop=True)
    return out


def create_variant_figures(df, output_base_dir, variants=_VARIANTS):
    """Combined figures for each RevIN variant ('revin1', 'mrevin1'), one per fill."""
    import string

    df = _canonicalize_datasets(df)

    # Group by (family, fill, variant); each group becomes one combined figure.
    groups = defaultdict(list)
    for dataset in sorted(df['dataset_name'].unique()):
        variant = next((v for v in variants if dataset.endswith('_' + v)), None)
        if variant is None:
            continue
        parsed = _parse_dataset(dataset)
        if parsed is None:
            continue
        family, _key = parsed
        fill = _detect_fill(dataset)
        groups[(family, fill, variant)].append(dataset)

    if not groups:
        print(f"No datasets found for variants {list(variants)}.")
        return

    def _level_index(d, _order=_TAXONOMY_LEVELS):
        for i, level in enumerate(_order):
            if level in d:
                return i
        return 999

    def _community_index(d, _order=_SPOT_COMMUNITIES):
        for i, comm in enumerate(_order):
            if comm in d:
                return i
        return 999

    print(f"\nCreating combined figures for variants {list(variants)}...")
    for (family, fill, variant), datasets in groups.items():
        if family == 'Limony':
            datasets = sorted(datasets, key=_level_index)
            ncols = 3
        elif family == 'Chrismas':
            datasets = sorted(datasets, key=_level_index)
            ncols = 2
        elif family == 'SPOT':
            datasets = sorted(datasets, key=_community_index)
            ncols = 2
        elif family == 'MovingTongue':
            # F4 before M3
            datasets = sorted(datasets, key=lambda d: (0 if 'F4' in d else 1))
            ncols = 2
        else:
            datasets = sorted(datasets)
            ncols = min(2, len(datasets))

        labels = list(string.ascii_uppercase[:len(datasets)])

        fill_tag = f'_{fill}' if fill else ''
        output_path = output_base_dir / f'{family}{fill_tag}_{variant}_combined.pdf'
        create_combined_metrics_figure(df, datasets, output_path, labels,
                                       ncols=ncols)
        print(f"  Created: {output_path}")


# Kept so existing callers and any external scripts keep working.
create_revin1_figures = create_variant_figures


def _base_dataset_name(name: str) -> str:
    """Strip transformation suffixes (_revin0/_revin1/_mrevin1/_norm1, _softmax1)."""
    for suffix in ('_mrevin1', '_revin0', '_revin1', '_norm1', '_softmax1'):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze forecasting results.")
    parser.add_argument(
        '--config-tag', type=str, default=None,
        help='Override the auto-detected config tag, e.g. eval_lossbray_curtis_softmax0_simplexproj1. '
             'Only needed when auto-detection is ambiguous or results are from old-style runs.',
    )
    parser.add_argument(
        '--pyomnits-results-dir', type=str,
        default=_BENCHMARK_ROOT + '/Irregular-Multivariate-Time-Series-Models/storage/results',
        help='Path to Irregular-Multivariate-Time-Series-Models results directory used for baseline computation. '
             'Set to empty string to skip.',
    )
    parser.add_argument(
        '--results-dir', type=str,
        default=_BENCHMARK_ROOT + '/Regular-Multivariate-Time-Series-Models/storage',
        help='Path to the top-level storage directory containing experiment folders.',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=_BENCHMARK_ROOT + '/Regular-Multivariate-Time-Series-Models/analysis_results',
        help='Base output directory for figures and CSV summaries.',
    )
    parser.add_argument(
        '--exclude-models', type=str, default='MICN',
        help='Comma-separated list of model names to exclude. Default: MICN',
    )
    parser.add_argument(
        '--overwrite', action='store_true',
        help='Rebuild the output directory from scratch: results_summary.csv is replaced by '
             'the current scan only, and all existing PDFs are deleted before figures are '
             'redrawn. Rows for datasets no longer present under --results-dir are DROPPED. '
             'Off by default — normally existing results are merged with, not replaced by, '
             'the new scan.',
    )
    args = parser.parse_args()

    # Merge into existing analysis_results by default.
    incremental = not args.overwrite

    exclude_models = [m.strip() for m in args.exclude_models.split(',') if m.strip()]

    base_results_dir = args.results_dir
    output_root = Path(args.output_dir)

    print("=" * 80)
    print("EXTRACTING RESULTS")
    print("=" * 80)
    print(f"Storage directory: {base_results_dir}")
    print(f"Excluding models: {', '.join(exclude_models)}")

    df = extract_results(base_results_dir, exclude_models=exclude_models)

    # Drop excluded datasets where every scanned row passes.
    if len(df) > 0:
        n_before = len(df)
        df = df[~df['dataset_name'].astype(str)
                  .str.startswith(_EXCLUDE_DATASET_PREFIXES)].reset_index(drop=True)
        if len(df) < n_before:
            print(f"  Excluded datasets ({', '.join(sorted(_EXCLUDE_DATASET_FAMILIES))}): "
                  f"{n_before - len(df)} rows dropped")

    if len(df) == 0:
        print("No results found!")
        return


    # Skip naive baselines already computed (SeasonalNaive is computed with the others).
    _MEAN_LAST_NAMES = {'LastValueForecast', 'MeanForecast', 'SeasonalNaive'}
    existing_baseline_keys = set(
        zip(
            df.loc[df['model_name'] == 'SeasonalNaive', 'dataset_name'],
            df.loc[df['model_name'] == 'SeasonalNaive', 'seq_pred'],
        )
    )
    if existing_baseline_keys:
        print(f"\nBaselines already present for {len(existing_baseline_keys)} "
              f"(dataset, seq_pred) pair(s) — skipping inline computation for those.")

    # Compute baselines from PyOmniTS (preferred source — uses same test arrays)
    if args.pyomnits_results_dir and os.path.exists(args.pyomnits_results_dir):
        print("\nComputing baseline metrics from PyOmniTS...")
        df_pyomnits = compute_pyomnits_baselines(args.pyomnits_results_dir)
        if len(df_pyomnits) > 0:
            df_pyomnits = df_pyomnits[~df_pyomnits.apply(
                lambda r: (r['dataset_name'], r['seq_pred']) in existing_baseline_keys,
                axis=1,
            )].reset_index(drop=True)
            if len(df_pyomnits) > 0:
                df = pd.concat([df, df_pyomnits], ignore_index=True)
                # Register exact and base names.
                for ds, sp in zip(df_pyomnits['dataset_name'], df_pyomnits['seq_pred']):
                    existing_baseline_keys.add((ds, sp))
                    existing_baseline_keys.add((_base_dataset_name(ds), sp))
                print(f"  PyOmniTS baseline rows added: {len(df_pyomnits)}")
            else:
                print("  All PyOmniTS baselines already present — skipped.")
    else:
        print(f"\n[info] PyOmniTS results dir not found — skipping PyOmniTS baselines.")

    # Baselines come from PyOmniTS only.

    # Baseline rows are duplicated into both fills during canonicalisation.

    # Baselines and zero-shot models (tag eval_unknown) join every eval_config_tag group.
    is_baseline     = df['model_name'].isin(_BASELINE_NAMES)
    is_zero_shot    = df['model_name'].apply(
        lambda m: classify_method_type(m) == 'zero-shot')
    always_df       = df[is_baseline | is_zero_shot].copy()

    if 'eval_config_tag' in df.columns:
        found_tags = sorted(
            df.loc[~is_baseline & ~is_zero_shot, 'eval_config_tag'].dropna().unique())
    else:
        found_tags = ['eval_unknown']
    # Fall back to eval_unknown if the only data present is tag-agnostic.
    if not found_tags:
        found_tags = ['eval_unknown']

    tags_to_process = [args.config_tag] if args.config_tag else found_tags
    print(f"\nConfig tags to process: {tags_to_process}")

    for tag in tags_to_process:
        print(f"\n{'='*80}")
        print(f"Config tag: {tag}")
        print(f"{'='*80}")

        if 'eval_config_tag' in df.columns:
            tag_models = df[~is_baseline & ~is_zero_shot
                            & (df['eval_config_tag'] == tag)].copy()
        else:
            tag_models = df[~is_baseline & ~is_zero_shot].copy()
        tag_df = pd.concat([tag_models, always_df], ignore_index=True)

        output_base_dir = output_root / tag
        output_base_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_base_dir / 'results_summary.csv'

        # seq_pred values from this scan; only these are redrawn in merge mode.
        scanned_seq_preds = sorted(tag_df['seq_pred'].dropna().unique()) \
            if 'seq_pred' in tag_df.columns else []

        if incremental and csv_path.exists():
            old_df = pd.read_csv(csv_path)
            key = ['model_name', 'dataset_name', 'seq_pred', 'metric_name']
            missing = [c for c in key
                       if c not in old_df.columns or c not in tag_df.columns]
            if missing:
                print(f"  [warn] incremental merge not possible (missing columns "
                      f"{missing}) — overwriting {csv_path}")
            else:
                n_old = len(old_df)
                # keep='last' → freshly scanned rows win over stored ones.
                tag_df = (pd.concat([old_df, tag_df], ignore_index=True)
                            .drop_duplicates(subset=key, keep='last')
                            .reset_index(drop=True))
                print(f"  Incremental merge: {n_old} existing + {len(scanned_seq_preds)} "
                      f"scanned seq_pred → {len(tag_df)} rows ({len(tag_df) - n_old:+d})")

        # Drop excluded datasets again after the merge.
        tag_df = tag_df[~tag_df['dataset_name'].astype(str)
                          .str.startswith(_EXCLUDE_DATASET_PREFIXES)].reset_index(drop=True)

        tag_df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")

        print(f"\nDatasets found: {sorted(tag_df['dataset_name'].unique())}")
        print(f"Models found:   {sorted(tag_df['model_name'].unique())}")
        if 'method_type' in tag_df.columns:
            print(f"Method types:   {sorted(tag_df['method_type'].dropna().unique())}")

        print("\n" + "=" * 80)
        print("RESULTS SUMMARY")
        print("=" * 80)
        print(tag_df.to_string(index=False))

        seq_preds = sorted(sp for sp in tag_df['seq_pred'].unique() if sp is not None) \
            if 'seq_pred' in tag_df.columns else [None]
        if incremental and scanned_seq_preds:
            n_total = len(seq_preds)
            seq_preds = [s for s in seq_preds if s in set(scanned_seq_preds)]
            print(f"\nIncremental: redrawing {len(seq_preds)} of {n_total} "
                  f"seq_pred value(s): {seq_preds}")
        else:
            print(f"\nFound {len(seq_preds)} seq_pred value(s): {seq_preds}")

        for seq_pred in seq_preds:
            if seq_pred is not None:
                seq_df = tag_df[tag_df['seq_pred'] == seq_pred].copy()
                seq_output_dir = output_base_dir / seq_pred
            else:
                seq_df = tag_df.copy()
                seq_output_dir = output_base_dir
            seq_output_dir.mkdir(parents=True, exist_ok=True)

            # Figures of datasets absent from this scan are kept unless --overwrite.
            if args.overwrite:
                stale_pdfs = list(seq_output_dir.rglob('*.pdf'))
                for pdf in stale_pdfs:
                    pdf.unlink()
                if stale_pdfs:
                    print(f"  Removed {len(stale_pdfs)} stale PDF(s) from {seq_output_dir}")

            seq_csv_path = seq_output_dir / 'results_summary.csv'
            seq_df.to_csv(seq_csv_path, index=False)
            print(f"\nResults for seq_pred={seq_pred} saved to: {seq_csv_path}")

            print(f"\n{'=' * 80}")
            print(f"CREATING _revin1 COMBINED FIGURES for seq_pred={seq_pred}")
            print("=" * 80)
            create_revin1_figures(seq_df, seq_output_dir)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print(f"All results saved in: {output_root}")
    print("=" * 80)


if __name__ == '__main__':
    main()
