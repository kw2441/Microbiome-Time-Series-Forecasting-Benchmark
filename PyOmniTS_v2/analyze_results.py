import os
import re
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))
from utils.metrics import metric as compute_metrics
from utils.tools import simplex_project_np

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Time-Series-Library/ and PyOmniTS_v2/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

_EVAL_TAG_RE = re.compile(
    r'^(eval_loss\w+_softmax\d+_simplexproj\d+)_\d{4}_\d{4}_\d{4}$'
)

# Data-quality filter: for these models, ignore stale run folders dated before
# the cutoff under the given config tag (run-folder names are timestamped
# YYYY_MMDD_HHMM, so string comparison is chronological).
_STALE_RUN_FILTERS = [
    {
        'models': {'GraFITi', 'HyperIMTS'},
        'tag': 'eval_lossBrayCurtisLoss_softmax0_simplexproj1',
        'min_run_folder': '2026_0628',
    },
]


def _is_stale_run(model_name: str, run_dir: Path) -> bool:
    """True if this run folder should be ignored per _STALE_RUN_FILTERS."""
    for flt in _STALE_RUN_FILTERS:
        if model_name in flt['models'] and run_dir.name < flt['min_run_folder']:
            if _run_dir_eval_tag(run_dir) == flt['tag']:
                return True
    return False


def _run_dir_eval_tag(run_dir: Path) -> str:
    """Return the eval_config_tag for a run directory by peeking at its iter folders."""
    tags: set[str] = set()
    for iter_dir in run_dir.iterdir():
        if not iter_dir.is_dir() or not iter_dir.name.startswith('iter'):
            continue
        eval_folders = [d for d in iter_dir.iterdir()
                        if d.is_dir()
                        and d.name.startswith('eval_')
                        and not d.name.startswith('eval_permuted_')
                        and not d.name.startswith('eval_col_permuted_')]
        if eval_folders:
            m = _EVAL_TAG_RE.match(sorted(eval_folders)[-1].name)
            tags.add(m.group(1) if m else 'eval_unknown')
    return sorted(tags)[0] if tags else 'eval_unknown'


def _canonicalize_variant(name: str) -> str:
    """Rewrite the legacy '_norm1' variant suffix to the canonical '_revin1'.

    Both spell the same thing: a run with --revin 1. PyOmniTS wrote '_norm1' until
    the naming was unified with the TSLib arm, so 242 existing result directories
    still carry it. Normalising here keeps old and new results in one panel and
    means nothing downstream has to know about the old spelling.
    """
    if name.endswith('_norm1'):
        return name[:-len('_norm1')] + '_revin1'
    return name.replace('_norm1_', '_revin1_')


def extract_results(base_path):
    """
    Extract mean, std, and individual values from results across iterations.

    Directory structure:
      {model_id}/{seq_pred}/{timestamp}/iter{N}/eval_{ts}/metric.json

    When multiple timestamp folders exist for a (model_id, seq_pred) pair, they are
    grouped by eval_config_tag and the latest run per tag is used. This ensures a
    model re-run under a different config does not shadow its results under a prior
    config.

    Returns:
        DataFrame with columns: model_name, model_id, model, dataset_name,
        seq_pred, metric_name, mean, std, values, n_iters, run_folder,
        eval_config_tag
    """
    results = []

    base_dir = Path(base_path)

    for model_dir in base_dir.iterdir():
        if not model_dir.is_dir():
            continue

        # Route: {dataset}/{model_id}/{seq_pred}/...  (model_name level removed)
        model_name = (model_dir.name.split(f"_{base_dir.name}", 1)[0]
                      if f"_{base_dir.name}" in model_dir.name
                      else model_dir.name.split('_')[0])

        for model_id_dir in [model_dir]:
            if not model_id_dir.is_dir():
                continue

            model_id = model_id_dir.name

            if model_id.startswith(model_name + '_'):
                dataset_name = model_id[len(model_name) + 1:]
                model = model_name
            else:
                model = model_name
                dataset_name = model_id

            # '_norm1' is the legacy spelling of '_revin1' -- the same --revin 1 runs,
            # named before both pipelines standardised on '_revin1'. Canonicalise on
            # read so result directories written under either spelling land in the
            # same panel, instead of every downstream check having to know both.
            dataset_name = _canonicalize_variant(dataset_name)

            for seq_pred_dir in model_id_dir.iterdir():
                if not seq_pred_dir.is_dir():
                    continue

                seq_pred = seq_pred_dir.name

                # Group run folders by eval_config_tag; use latest per tag.
                run_dirs = sorted(
                    [d for d in seq_pred_dir.iterdir()
                     if d.is_dir() and not _is_stale_run(model_name, d)],
                    key=lambda d: d.name,
                )
                if not run_dirs:
                    continue

                # latest_per_tag: tag -> most recent run_dir (last wins in sorted order)
                latest_per_tag: dict[str, Path] = {}
                for run_dir in run_dirs:
                    tag = _run_dir_eval_tag(run_dir)
                    latest_per_tag[tag] = run_dir

                for eval_config_tag, run_dir in latest_per_tag.items():
                    iter_metrics: dict[str, list] = defaultdict(list)

                    for iter_dir in run_dir.iterdir():
                        if not iter_dir.is_dir() or not iter_dir.name.startswith('iter'):
                            continue

                        eval_folders = [d for d in iter_dir.iterdir()
                                        if d.is_dir()
                                        and d.name.startswith('eval_')
                                        and not d.name.startswith('eval_permuted_')
                                        and not d.name.startswith('eval_col_permuted_')]

                        if eval_folders:
                            eval_folder = sorted(eval_folders)[-1]
                            metric_file = eval_folder / 'metric.json'

                            if metric_file.exists():
                                with open(metric_file, 'r') as f:
                                    metrics = json.load(f)
                                    for metric_name, value in metrics.items():
                                        iter_metrics[metric_name].append(value)

                    for metric_name, values in iter_metrics.items():
                        if len(values) > 0:
                            results.append({
                                'model_name':      model_name,
                                'model_id':        model_id,
                                'model':           model,
                                'dataset_name':    dataset_name,
                                'seq_pred':        seq_pred,
                                'metric_name':     metric_name,
                                'mean':            np.mean(values),
                                'std':             np.std(values),
                                'values':          values,
                                'n_iters':         len(values),
                                'run_folder':      run_dir.name,
                                'eval_config_tag': eval_config_tag,
                            })

    return pd.DataFrame(results)


# ── colour constants ────────────────────────────────────────────────────────
_SET2 = sns.color_palette("Set2", 8)
BAR_COLORS  = {'Pearson': '#7CB9E8', 'Cosine': '#D1D9E1'}  # light blue, light grey
LINE_COLORS = {'MAE': '#FFD700', 'MSE': _SET2[3], 'BrayCurtis': _SET2[1]}  # yellow, orange, pink
BAR_METRICS  = ['Pearson', 'Cosine']
LINE_METRICS = ['MAE', 'MSE', 'BrayCurtis']
BAR_LABELS   = ['Pearson (left)', 'Cosine (left)']
LINE_LABELS  = ['MAE (right)', 'MSE (right)', 'BrayCurtis (right)']
BAR_OFFSETS  = [-0.2, 0.2]   # x-offsets within each model slot
BAR_WIDTH    = 0.35


def _draw_mixed_panel(ax, df_dataset, dataset_name, label=None, fontsize=11):
    """
    Draw bars (Pearson, Cosine) on *ax* (left y-axis) and lines (MAE, MSE,
    BrayCurtis) on a twinx right y-axis.  Returns (ax, ax2, handles, labels)
    for legend construction.
    """
    _baselines = {'LastValueForecast', 'MeanForecast', 'SeasonalNaive', 'ARMA'}
    all_models = df_dataset['model_name'].unique()
    non_baseline = sorted(m for m in all_models if m not in _baselines)
    baseline_sorted = sorted(m for m in all_models if m in _baselines)
    model_names = non_baseline + baseline_sorted
    n_models = len(model_names)
    x = np.arange(n_models)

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
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=fontsize - 1)
    for tick, mn in zip(ax.get_xticklabels(), model_names):
        if mn in _baselines:
            tick.set_fontweight('bold')
    ax.set_ylabel('Pearson / Cosine', fontsize=fontsize)
    ax2.set_ylabel('MAE / MSE / BrayCurtis', fontsize=fontsize)

    ax.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax.grid(False)
    ax2.grid(False)

    title_str = dataset_name
    if label is not None:
        title_str = r"$\bf{" + label + "}$" + '  ' + dataset_name
    ax.set_title(title_str, fontsize=fontsize + 1, loc='left')

    all_handles = [b[0] for b in bar_handles] + line_handles
    all_labels  = BAR_LABELS + LINE_LABELS
    ax.legend(all_handles, all_labels, fontsize=fontsize - 2,
              loc='upper left', framealpha=0.7)

    return ax, ax2



def create_combined_metrics_figure(df, dataset_names, output_path, labels, ncols=2):
    """
    Multi-panel figure: one mixed-metrics panel per dataset.
    """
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

        _draw_mixed_panel(ax, dataset_df, dataset_name, label=label, fontsize=10)

    for idx in range(len(dataset_names), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"Combined figure saved to: {output_path}")


def create_all_combined_figures(df, output_base_dir, softmax_tag=''):
    """
    Create combined figures for EastSound_RelAbund and Limony_standard_RelAbund only.
    """
    import string

    all_datasets = df['dataset_name'].unique()
    groups = defaultdict(list)

    for dataset in all_datasets:
        parts = dataset.split('_')

        if dataset.startswith('EastSound'):
            family = 'EastSound'
            transform = '_'.join(parts[1:])
        elif dataset.startswith('Limony'):
            family = 'Limony'
            if dataset.endswith('standard_RelAbund'):
                transform = 'standard_RelAbund'
            else:
                transform = parts[-1]
        elif dataset.startswith('SPOT'):
            family = 'SPOT'
            transform = parts[-1]
        elif dataset.endswith('_Tongue_RelAbund'):
            family = 'moving_tongue'
            transform = 'Tongue_RelAbund'
        else:
            family = parts[0]
            transform = parts[-1] if len(parts) > 1 else 'default'

        groups[(family, transform)].append(dataset)

    taxonomy_order = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
    spot_order = ['Eukaryotic', 'FreelivingProkaryotic', 'ParticleAssociatedProkaryotic', 'PhytoplanktonChloroplast']

    allowed_groups = [
        ('EastSound', 'RelAbund'),
        ('EastSound', 'RelAbund_permuted'),
        ('Limony', 'standard_RelAbund'),
        ('SPOT', 'RelAbund'),
        ('moving_tongue', 'Tongue_RelAbund'),
    ]

    for (family, transform), datasets in groups.items():
        if (family, transform) not in allowed_groups:
            continue

        if family == 'EastSound':
            datasets = sorted(datasets)
            ncols = 1
        elif family == 'Limony':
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
        elif family == 'moving_tongue':
            datasets = sorted(datasets)
            ncols = 2
        else:
            datasets = sorted(datasets)
            ncols = 2

        labels = list(string.ascii_uppercase[:len(datasets)])
        output_path = output_base_dir / f'{family}_{transform}_combined{softmax_tag}.pdf'
        create_combined_metrics_figure(df, datasets, output_path, labels, ncols=ncols)
        print(f"  Created: {output_path}")


def _load_test_arrays_via_data_provider(configs_path: Path):
    """
    When input_x.npy/input_y.npy are absent (save_arrays=0), reconstruct the test
    split from the original dataset file using the stored configs.yaml.

    Returns (input_x, input_y, x_mask, y_mask) as numpy arrays, or None on failure.
    """
    import torch
    import yaml as _yaml

    try:
        with open(configs_path) as fh:
            cfg_dict = _yaml.safe_load(fh) or {}
    except Exception as e:
        print(f"  [warn] Cannot read {configs_path}: {e}")
        return None

    try:
        from utils.ExpConfigs import ExpConfigs
        known = set(ExpConfigs.__dataclass_fields__)
        filtered = {k: v for k, v in cfg_dict.items() if k in known}
        # Override fields that must not affect data loading
        filtered.update({
            'save_arrays': 0, 'save_cache_arrays': 0, 'save_split_arrays': 0,
            'test_all': 0, 'test_dataset_statistics': 0, 'test_flop': 0,
            'test_gpu_memory': 0, 'test_train_time': 0,
            'permute_test_input': 0, 'permute_feature_test_input': 0,
            'randomize_test_input': 0,
            'wandb': 0, 'sweep': 0, 'num_workers': 0,
        })
        configs = ExpConfigs(**filtered)
    except Exception as e:
        print(f"  [warn] Cannot reconstruct ExpConfigs from {configs_path}: {e}")
        return None

    try:
        from data.data_provider.data_factory import data_provider
        _, loader = data_provider(configs, 'test')

        xs, ys, x_masks, y_masks = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                xs.append(batch['x'].cpu().numpy())
                ys.append(batch['y'].cpu().numpy())
                if 'x_mask' in batch:
                    x_masks.append(batch['x_mask'].cpu().numpy())
                if 'y_mask' in batch:
                    y_masks.append(batch['y_mask'].cpu().numpy())

        input_x = np.concatenate(xs, axis=0)
        input_y = np.concatenate(ys, axis=0)
        x_mask  = np.concatenate(x_masks, axis=0) if x_masks else None
        y_mask  = np.concatenate(y_masks, axis=0) if y_masks else None
        return input_x, input_y, x_mask, y_mask
    except Exception as e:
        print(f"  [warn] data_provider loading failed ({configs_path}): {e}")
        return None


def _seasonal_naive_forecast(input_x, x_mask, pred_shape):
    """
    SeasonalNaive: predict by repeating the last pred_len actually-observed values
    from the input window in chronological order, simplex-normalised per timestep.
    """
    n_samples, seq_len, n_features = input_x.shape
    pred_len = pred_shape[1]
    pred = np.empty((n_samples, pred_len, n_features))

    for i in range(n_samples):
        if x_mask is not None:
            row_obs = x_mask[i].any(axis=-1)
            obs_idx = np.where(row_obs)[0]
        else:
            obs_idx = np.arange(seq_len)
        if len(obs_idx) == 0:
            obs_idx = np.arange(seq_len)

        if len(obs_idx) >= pred_len:
            selected = obs_idx[-pred_len:]
        else:
            pad = np.full(pred_len - len(obs_idx), obs_idx[0])
            selected = np.concatenate([pad, obs_idx])

        pred[i] = input_x[i, selected, :]

    return simplex_project_np(pred)


def compute_baseline_metrics(base_path):
    """
    Compute MeanForecast, LastValueForecast, and SeasonalNaive baselines for each
    unique (dataset_name, seq_pred) combination found under base_path.

    Uses the latest timestamp folder per (dataset_name, seq_pred).

    When input_x.npy/input_y.npy are absent (save_arrays=0), falls back to loading
    test data directly from the original dataset via data_provider + configs.yaml.

    Returns a DataFrame with the same columns as extract_results().
    """
    results = []
    seen = set()

    base_dir = Path(base_path)

    _BASELINE_MODEL_NAMES = {'LastValueForecast', 'MeanForecast', 'ARMA'}

    for model_dir in sorted(base_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        # Route: {dataset}/{model_id}/{seq_pred}/...  (model_name level removed)
        model_name = (model_dir.name.split(f"_{base_dir.name}", 1)[0]
                      if f"_{base_dir.name}" in model_dir.name
                      else model_dir.name.split('_')[0])
        # Skip stored baseline / ARMA output directories
        if model_name in _BASELINE_MODEL_NAMES:
            continue

        for model_id_dir in [model_dir]:
            if not model_id_dir.is_dir():
                continue
            model_id = model_id_dir.name

            if model_id.startswith(model_name + '_'):
                dataset_name = model_id[len(model_name) + 1:]
            else:
                dataset_name = model_id

            for seq_pred_dir in sorted(model_id_dir.iterdir()):
                if not seq_pred_dir.is_dir():
                    continue
                seq_pred = seq_pred_dir.name

                key = (dataset_name, seq_pred)
                if key in seen:
                    continue

                # Use the latest run folder (timestamp-named, e.g. 2026_0521_1609)
                run_dirs = sorted(
                    [d for d in seq_pred_dir.iterdir() if d.is_dir()],
                    key=lambda d: d.name,
                )
                if not run_dirs:
                    continue
                run_dir = run_dirs[-1]

                # First iter folder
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
                if x_path.exists() and y_path.exists():
                    input_x = np.load(x_path)
                    input_y = np.load(y_path)
                    xm_path = eval_folder / 'input_x_mask.npy'
                    ym_path = eval_folder / 'input_y_mask.npy'
                    x_mask = np.load(xm_path) if xm_path.exists() else None
                    y_mask = np.load(ym_path) if ym_path.exists() else None
                else:
                    # save_arrays=0: load test data directly from the dataset pipeline
                    cfg_path = iter_dir / 'configs.yaml'
                    if not cfg_path.exists():
                        print(f"  [skip] No input arrays and no configs.yaml in {iter_dir}")
                        continue
                    print(f"  [info] input_x.npy missing — loading via data_provider ({cfg_path.parent.name})")
                    result = _load_test_arrays_via_data_provider(cfg_path)
                    if result is None:
                        continue
                    input_x, input_y, x_mask, y_mask = result

                n_samples, seq_len, n_features = input_x.shape

                # ── MeanForecast ──────────────────────────────────────────────
                if x_mask is not None:
                    mean_val = ((input_x * x_mask).sum(axis=1)
                                / x_mask.sum(axis=1).clip(min=1))
                else:
                    mean_val = input_x.mean(axis=1)

                mean_val = simplex_project_np(mean_val)
                pred_mean = np.broadcast_to(
                    mean_val[:, np.newaxis, :], input_y.shape
                ).copy()

                # ── LastValueForecast ─────────────────────────────────────────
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

                # ── SeasonalNaive ─────────────────────────────────────────────
                pred_seasonal = _seasonal_naive_forecast(input_x, x_mask, input_y.shape)

                # ── Compute metrics ───────────────────────────────────────────
                try:
                    m_mean     = compute_metrics(pred=pred_mean,     y=input_y, y_mask=y_mask)
                    m_last     = compute_metrics(pred=pred_last,     y=input_y, y_mask=y_mask)
                    m_seasonal = compute_metrics(pred=pred_seasonal, y=input_y, y_mask=y_mask)
                except Exception as e:
                    print(f"  [warn] Baseline metrics failed for {key}: {e}")
                    continue

                for baseline_name, m in (('MeanForecast',     m_mean),
                                         ('LastValueForecast', m_last),
                                         ('SeasonalNaive',     m_seasonal)):
                    for metric_name, value in m.items():
                        results.append({
                            'model_name':  baseline_name,
                            'model_id':    baseline_name,
                            'model':       baseline_name,
                            'dataset_name': dataset_name,
                            'seq_pred':    seq_pred,
                            'metric_name': metric_name,
                            'mean':        float(value),
                            'std':         0.0,
                            'values':      [float(value)],
                            'n_iters':     1,
                            'run_folder':  run_dir.name,
                        })

                seen.add(key)
                print(f"  Baselines computed: dataset={dataset_name}  seq_pred={seq_pred}"
                      f"  eval={eval_folder.name}")

    return pd.DataFrame(results)


def create_revin1_figures(df, output_base_dir, softmax_tag=''):
    """
    Create individual and combined figures for all _revin1 datasets.

    Legacy '_norm1' directories are canonicalised to '_revin1' on read, so both
    appear here together.
    """
    import string

    revin1_datasets = sorted(d for d in df['dataset_name'].unique()
                             if d.endswith('_revin1'))

    if not revin1_datasets:
        print("No _revin1 datasets found.")
        return

    taxonomy_order = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
    spot_order = ['Eukaryotic', 'FreelivingProkaryotic', 'ParticleAssociatedProkaryotic',
                  'PhytoplanktonChloroplast']

    groups = defaultdict(list)
    for dataset in revin1_datasets:
        parts = dataset.split('_')
        if dataset.startswith('EastSound'):
            family = 'EastSound'
            transform = '_'.join(parts[1:])
        elif dataset.startswith('Limony'):
            family = 'Limony'
            if dataset.endswith('standard_RelAbund_revin1'):
                transform = 'standard_RelAbund_revin1'
            else:
                transform = '_'.join(parts[1:])
        elif dataset.startswith('SPOT'):
            family = 'SPOT'
            if dataset.endswith('_RelAbund_revin1'):
                transform = 'RelAbund_revin1'
            else:
                transform = '_'.join(parts[1:])
        elif dataset.startswith('Chrismas'):
            family = 'Chrismas'
            if dataset.endswith('_RelAbund_revin1'):
                transform = 'RelAbund_revin1'
            else:
                transform = '_'.join(parts[1:])
        elif '_Tongue_' in dataset:
            family = 'moving_tongue'
            transform = '_'.join(parts[parts.index('Tongue'):])
        else:
            family = parts[0]
            transform = '_'.join(parts[1:]) if len(parts) > 1 else 'revin1'
        groups[(family, transform)].append(dataset)

    print("\nCreating combined _revin1 figures...")
    for (family, transform), datasets in groups.items():
        if family == 'EastSound':
            datasets = sorted(datasets)
            ncols = 1
        elif family == 'Limony':
            def _get_level(d, _order=taxonomy_order):
                for i, level in enumerate(_order):
                    if level in d:
                        return i
                return 999
            datasets = sorted(datasets, key=_get_level)
            ncols = 3
        elif family == 'SPOT':
            def _get_community(d, _order=spot_order):
                for i, comm in enumerate(_order):
                    if comm in d:
                        return i
                return 999
            datasets = sorted(datasets, key=_get_community)
            ncols = 2
        elif family == 'Chrismas':
            def _get_level(d, _order=taxonomy_order):
                for i, level in enumerate(_order):
                    if level in d:
                        return i
                return 999
            datasets = sorted(datasets, key=_get_level)
            ncols = 2
        elif family == 'moving_tongue':
            datasets = sorted(datasets)
            ncols = 2
        else:
            datasets = sorted(datasets)
            ncols = 2

        labels = list(string.ascii_uppercase[:len(datasets)])
        output_path = output_base_dir / f'{family}_{transform}_combined{softmax_tag}.pdf'
        create_combined_metrics_figure(df, datasets, output_path, labels, ncols=ncols)
        print(f"  Created: {output_path}")


def extract_pq_grid_results(results_dir, model_subdir: str) -> pd.DataFrame:
    """
    Scan all {model_subdir}/{model_id}/{seq_pred}/p{p}_q{q}/iter*/eval_*/metric.json
    and return a DataFrame with columns:
        top_dataset, dataset_name, seq_pred, p, q, metric_name, value
    Only directories matching p{int}_q{int} are included (best_p*_q* are skipped).
    model_subdir is 'ARMA' (per-taxon ARMA on disk).
    """
    base_dir = Path(results_dir)
    rows = []
    _pq_re      = re.compile(r'^p(\d+)_q(\d+)$')
    _best_pq_re = re.compile(r'^best_p(\d+)_q(\d+)$')

    for top_dir in sorted(base_dir.iterdir()):
        if not top_dir.is_dir():
            continue
        top_dataset = top_dir.name
        prefix = model_subdir + '_'   # e.g. "ARMA_"

        for model_id_dir in sorted(top_dir.iterdir()):
            if not model_id_dir.is_dir():
                continue
            # Flat layout: model_id dirs sit directly under the dataset dir (no
            # separate /ARMA/ level); select this baseline by its model prefix.
            if not model_id_dir.name.startswith(prefix):
                continue
            dataset_name = model_id_dir.name[len(prefix):]

            for seq_pred_dir in sorted(model_id_dir.iterdir()):
                if not seq_pred_dir.is_dir():
                    continue
                seq_pred = seq_pred_dir.name

                for pq_dir in sorted(seq_pred_dir.iterdir()):
                    if not pq_dir.is_dir():
                        continue
                    m = _pq_re.match(pq_dir.name)
                    if not m:
                        # Also accept best_p*_q* so heatmaps work after grid cleanup
                        m = _best_pq_re.match(pq_dir.name)
                    if not m:
                        continue
                    p, q = int(m.group(1)), int(m.group(2))

                    for iter_dir in sorted(pq_dir.iterdir()):
                        if not iter_dir.is_dir() or not iter_dir.name.startswith('iter'):
                            continue
                        eval_dirs = sorted(
                            d for d in iter_dir.iterdir()
                            if d.is_dir() and d.name.startswith('eval_')
                        )
                        if not eval_dirs:
                            continue
                        mf = eval_dirs[-1] / 'metric.json'
                        if mf.exists():
                            with open(mf) as fh:
                                metrics = json.load(fh)
                            for metric_name, value in metrics.items():
                                rows.append({
                                    'top_dataset':  top_dataset,
                                    'dataset_name': dataset_name,
                                    'seq_pred':     seq_pred,
                                    'p':            p,
                                    'q':            q,
                                    'metric_name':  metric_name,
                                    'value':        float(value),
                                })
                        break  # first iter only

    return pd.DataFrame(rows)


def create_arma_heatmaps(grid_df: pd.DataFrame, output_dir: Path,
                          primary_metric: str = 'BrayCurtis',
                          model_label: str = 'ARMA'):
    """
    Create (p,q) grid heatmap figures, one PDF per dataset family.
    Each subplot shows *primary_metric* across the order grid; the best
    cell is starred.  Families: EastSound, SPOT, Limony, moving_tongue.
    model_label is used in the figure title and output filename.
    """
    if grid_df.empty:
        print(f"  No {model_label} grid data to plot.")
        return

    taxonomy_order = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
    spot_order = ['Eukaryotic', 'FreelivingProkaryotic',
                  'ParticleAssociatedProkaryotic', 'PhytoplanktonChloroplast']

    def _family(name):
        if name.startswith('EastSound'):   return 'EastSound'
        if name.startswith('Limony'):      return 'Limony'
        if name.startswith('SPOT'):        return 'SPOT'
        if 'Tongue' in name:               return 'moving_tongue'
        return 'Other'

    def _sort_key(name, family):
        if family == 'Limony':
            for i, level in enumerate(taxonomy_order):
                if level in name:
                    return i
            return 999
        if family == 'SPOT':
            for i, comm in enumerate(spot_order):
                if comm in name:
                    return i
            return 999
        return name

    metric_df = grid_df[grid_df['metric_name'] == primary_metric].copy()
    if metric_df.empty:
        print(f"  No {model_label} grid data for metric '{primary_metric}'.")
        return

    lower_better = primary_metric in ('BrayCurtis', 'MAE', 'MSE')
    direction_label = 'lower=better' if lower_better else 'higher=better'

    families: dict[str, list[str]] = defaultdict(list)
    for ds in sorted(metric_df['dataset_name'].unique()):
        families[_family(ds)].append(ds)
    for fam in families:
        families[fam].sort(key=lambda d: _sort_key(d, fam))

    for family, ds_list in sorted(families.items()):
        n = len(ds_list)
        ncols = min(n, 4 if family == 'Limony' else 2)
        nrows = (n + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.5 * ncols, 4.2 * nrows))
        fig.suptitle(
            f'{model_label} (p, q) grid search — {family}\n'
            f'metric: {primary_metric}  ({direction_label})',
            fontsize=12, y=1.02,
        )
        fig.subplots_adjust(wspace=0.45, hspace=0.55)

        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes.reshape(1, -1)
        elif ncols == 1:
            axes = axes.reshape(-1, 1)
        axes_flat = axes.flatten()

        for idx, dataset in enumerate(ds_list):
            ax = axes_flat[idx]
            ddf = metric_df[metric_df['dataset_name'] == dataset]

            p_vals = sorted(ddf['p'].unique())
            q_vals = sorted(ddf['q'].unique())
            grid = np.full((len(q_vals), len(p_vals)), np.nan)
            for _, row in ddf.iterrows():
                pi = p_vals.index(int(row['p']))
                qi = q_vals.index(int(row['q']))
                grid[qi, pi] = row['value']

            vmin, vmax = np.nanmin(grid), np.nanmax(grid)
            if np.isclose(vmin, vmax):
                vmin, vmax = vmin - 0.01, vmax + 0.01

            # Best cell
            best_flat = int(np.nanargmin(grid) if lower_better else np.nanargmax(grid))
            best_qi, best_pi = np.unravel_index(best_flat, grid.shape)

            cmap = 'RdYlGn_r' if lower_better else 'RdYlGn'
            im = ax.imshow(grid, cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)

            span = vmax - vmin
            for qi in range(len(q_vals)):
                for pi in range(len(p_vals)):
                    val = grid[qi, pi]
                    if np.isnan(val):
                        continue
                    star = ' ★' if (qi == best_qi and pi == best_pi) else ''
                    txt_color = 'white' if abs(val - (vmin + vmax) / 2) > 0.35 * span else 'black'
                    ax.text(pi, qi, f'{val:.3f}{star}',
                            ha='center', va='center', fontsize=8,
                            fontweight='bold' if star else 'normal',
                            color=txt_color)

            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(p_vals)))
            ax.set_xticklabels([f'p={v}' for v in p_vals], fontsize=9)
            ax.set_yticks(range(len(q_vals)))
            ax.set_yticklabels([f'q={v}' for v in q_vals], fontsize=9)
            ax.set_xlabel('AR order p', fontsize=9)
            ax.set_ylabel('MA order q', fontsize=9)

            short = (dataset
                     .replace('_RelAbund', '')
                     .replace('_standard', '')
                     .replace('moving_tongue_', ''))
            ax.set_title(short, fontsize=9)

        for idx in range(len(ds_list), len(axes_flat)):
            axes_flat[idx].axis('off')

        out_path = output_dir / f'{model_label}_grid_{family}_{primary_metric}.pdf'
        plt.savefig(out_path, format='pdf', dpi=150, bbox_inches='tight',
                    pad_inches=0.15)
        plt.close()
        print(f"    {out_path.name}")


def _base_dataset_name(name: str) -> str:
    """Strip mode suffixes (_revin1/_norm1, _softmax1, …), keeping only up to _RelAbund."""
    marker = "_RelAbund"
    idx = name.find(marker)
    if idx != -1:
        return name[: idx + len(marker)]
    return name


def _expand_model_to_variants(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """
    ARMA results are stored under stripped base dataset_names
    (e.g. 'EastSound_RelAbund'). Neural models use full variant names
    (e.g. 'EastSound_RelAbund_revin1'). Duplicate rows for each matching
    variant so the model appears on the same comparison charts.
    """
    all_names = set(df["dataset_name"].unique())
    mask  = df["model_name"] == model_name
    bases = df.loc[mask, "dataset_name"].unique()

    extra = []
    for base in bases:
        variants = [d for d in all_names
                    if _base_dataset_name(d) == base and d != base]
        if not variants:
            continue
        base_rows = df[mask & (df["dataset_name"] == base)].copy()
        for variant in variants:
            rows = base_rows.copy()
            rows["dataset_name"] = variant
            rows["model_id"] = f"{model_name}_" + variant
            extra.append(rows)

    if extra:
        expanded = pd.concat([df] + extra, ignore_index=True)
        n_added = sum(len(r) for r in extra)
        print(f"  [{model_name}] Expanded {n_added} rows to match neural-model variant names.")
        return expanded
    return df


# Legacy name, kept so existing callers keep working.
create_norm1_figures = create_revin1_figures

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze forecasting results.")
    parser.add_argument(
        '--results-dir', type=str,
        default=_BENCHMARK_ROOT + '/PyOmniTS_v2/storage/results',
        help='Path to the top-level results directory.',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=_BENCHMARK_ROOT + '/PyOmniTS_v2/analysis_results',
        help='Base output directory. A subdirectory matching the eval folder config tag '
             '(eval_loss{loss}_softmax{s}_simplexproj{p}) is created automatically.',
    )
    parser.add_argument(
        '--config-tag', type=str, default=None,
        help='Override the auto-detected config tag, e.g. eval_lossBrayCurtisLoss_softmax1_simplexproj0. '
             'Only needed when auto-detection is ambiguous or results are from old-style runs.',
    )
    parser.add_argument(
        '--incremental', action='store_true',
        help='Deprecated no-op: incremental merging is now the default.',
    )
    parser.add_argument(
        '--overwrite', action='store_true',
        help='Rebuild the output directory from scratch: results_summary.csv is replaced by '
             'the current scan only, and every seq_pred figure is redrawn. Rows for datasets '
             'no longer present under --results-dir are DROPPED. Off by default.',
    )
    args = parser.parse_args()

    # Default is merge-preserving: existing analysis_results content is updated
    # in place, never discarded because a dataset is missing from this scan.
    incremental = not args.overwrite

    datasets_to_process = ['SPOT', 'Limony', 'EastSound', 'moving_tongue', 'Chrismas']
    base_results_dir = args.results_dir
    output_root = Path(args.output_dir)

    # ── Extract all results ──────────────────────────────────────────────────
    all_dfs = []

    for dataset in datasets_to_process:
        base_path = os.path.join(base_results_dir, dataset)

        if not os.path.exists(base_path):
            print(f"Warning: Path not found for dataset {dataset}: {base_path}")
            continue

        print(f"Extracting results for {dataset}...")
        df = extract_results(base_path)

        if len(df) > 0:
            all_dfs.append(df)
            print(f"  Found {len(df)} results for {dataset}")
        else:
            print(f"  No results found for {dataset}")

    if len(all_dfs) == 0:
        print("No results found for any dataset!")
        return

    # ── Inline baseline computation (fallback for pairs not yet stored) ──────
    _BASELINE_NAMES = {'LastValueForecast', 'MeanForecast', 'SeasonalNaive'}
    tmp_combined = pd.concat(all_dfs, ignore_index=True)
    existing_baseline_keys = set(
        zip(
            tmp_combined.loc[tmp_combined['model_name'].isin(_BASELINE_NAMES), 'dataset_name'],
            tmp_combined.loc[tmp_combined['model_name'].isin(_BASELINE_NAMES), 'seq_pred'],
        )
    )
    if existing_baseline_keys:
        print(f"\nBaselines already present for {len(existing_baseline_keys)} (dataset, seq_pred) pair(s) "
              f"— skipping inline computation for those.")

    print("\nComputing baseline metrics (inline fallback for missing pairs)...")
    for dataset in datasets_to_process:
        base_path = os.path.join(base_results_dir, dataset)
        if not os.path.exists(base_path):
            continue
        bdf = compute_baseline_metrics(base_path)
        if len(bdf) > 0:
            bdf = bdf[~bdf.apply(
                lambda r: (r['dataset_name'], r['seq_pred']) in existing_baseline_keys,
                axis=1,
            )].reset_index(drop=True)
            if len(bdf) > 0:
                all_dfs.append(bdf)
                print(f"  Inline baseline rows added for {dataset}: {len(bdf)}")
            else:
                print(f"  All baselines for {dataset} already present — skipped.")

    df = pd.concat(all_dfs, ignore_index=True)

    # On-disk folder name matches the display label directly (no remapping):
    #   ARMA/ (compute_arma.py — per-taxon independent ARMA) → "ARMA"

    # Expand ARMA rows so they appear on the same charts as neural models.
    print("\nExpanding ARMA rows to match neural-model variant dataset names...")
    df = _expand_model_to_variants(df, 'ARMA')

    # ── Group by eval_config_tag; run full pipeline per group ────────────────
    # ARMA is tag-agnostic: its eval_config_tag won't match neural model tags,
    # so we always include it alongside baselines in every group.
    _TAG_AGNOSTIC_MODELS = {'ARMA'}

    is_baseline     = df['model_name'].isin(_BASELINE_NAMES)
    is_tag_agnostic = df['model_name'].isin(_TAG_AGNOSTIC_MODELS)
    always_df       = df[is_baseline | is_tag_agnostic].copy()

    if 'eval_config_tag' in df.columns:
        found_tags = sorted(
            df.loc[~is_baseline & ~is_tag_agnostic, 'eval_config_tag'].dropna().unique()
        )
    else:
        found_tags = ['eval_unknown']

    tags_to_process = [args.config_tag] if args.config_tag else found_tags
    print(f"\nConfig tags to process: {tags_to_process}")

    for tag in tags_to_process:
        print(f"\n{'='*80}")
        print(f"Config tag: {tag}")
        print(f"{'='*80}")

        if 'eval_config_tag' in df.columns:
            tag_models = df[~is_baseline & ~is_tag_agnostic & (df['eval_config_tag'] == tag)].copy()
        else:
            tag_models = df[~is_baseline & ~is_tag_agnostic].copy()
        tag_df = pd.concat([tag_models, always_df], ignore_index=True)

        output_base_dir = output_root / tag
        output_base_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_base_dir / 'results_summary.csv'

        # seq_pred values actually produced by this scan — in incremental mode
        # only these get their figures redrawn.
        scanned_seq_preds = sorted(tag_df['seq_pred'].dropna().unique())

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

                # Re-expand against the merged frame: a scan containing only
                # tag-agnostic models (e.g. an ARMA-only rerun) has no neural
                # variant names to expand onto, so the earlier expansion was a
                # no-op. The stored rows supply them. keep='first' preserves
                # values already on disk.
                n_pre = len(tag_df)
                tag_df = (_expand_model_to_variants(tag_df, 'ARMA')
                            .drop_duplicates(subset=key, keep='first')
                            .reset_index(drop=True))
                if len(tag_df) != n_pre:
                    print(f"  Post-merge variant expansion: {len(tag_df) - n_pre:+d} rows")

        tag_df.to_csv(csv_path, index=False)
        print(f"\nCombined results saved to: {csv_path}")

        seq_preds = sorted(tag_df['seq_pred'].unique())
        if incremental:
            seq_preds = [s for s in seq_preds if s in set(scanned_seq_preds)]
            print(f"Incremental: redrawing {len(seq_preds)} of "
                  f"{tag_df['seq_pred'].nunique()} seq_pred value(s): {seq_preds}")
        else:
            print(f"Found {len(seq_preds)} seq_pred value(s): {seq_preds}")

        for seq_pred in seq_preds:
            if seq_pred == '36_3_bray_curtis':
                continue
            seq_df = tag_df[tag_df['seq_pred'] == seq_pred].copy()
            seq_output_dir = output_base_dir / seq_pred
            seq_output_dir.mkdir(parents=True, exist_ok=True)

            seq_csv_path = seq_output_dir / 'results_summary.csv'
            seq_df.to_csv(seq_csv_path, index=False)
            print(f"\nResults for seq_pred={seq_pred} saved to: {seq_csv_path}")

            print(f"\n{'='*80}")
            print(f"Creating _revin1 figures for seq_pred={seq_pred}...")
            print("="*80)
            create_revin1_figures(seq_df, seq_output_dir)

    # ── ARMA (p,q) grid search heatmaps (stored on disk under ARMA/) ─────────
    print("\n" + "="*80)
    print("Creating ARMA (p,q) grid search heatmaps...")
    print("="*80)
    arma_grid_df = extract_pq_grid_results(base_results_dir, 'ARMA')
    if not arma_grid_df.empty:
        arma_output_dir = output_root / 'ARMA_grids'
        arma_output_dir.mkdir(parents=True, exist_ok=True)
        for metric in ['BrayCurtis', 'Pearson', 'MAE']:
            print(f"  Metric: {metric}")
            create_arma_heatmaps(arma_grid_df, arma_output_dir,
                                  primary_metric=metric, model_label='ARMA')
    else:
        print("  No ARMA grid results found.")

    print("\n" + "="*80)
    print("Analysis complete!")
    print(f"All results saved under: {output_root}")
    print("="*80)


if __name__ == '__main__':
    main()
