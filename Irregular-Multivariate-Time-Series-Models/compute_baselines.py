"""
Compute the LastValueForecast, MeanForecast and SeasonalNaive baselines for
every unique (dataset_name, seq_pred) found under storage/results, and write
the results in the standard eval-directory format accepted by
visualize_feature_abundance.py.

Output layout (mirrors V2 model runs — includes hyperparam_folder level):
  storage/results/{top_dataset}/{baseline_name}/
      {baseline_name}_{dataset_name}/{seq_pred}/best_baseline/iter0/
          configs.yaml          ← copied/adapted from source run
          eval_loss_bray_curtis_softmax0_simplexproj1_{eval_ts}/
              input_x.npy
              input_y.npy
              input_x_mask.npy  (if present in source)
              input_y_mask.npy  (if present in source)
              input_sample_ID.npy (if present in source)
              output_pred.npy   ← baseline prediction
              metric.json       ← computed metrics

The hyperparam_folder is named 'best_baseline' so that analyze_results.py
with best_only=True will include baseline results alongside model results.

Usage:
    python compute_baselines.py [--results-dir <path>] [--datasets <d1 d2 ...>]

Defaults:
    --results-dir  storage/results  (relative to this script)
    --datasets     EastSound Limony SPOT moving_tongue
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from utils.metrics import metric as compute_metrics
from utils.tools import simplex_project_np

# Eval folder tag — must match _EVAL_TAG_RE in analyze_results.py so baselines
# appear alongside neural models trained with BrayCurtis loss.
_EVAL_TAG = 'eval_loss_bray_curtis_softmax0_simplexproj1'


# ---------------------------------------------------------------------------
# Baseline computations
# ---------------------------------------------------------------------------

def _mean_forecast(input_x, x_mask, pred_shape):
    """Return MeanForecast prediction array of shape pred_shape."""
    if x_mask is not None:
        mean_val = (
            (input_x * x_mask).sum(axis=1)
            / x_mask.sum(axis=1).clip(min=1)
        )  # (n_samples, n_features)
    else:
        mean_val = input_x.mean(axis=1)

    # Project onto simplex so each sample's features sum to 1.
    mean_val = simplex_project_np(mean_val)

    return np.broadcast_to(mean_val[:, np.newaxis, :], pred_shape).copy()


def _last_value_forecast(input_x, x_mask, pred_shape):
    """Return LastValueForecast prediction array of shape pred_shape."""
    n_samples, seq_len, n_features = input_x.shape

    if x_mask is not None:
        rev_mask = x_mask[:, ::-1, :]                         # (N, T, F)
        first_in_rev = np.argmax(rev_mask, axis=1)            # (N, F)
        last_obs_idx = seq_len - 1 - first_in_rev             # (N, F)
        last_val = input_x[
            np.arange(n_samples)[:, np.newaxis],
            last_obs_idx,
            np.arange(n_features)[np.newaxis, :],
        ]                                                      # (N, F)
        any_obs = x_mask.max(axis=1) > 0                      # (N, F)
        last_val = np.where(any_obs, last_val, input_x[:, -1, :])
    else:
        last_val = input_x[:, -1, :]                          # (N, F)

    return np.broadcast_to(last_val[:, np.newaxis, :], pred_shape).copy()


# Seasonal period m per dataset family, in DAYS of wall-clock time.
#
# A family maps either to a single period, or to a {seq_len: period} dict when
# the cycle to test depends on how much context the window holds.  The cadences
# below were measured on the raw CSVs and set what is resolvable at all:
#
#   family         cadence (median gap)              period(s)
#   EastSound      4 h, near-regular (128 obs/21 d)  1 d   (diurnal)
#   SPOT           31 d, monthly on the 1st          365.25 d (annual)
#   Limony         irregular: median 7 d, mean 15 d  per seq_len, below
#   moving_tongue  24 h daily with gaps              per seq_len, below
#
# For Limony and moving_tongue the period follows the window length, so the lag
# is always resolvable inside the context the models actually see: a 30-day
# window is tested for a monthly cycle, a 360-day window for an annual one.  The
# 180-day entry tests a half-year cycle, which has no mechanism behind it -- it
# is reported for completeness and expected to be the weak one.
_DAY = 1.0
_SEASONAL_PERIOD_DAYS = {
    "EastSound":     _DAY,
    "SPOT":          365.25,
    "Limony":        {15: 15.0, 30: 30.0, 180: 182.62, 360: 365.25},
    "moving_tongue": {15: 15.0, 30: 30.0, 180: 182.62, 360: 365.25},
}


def _seasonal_period_days(top_dataset: str, seq_len: int) -> float | None:
    """Wall-clock seasonal period in days, or None when no cycle is defined."""
    spec = _SEASONAL_PERIOD_DAYS.get(top_dataset)
    if isinstance(spec, dict):
        return spec.get(int(seq_len))
    return spec


def _seasonal_naive_forecast(input_x, x_mask, pred_shape, ctx=None):
    """
    Canonical SeasonalNaive: every forecast repeats the observation one seasonal
    period back, tiling that cycle forward when the horizon runs past it.

    On a regular grid this is the textbook

        y_hat[T+h] = y[T + h - m*(floor((h-1)/m) + 1)],   h = 1 .. pred_len

    Here the series is irregular, so the same rule is applied in wall-clock time
    rather than in observation counts.  For a target at time t, with the forecast
    origin at the last input observation:

        c    = smallest positive integer with t - c*m <= origin
        tau  = t - c*m
        y_hat(t) = the input-window observation whose timestamp is nearest tau

    The `c` here is exactly the floor((h-1)/m) + 1 of the grid formula: it is what
    keeps the lookup at or before the origin, so the forecast never reads a value
    it is supposed to be predicting.  Lookups are confined to the input window, so
    this stays a legitimate baseline -- nothing outside the models' context is
    used.

    ctx carries the metadata needed to rebuild the window timestamps -- `family`,
    `root_path`, `file_name`, `seq_len` -- plus an optional `stats` dict.  All of
    that is resolved inside this function, so the other baselines and the shared
    `pred_fn(input_x, x_mask, pred_shape)` calling convention are untouched.

    With no period defined for the family/seq_len, or when the reconstruction
    fails to line up with the collated arrays, every sample degenerates to m = 1
    (plain naive, i.e. the LastValueForecast prediction) rather than guessing.

    Because the grid is irregular, tau rarely lands exactly on an observation.
    The absolute match error |tau - t_nearest| is recorded in ctx['stats'] --
    a large median error means the requested cycle is not resolvable at that
    dataset's cadence and the number should not be read as seasonal.
    """
    n_samples, seq_len, n_features = input_x.shape
    pred_len = pred_shape[1]
    pred = np.empty((n_samples, pred_len, n_features))

    ctx = ctx or {}
    stats = ctx.get("stats")
    family = ctx.get("family")
    m_days = _seasonal_period_days(family, ctx["seq_len"]) if ctx.get("seq_len") else None

    x_time = y_time = None
    if m_days is not None:
        try:
            times = _window_times(family, ctx["root_path"], ctx["file_name"],
                                  int(ctx["seq_len"]), pred_len)
        except Exception as e:                      # missing/renamed raw CSV, etc.
            print(f"  [warn] SeasonalNaive: cannot rebuild {family} window times: {e}")
            times = None
        if times is not None and _validate_window_times(
            *times, input_x, pred_shape, x_mask
        ):
            x_time, y_time = _pack_times(*times, input_x.shape, pred_shape)
        else:
            print(f"  [warn] SeasonalNaive: {family} window-time reconstruction does "
                  f"not match the collated arrays -- falling back to m=1")
            m_days = None

    match_err: list[float] = []
    n_fallback = 0
    n_clamped = n_targets = 0

    for i in range(n_samples):
        if x_mask is not None:
            obs_idx = np.where(x_mask[i].any(axis=-1))[0]   # (n_obs,) chronological
        else:
            obs_idx = np.arange(seq_len)
        if len(obs_idx) == 0:
            obs_idx = np.arange(seq_len)

        usable = (
            m_days is not None
            and x_time is not None
            and y_time is not None
            and np.isfinite(x_time[i][obs_idx]).all()
            and np.isfinite(y_time[i]).all()
        )
        if not usable:
            pred[i] = input_x[i, obs_idx[-1], :]            # m = 1 fallback
            n_fallback += 1
            continue

        t_obs = x_time[i][obs_idx]
        origin = t_obs[-1]
        # c = ceil((t - origin) / m), at least 1 -- the irregular-grid analogue
        # of floor((h-1)/m) + 1.
        c = np.maximum(np.ceil((y_time[i] - origin) / m_days), 1.0)
        tau = y_time[i] - c * m_days

        nearest = np.abs(t_obs[None, :] - tau[:, None]).argmin(axis=1)
        match_err.extend(np.abs(t_obs[nearest] - tau).tolist())
        # tau outside the window's observed range means the requested lag is not
        # covered by the context at all and the lookup clamps to an endpoint.
        n_clamped += int(((tau < t_obs[0]) | (tau > origin)).sum())
        n_targets += len(tau)
        pred[i] = input_x[i, obs_idx[nearest], :]

    if stats is not None:
        err = np.asarray(match_err) if match_err else np.array([np.nan])
        stats.update(
            m_days=m_days,
            n_samples=n_samples,
            n_fallback=int(n_fallback),
            n_clamped=int(n_clamped),
            n_targets=int(n_targets),
            match_err_med=float(np.nanmedian(err)),
            match_err_p90=float(np.nanpercentile(err, 90)),
        )

    return simplex_project_np(pred)


BASELINES = {
    "LastValueForecast": _last_value_forecast,
    "MeanForecast":      _mean_forecast,
    "SeasonalNaive":     _seasonal_naive_forecast,
}


# ---------------------------------------------------------------------------
# Window timestamps
#
# The collated arrays carry only x_mark / y_mark, which each loader normalises by
# a per-window L_TOTAL_td that is not recoverable from the saved arrays.  The
# wall-clock SeasonalNaive needs absolute times, so the observation dates and the
# sliding window are rebuilt here from the raw CSV, mirroring
# data/data_provider/datasets/{family}.py.  _validate_window_times() checks the
# reconstruction against what data_provider actually returned before any of it is
# used, so drift between the two shows up as a warning rather than wrong numbers.
# ---------------------------------------------------------------------------

# family -> (date column ('' = first column), window unit, extra columns to drop)
_RAW_SPEC = {
    "EastSound":     ("TimepointDate",        "hours",  ()),
    "Limony":        ("date",                 "days",   ()),
    "SPOT":          ("",                     "months", ()),
    "moving_tongue": ("collection_timestamp", "days",
                      ("sample_name", "days_since_experiment_start")),
}


def _raw_dates(family: str, root_path: str, file_name: str):
    """Observation dates in loader order, after the loader's row filtering."""
    import pandas as pd

    date_col, _, drop_cols = _RAW_SPEC[family]
    df = pd.read_csv(os.path.join(root_path, file_name))
    df = df.rename(columns={date_col or df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.drop(columns=list(drop_cols), errors="ignore")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    feature_cols = [c for c in df.columns if c != "date"]
    feats = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    all_zero = feats.notna().all(axis=1) & (feats.sum(axis=1) == 0)
    df = df.loc[~all_zero].reset_index(drop=True)
    if family in ("SPOT", "moving_tongue"):
        df = df.dropna(subset=feature_cols, how="all").reset_index(drop=True)

    return pd.to_datetime(df["date"].values)


def _window_times(family: str, root_path: str, file_name: str,
                  seq_len: int, pred_len: int):
    """
    Rebuild the sliding window and the 80/10/10 sequential split.

    Returns (x_times, y_times) for the test split as lists of float arrays in
    days since epoch, or None when the family has no raw spec.
    """
    import pandas as pd

    if family not in _RAW_SPEC:
        return None

    dates = _raw_dates(family, root_path, file_name)
    unit = _RAW_SPEC[family][1]
    offset = (pd.DateOffset(hours=seq_len)  if unit == "hours"  else
              pd.DateOffset(months=seq_len) if unit == "months" else
              pd.Timedelta(days=seq_len))

    n = len(dates)
    days = (dates - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    days = np.asarray(days, dtype=float)

    windows = []
    for i in range(n):
        start = dates[i]
        x_idx = np.where((dates >= start) & (dates < start + offset))[0]
        if len(x_idx) == 0:
            continue
        last_x = x_idx[-1]
        if last_x + pred_len >= n:
            break
        windows.append((x_idx, np.arange(last_x + 1, last_x + 1 + pred_len)))

    n_windows = len(windows)
    if n_windows == 0:
        return None
    n_test = int(np.ceil(0.1 * n_windows))       # train_test_split(shuffle=False)
    test = windows[n_windows - n_test:]
    return [days[xi] for xi, _ in test], [days[yi] for _, yi in test]


def _pack_times(x_times, y_times, x_shape, y_shape):
    """Pad reconstructed times onto the collated array shapes; NaN on padding."""
    x_time = np.full(x_shape[:2], np.nan)
    y_time = np.full(y_shape[:2], np.nan)
    for i, (xt, yt) in enumerate(zip(x_times, y_times)):
        x_time[i, :len(xt)] = xt
        y_time[i, :len(yt)] = yt
    return x_time, y_time


def _validate_window_times(x_times, y_times, input_x, pred_shape, x_mask):
    """True when the reconstruction lines up with what data_provider returned."""
    if len(x_times) != len(input_x) or len(y_times) != pred_shape[0]:
        return False
    if any(len(yt) != pred_shape[1] for yt in y_times):
        return False
    if x_mask is not None:
        n_obs = x_mask.any(axis=-1).sum(axis=1)
        if any(len(xt) != n for xt, n in zip(x_times, n_obs)):
            return False
    return True


def _base_dataset_name(name: str) -> str:
    """Strip mode suffixes (_revin1/_norm1, _softmax1, …), keeping only up to _RelAbund.

    Examples:
        EastSound_RelAbund_revin1_softmax1 → EastSound_RelAbund
        Limony_Species_RelAbund           → Limony_Species_RelAbund  (unchanged)
    """
    marker = "_RelAbund"
    idx = name.find(marker)
    if idx != -1:
        return name[: idx + len(marker)]
    return name


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def _find_eval_folders(seq_pred_dir: Path):
    """
    Yield (iter_dir, eval_dir, configs_path) for every non-permuted eval
    folder in seq_pred_dir.

    V2 structure: seq_pred_dir/{hyperparam_folder}/iter{N}/eval_{ts}/
    Prefers 'best_*' hyperparam folders; falls back to any folder.
    """
    hyperparam_dirs = sorted(
        [d for d in seq_pred_dir.iterdir() if d.is_dir()],
        key=lambda x: (0 if x.name.startswith("best_") else 1, x.name),
    )
    if not hyperparam_dirs:
        return

    # Use only the preferred (best_*) hyperparam folder per seq_pred
    hyperparam_dir = hyperparam_dirs[0]

    for iter_dir in sorted(
        [d for d in hyperparam_dir.iterdir() if d.is_dir() and d.name.startswith("iter")],
        key=lambda x: x.name,
    ):
        configs_path = iter_dir / "configs.yaml"
        eval_folders = sorted(
            [
                d for d in iter_dir.iterdir()
                if d.is_dir()
                and d.name.startswith("eval_")
                and not d.name.startswith("eval_permuted_")
                and not d.name.startswith("eval_col_permuted_")
            ]
        )
        if eval_folders:
            yield iter_dir, eval_folders[-1], configs_path


def _load_configs(configs_path: Path) -> dict:
    if configs_path.exists():
        try:
            with open(configs_path) as fh:
                return yaml.safe_load(fh) or {}
        except Exception as e:
            print(f"  [warn] Could not parse {configs_path}: {e}")
    return {}


def _load_test_arrays_via_data_provider(configs_path: Path,
                                         pred_len_override: int | None = None,
                                         seq_len_override: int | None = None):
    """
    When input_x.npy/input_y.npy are absent (save_arrays=0), reconstruct the test
    split from the original dataset using the stored configs.yaml.

    If pred_len_override or seq_len_override are given, they replace the stored
    values (useful for evaluating at a different horizon or context window).

    Returns (input_x, input_y, x_mask, y_mask) as numpy arrays, or None on failure.
    """
    import torch

    try:
        with open(configs_path) as fh:
            cfg_dict = yaml.safe_load(fh) or {}
    except Exception as e:
        print(f"  [warn] Cannot read {configs_path}: {e}")
        return None

    try:
        from utils.ExpConfigs import ExpConfigs
        known = set(ExpConfigs.__dataclass_fields__)
        filtered = {k: v for k, v in cfg_dict.items() if k in known}
        overrides = {
            'save_arrays': 0, 'save_cache_arrays': 0, 'save_split_arrays': 0,
            'test_all': 0, 'test_dataset_statistics': 0, 'test_flop': 0,
            'test_gpu_memory': 0, 'test_train_time': 0,
            'permute_test_input': 0, 'permute_feature_test_input': 0,
            'randomize_test_input': 0,
            'wandb': 0, 'sweep': 0, 'num_workers': 0,
        }
        if pred_len_override is not None:
            overrides['pred_len'] = pred_len_override
        if seq_len_override is not None:
            overrides['seq_len'] = seq_len_override
        filtered.update(overrides)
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


def _required_arrays(eval_dir: Path, iter_dir: Path | None = None,
                     pred_len_override: int | None = None,
                     seq_len_override: int | None = None):
    """
    Load arrays needed to compute baselines.

    When pred_len_override or seq_len_override is given, data_provider is always
    used (disk arrays are skipped) so arrays reflect the requested dimensions.
    Otherwise tries input_x.npy first; when absent (save_arrays=0), falls back
    to loading the test split directly via data_provider.
    Returns None if all approaches fail.
    """
    if pred_len_override is not None or seq_len_override is not None:
        if iter_dir is not None:
            cfg_path = iter_dir / "configs.yaml"
            if cfg_path.exists():
                parts = []
                if pred_len_override is not None:
                    parts.append(f"pred_len={pred_len_override}")
                if seq_len_override is not None:
                    parts.append(f"seq_len={seq_len_override}")
                print(f"  [info] {', '.join(parts)} — loading via data_provider ({iter_dir.name})")
                return _load_test_arrays_via_data_provider(
                    cfg_path,
                    pred_len_override=pred_len_override,
                    seq_len_override=seq_len_override,
                )
        print(f"  [skip] override set but no configs.yaml found in {iter_dir}")
        return None

    x_path = eval_dir / "input_x.npy"
    y_path = eval_dir / "input_y.npy"
    if x_path.exists() and y_path.exists():
        return (
            np.load(x_path),
            np.load(y_path),
            np.load(eval_dir / "input_x_mask.npy") if (eval_dir / "input_x_mask.npy").exists() else None,
            np.load(eval_dir / "input_y_mask.npy") if (eval_dir / "input_y_mask.npy").exists() else None,
        )

    if iter_dir is not None:
        cfg_path = iter_dir / "configs.yaml"
        if cfg_path.exists():
            print(f"  [info] input_x.npy missing — loading via data_provider ({iter_dir.name})")
            return _load_test_arrays_via_data_provider(cfg_path)

    return None


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def _write_baseline_eval(
    *,
    baseline_name: str,
    pred_fn,
    source_eval_dir: Path,
    source_iter_dir: Path,
    top_dataset: str,
    dataset_name: str,
    seq_pred: str,
    results_dir: Path,
    eval_ts: str,
    pred_len_override: int | None = None,
    seq_len_override: int | None = None,
):
    """Compute one baseline and write its eval directory."""
    arrays = _required_arrays(source_eval_dir, iter_dir=source_iter_dir,
                              pred_len_override=pred_len_override,
                              seq_len_override=seq_len_override)
    if arrays is None:
        print(f"  [skip] Missing input arrays in {source_eval_dir}")
        return None

    input_x, input_y, x_mask, y_mask = arrays

    pred = pred_fn(input_x, x_mask, input_y.shape)

    # Metrics
    try:
        metrics = compute_metrics(pred=pred, y=input_y, y_mask=y_mask)
    except Exception as e:
        print(f"  [warn] Metrics failed: {e}")
        metrics = {}

    # When seq_len or pred_len is overridden, rebuild the seq_pred folder name
    # so results are stored separately from the original run.
    out_seq_pred = seq_pred
    if pred_len_override is not None or seq_len_override is not None:
        src_cfg_tmp = _load_configs(source_iter_dir / "configs.yaml")
        out_sl = seq_len_override if seq_len_override is not None else src_cfg_tmp.get("seq_len", seq_pred.split("_")[0])
        out_pl = pred_len_override if pred_len_override is not None else src_cfg_tmp.get("pred_len", seq_pred.split("_")[-1])
        out_seq_pred = f"{out_sl}_{out_pl}"

    # Output paths — 'best_baseline' as hyperparam_folder so analyze_results.py
    # includes baselines when best_only=True.
    out_iter_dir = (
        results_dir
        / top_dataset
        / baseline_name
        / f"{baseline_name}_{dataset_name}"
        / out_seq_pred
        / "best_baseline"
        / "iter0"
    )
    out_eval_dir = out_iter_dir / f"{_EVAL_TAG}_{eval_ts}"
    out_eval_dir.mkdir(parents=True, exist_ok=True)

    # Save arrays
    np.save(out_eval_dir / "input_x.npy",    input_x)
    np.save(out_eval_dir / "input_y.npy",    input_y)
    np.save(out_eval_dir / "output_pred.npy", pred)

    # Only copy optional arrays when neither dim was overridden (shapes match source)
    if pred_len_override is None and seq_len_override is None:
        for optional in ("input_x_mask.npy", "input_y_mask.npy", "input_sample_ID.npy"):
            src = source_eval_dir / optional
            if src.exists():
                shutil.copy2(src, out_eval_dir / optional)
    else:
        # Save masks from freshly loaded arrays
        if x_mask is not None:
            np.save(out_eval_dir / "input_x_mask.npy", x_mask)
        if y_mask is not None:
            np.save(out_eval_dir / "input_y_mask.npy", y_mask)

    # metric.json
    with open(out_eval_dir / "metric.json", "w") as fh:
        json.dump({k: float(v) for k, v in metrics.items()}, fh, indent=2)

    # configs.yaml in iter0 (visualize_feature_abundance reads it for feature names)
    src_cfg = _load_configs(source_iter_dir / "configs.yaml")
    out_cfg = {
        "model":              baseline_name,
        "model_id":           f"{baseline_name}_{dataset_name}",
        "dataset_name":       src_cfg.get("dataset_name",       dataset_name),
        "dataset_root_path":  src_cfg.get("dataset_root_path",  ""),
        "dataset_file_name":  src_cfg.get("dataset_file_name",  ""),
        "seq_len":            seq_len_override if seq_len_override is not None else src_cfg.get("seq_len", input_x.shape[1]),
        "pred_len":           pred_len_override if pred_len_override is not None else src_cfg.get("pred_len", input_y.shape[1]),
        "label_len":          src_cfg.get("label_len",          0),
        "enc_in":             src_cfg.get("enc_in",              input_x.shape[2]),
        "c_out":              src_cfg.get("c_out",               input_x.shape[2]),
        "features":           src_cfg.get("features",            "M"),
        "use_norm":           src_cfg.get("use_norm",            0),
    }
    with open(out_iter_dir / "configs.yaml", "w") as fh:
        yaml.dump(out_cfg, fh, default_flow_style=False, sort_keys=True)

    print(
        f"  [{baseline_name}] {dataset_name} {out_seq_pred} "
        f"→ {out_eval_dir.relative_to(results_dir.parent)}"
    )
    for k, v in metrics.items():
        print(f"      {k}: {v:.6f}")

    # Generate feature-abundance visualization PDF
    try:
        from visualize_feature_abundance import visualize as _visualize
        _visualize(str(out_eval_dir))
    except Exception as e:
        print(f"  [warn] Visualization failed: {e}")

    return out_eval_dir


def compute_and_save_baselines(results_dir: Path, top_datasets: list[str],
                               pred_len_override: int | None = None,
                               seq_len_override: int | None = None):
    """
    Main loop: scan each top_dataset directory, find source eval folders,
    and write both baselines for each unique (dataset_name, seq_pred, iter).
    """
    eval_ts = datetime.now().strftime("%Y_%m%d_%H%M")

    seen = set()   # (dataset_name, seq_pred) already processed

    for top_dataset in top_datasets:
        top_dir = results_dir / top_dataset
        if not top_dir.is_dir():
            print(f"[skip] {top_dir} not found")
            continue

        print(f"\n{'='*70}")
        print(f"Dataset family: {top_dataset}")
        print(f"{'='*70}")

        for model_dir in sorted(top_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name

            # Skip directories that are themselves baseline or ARMA outputs
            if model_name in BASELINES or model_name == "ARMA":
                continue

            for model_id_dir in sorted(model_dir.iterdir()):
                if not model_id_dir.is_dir():
                    continue
                model_id = model_id_dir.name

                # Extract dataset_name by stripping model prefix
                if model_id.startswith(model_name + "_"):
                    dataset_name = model_id[len(model_name) + 1:]
                else:
                    dataset_name = model_id

                # Deduplicate under the base (_RelAbund) name only;
                # mode variants (_revin1, _softmax1, …) share identical test data.
                base_name = _base_dataset_name(dataset_name)

                for seq_pred_dir in sorted(model_id_dir.iterdir()):
                    if not seq_pred_dir.is_dir():
                        continue
                    seq_pred = seq_pred_dir.name

                    # Test samples are identical across model iters — one baseline suffices.
                    for src_iter_dir, src_eval_dir, _ in _find_eval_folders(seq_pred_dir):
                        key = (base_name, seq_pred)
                        if key in seen:
                            break
                        seen.add(key)

                        print(
                            f"\n  Source: {model_name}/{model_id}/{seq_pred}"
                            f"/{src_iter_dir.parent.name}/{src_iter_dir.name}"
                            f"/{src_eval_dir.name}"
                        )

                        for bname, bfn in BASELINES.items():
                            if bname == "SeasonalNaive":
                                cfg = _load_configs(src_iter_dir / "configs.yaml")
                                stats: dict = {}
                                bfn = partial(_seasonal_naive_forecast, ctx={
                                    "family":     top_dataset,
                                    "root_path":  cfg.get("dataset_root_path", ""),
                                    "file_name":  cfg.get("dataset_file_name", ""),
                                    "seq_len":    seq_len_override if seq_len_override
                                                  is not None else cfg.get("seq_len"),
                                    "stats":      stats,
                                })
                            else:
                                stats = None

                            _write_baseline_eval(
                                baseline_name=bname,
                                pred_fn=bfn,
                                source_eval_dir=src_eval_dir,
                                source_iter_dir=src_iter_dir,
                                top_dataset=top_dataset,
                                dataset_name=base_name,
                                seq_pred=seq_pred,
                                results_dir=results_dir,
                                eval_ts=eval_ts,
                                pred_len_override=pred_len_override,
                                seq_len_override=seq_len_override,
                            )

                            if stats:
                                md = stats["m_days"]
                                line = (f"      seasonal period m="
                                        f"{'none (m=1 naive)' if md is None else f'{md:g} d'}"
                                        f"; lag match error med/p90 = "
                                        f"{stats['match_err_med']:.1f}/"
                                        f"{stats['match_err_p90']:.1f} d")
                                if stats["n_fallback"]:
                                    line += (f"; {stats['n_fallback']}/{stats['n_samples']} "
                                             f"window(s) fell back to m=1")
                                print(line)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    script_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Compute and save LastValueForecast / MeanForecast / SeasonalNaive baselines."
    )
    parser.add_argument(
        "--results-dir",
        default=str(script_dir / "storage" / "results"),
        help="Path to the top-level results directory (default: storage/results)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["EastSound", "Limony", "SPOT", "moving_tongue"],
        help="Top-level dataset family directories to process",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=None,
        help="Override prediction horizon (default: use pred_len from source configs)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Override context window length (default: use seq_len from source configs)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    if not results_dir.is_dir():
        print(f"ERROR: results-dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Results dir : {results_dir}")
    print(f"Datasets    : {args.datasets}")
    if args.pred_len is not None:
        print(f"pred_len    : {args.pred_len} (override)")
    if args.seq_len is not None:
        print(f"seq_len     : {args.seq_len} (override)")

    compute_and_save_baselines(results_dir, args.datasets,
                               pred_len_override=args.pred_len,
                               seq_len_override=args.seq_len)

    print("\nDone.")


if __name__ == "__main__":
    main()
