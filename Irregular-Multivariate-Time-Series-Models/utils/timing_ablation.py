"""Target-timing options of the microbiome IMTS loaders (sensitivity analysis).

The benchmark rescales the timestamps of an instance by the span from the window start to the last
target (SPOT: by a fixed span of T_in + h months), and most IMTS models also read the query times.
Two options withhold that information:

  --time_scale fixed     rescale by T_in + h * gap + 1 s, where gap is the median interval between
                         consecutive observations in the first 80% of the record.
  --query_times nominal  replace the query times by t* + j * gap (j = 1..h), t* being the window end: the
                         model knows the order of its targets but not when they fall. Requires
                         --time_scale fixed.

  --input_grid 1         lay the input window onto the regular grid of the MTS models (Limony and tongue
                         1 day, East Sound 4 hours, SPOT 1 month). Rows without an observation are masked
                         and take the window mean after RevIN. Requires --time_scale fixed.

The defaults (window, true, 0) are the benchmark. Instances, targets and splits never change.
"""
import numpy as np
import pandas as pd
import torch


def median_gap(dates, frac=0.8):
    d = pd.Series(pd.to_datetime(pd.Series(dates).values)).sort_values().reset_index(drop=True)
    d = d.iloc[:max(2, int(len(d) * frac))].diff().dropna()
    d = d[d > pd.Timedelta(0)]
    return d.median()


def timing_setup(configs, dates, seq_len_td, pred_len, logger=None):
    time_scale = getattr(configs, 'time_scale', 'window')
    query_times = getattr(configs, 'query_times', 'true')
    if time_scale not in ('window', 'fixed') or query_times not in ('true', 'nominal'):
        raise ValueError(f'unknown --time_scale {time_scale!r} or --query_times {query_times!r}')
    if query_times == 'nominal' and time_scale != 'fixed':
        raise ValueError('--query_times nominal requires --time_scale fixed; with the per-window span the '
                         'input timestamps would still carry the time of the last target')
    if time_scale == 'window':
        return time_scale, query_times, None, None
    gap_td = median_gap(dates)
    fixed_L_td = seq_len_td + pred_len * gap_td + pd.Timedelta(seconds=1)
    if logger is not None:
        logger.info(f'timing options: time_scale={time_scale}, query_times={query_times}, '
                    f'median gap {gap_td}, fixed span {fixed_L_td}')
    return time_scale, query_times, fixed_L_td, gap_td


def nominal_query_marks(seq_len_td, gap_td, pred_len, L_TOTAL_td):
    return np.array([(seq_len_td + j * gap_td) / L_TOTAL_td for j in range(1, pred_len + 1)], dtype=float)


_GRID_LOG = {}


def check_grid_flags(configs):
    if getattr(configs, 'input_grid', 0) and getattr(configs, 'time_scale', 'window') != 'fixed':
        raise ValueError('--input_grid 1 requires --time_scale fixed: the per-window span would carry the time '
                         'of the last target into the grid marks')


def grid_input(x_data, x_dates, start_time, n_rows, step, L_td, tag=''):
    """Lay one window's input observations onto the regular grid.

    x_data   (n_obs, V) compositions of the observations in [start_time, start_time + T_in)
    x_dates  their timestamps (datetime64)
    n_rows   grid rows in the window (T_in / step)
    step     pd.Timedelta (days, hours) or pd.DateOffset (months)
    L_td     the fixed span (pd.Timedelta) that scales the marks
    Returns (grid_x (n_rows, V) with NaN rows where nothing was observed, grid_marks (n_rows,)).
    Observations sharing a grid cell are averaged and counted per tag."""
    start = pd.Timestamp(start_time)
    grid = pd.DatetimeIndex([start + k * step for k in range(n_rows)]) if isinstance(step, pd.Timedelta) else \
        pd.DatetimeIndex([start + pd.DateOffset(months=k * step.months) for k in range(n_rows)])
    xd = pd.DatetimeIndex(pd.to_datetime(x_dates))
    cell = grid.searchsorted(xd, side='right') - 1
    if (cell < 0).any() or (cell >= n_rows).any():
        raise ValueError(f'grid_input{tag}: observation outside the window grid')
    V = x_data.shape[1]
    gx = np.full((n_rows, V), np.nan, dtype=float)
    uniq, counts = np.unique(cell, return_counts=True)
    for c in uniq:
        rows = x_data[cell == c]
        v = np.nanmean(rows, axis=0) if len(rows) > 1 else rows[0]
        if len(rows) > 1:
            s = np.nansum(v)
            v = v / s if s > 0 else v
        gx[c] = v
    off = (xd - grid[cell]).total_seconds()
    st = _GRID_LOG.setdefault(tag, {'windows': 0, 'merged': 0, 'off_grid': 0})
    st['windows'] += 1
    st['merged'] += int((counts > 1).sum())
    st['off_grid'] += int((off != 0).sum())
    marks = np.asarray((grid - start) / L_td, dtype=float)
    return gx, marks


def grid_report(tag, logger=None):
    st = _GRID_LOG.get(tag)
    if st and logger is not None:
        logger.info(f"input_grid {tag}: {st['windows']} windows; grid cells holding two or more observations: "
                    f"{st['merged']}; observations not on a grid time: {st['off_grid']}")
