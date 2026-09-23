import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from utils.timefeatures import time_features
from utils.augmentation import run_augmentation_single


def clr_transform(data):
    """
    Centered Log-Ratio (CLR) transformation for compositional data.

    CLR(x) = log(x / geometric_mean(x))

    Adds epsilon=1e-6 to all non-NaN values before taking log (matching
    PyOmniTS EastSound/Limony/moving_tongue convention). NaN values propagate
    naturally through arithmetic and are preserved in the output.

    Args:
        data: numpy array of shape (n_samples, n_features)
              Can contain NaN values

    Returns:
        Transformed data with the same shape, NaN values preserved
    """
    epsilon = 1e-6
    data_copy = data.copy().astype(float)
    # Add epsilon to non-NaN values; NaN stays NaN and propagates through log
    data_safe = np.where(np.isnan(data_copy), np.nan, data_copy + epsilon)
    log_data = np.log(data_safe)
    geometric_mean = np.exp(np.nanmean(log_data, axis=1, keepdims=True))
    return np.log(data_safe / geometric_mean)


def inverse_clr_transform(clr_data):
    """
    Inverse CLR transformation to recover relative abundances (rows sum to 1).

    Args:
        clr_data: numpy array of shape (n_samples, n_features), CLR-transformed

    Returns:
        Relative abundances with same shape, NaN values preserved
    """
    exp_data = np.exp(clr_data)
    return exp_data / np.nansum(exp_data, axis=1, keepdims=True)


def simplex_projection(data):
    """Normalize each valid (non-NaN) row to the simplex (sum = 1). NaN rows unchanged.

    A valid row that is entirely zero carries no composition and is set to NaN,
    so it is treated as a missing observation downstream — excluded from valid
    observations (never a window anchor or target) and imputed as input. This
    mirrors the IMTS arm, which drops such all-zero observations outright, so
    both arms score the same observation set.
    """
    data_copy = data.copy().astype(float)
    valid_mask = ~np.isnan(data_copy).any(axis=1)
    valid_rows = data_copy[valid_mask]
    row_sums = valid_rows.sum(axis=1, keepdims=True)
    normalized = valid_rows / np.where(row_sums == 0, 1.0, row_sums)
    # All-zero valid rows -> NaN (missing); handled as a dropped observation.
    normalized = np.where(row_sums == 0, np.nan, normalized)
    data_copy[valid_mask] = normalized
    return data_copy


def forward_impute(data):
    """Fill each NaN row with the most recent valid (non-NaN) row."""
    data_copy = data.copy().astype(float)
    last_valid = None
    for i in range(len(data_copy)):
        if np.isnan(data_copy[i]).any():
            if last_valid is not None:
                data_copy[i] = last_valid
        else:
            last_valid = data_copy[i].copy()
    return data_copy


def backward_impute(data):
    """Fill each NaN row with the next valid (non-NaN) row."""
    data_copy = data.copy().astype(float)
    last_valid = None
    for i in range(len(data_copy) - 1, -1, -1):
        if np.isnan(data_copy[i]).any():
            if last_valid is not None:
                data_copy[i] = last_valid
        else:
            last_valid = data_copy[i].copy()
    return data_copy


def zero_impute(data):
    """Fill each NaN row with zeros.

    Applied on the abundance scale, before any CLR transform, so the model
    receives a fully dense tensor exactly like the forward/backward-fill arms.
    The pre-imputation validity mask is captured by the caller, so windowing,
    splits and targets are unaffected by the choice of fill.
    """
    return np.nan_to_num(data.copy().astype(float), nan=0.0)


def mean_impute(data):
    """Fill each NaN row with the column-wise mean of the observed rows.

    Series-level *base* fill for ``--impute mean_fill``. The value that actually
    reaches the model is the **window**-local mean, written per sampled window by
    ``_DatasetMicroBase._window_mean_fill``; this pass only guarantees the series
    is dense (``_assert_dense_windows`` requires that) and leaves any consumer
    that reads ``data_x`` / ``data_y`` outside the window path with a sane value
    rather than a NaN.

    Applied on the abundance scale, before any CLR transform, exactly like the
    forward/backward/zero-fill arms. The mean of observed compositional rows is
    itself a composition (a convex combination of rows that each sum to 1), so
    the fill stays on the simplex.
    """
    data_copy = data.copy().astype(float)
    nan_rows = np.isnan(data_copy).any(axis=1)
    if not nan_rows.any():
        return data_copy
    if nan_rows.all():
        # No observation to average; nothing sensible to fill with. Zero it and let
        # _assert_dense_windows speak up if such a series is ever actually sampled.
        return np.nan_to_num(data_copy, nan=0.0)
    data_copy[nan_rows] = data_copy[~nan_rows].mean(axis=0)
    return data_copy


def compute_route_b_windows(valid_indices, n_total, seq_len, pred_len, purge=0):
    """Authoritative Route B windowing — single source of truth.

    Given the FULL-series observed-row indices (``valid_indices``), the total
    number of grid rows (``n_total``) and the row-based ``seq_len`` / ``pred_len``,
    return the observation-anchored windows and their chronological 80/10/10 split.

    Returns ``(starts_all, splits)`` where:
        starts_all — np.ndarray of every valid window start (absolute grid row)
        splits     — dict {'train','val','test'} -> dict with
                        'window_starts'  : np.ndarray of absolute input-start rows
                        'pred_indices'   : list of np.ndarray, each holding the
                                           absolute grid rows of the pred_len
                                           observed targets for that window

    The returned positions are absolute grid-row indices into the FULL series,
    which is exactly the coordinate system used when plotting the raw ground
    truth — so predictions placed at these positions align with ground truth.

    ``purge=1`` removes every training window whose targets reach the first test
    target. The split is taken over window *starts*, and a window's targets lie
    ``seq_len`` rows and up to ``pred_len`` observations later, so without this the
    last training windows can be trained on observations that are later scored as
    test targets (9 of the 111 benchmark settings, 20 windows in total). Test and
    validation windows are unchanged, so every method is still scored on the same
    test targets, and on settings without such overlap the purge is a no-op.
    ``starts_all`` is the unpurged list.
    """
    import math
    vi = np.asarray(valid_indices, dtype=int)
    starts = []
    for r in vi:
        s_end = int(r) + seq_len
        if s_end > n_total:
            break
        if int((vi >= s_end).sum()) >= pred_len:
            starts.append(int(r))
    starts = np.array(starts, dtype=int)
    n = len(starts)
    n_test = math.ceil(0.1 * n)
    n_val = math.ceil((1.0 / 9.0) * (n - n_test))
    n_train = n - n_test - n_val
    split_starts = {
        'train': starts[:n_train],
        'val':   starts[n_train:n_train + n_val],
        'test':  starts[n_train + n_val:],
    }
    if purge and len(split_starts['test']) and len(split_starts['train']):
        first_test_target = int(vi[vi >= int(split_starts['test'][0]) + seq_len][0])
        last_target = np.array([int(vi[vi >= int(r) + seq_len][:pred_len][-1])
                                for r in split_starts['train']])
        split_starts['train'] = split_starts['train'][last_target < first_test_target]
    splits = {}
    for name, ws in split_starts.items():
        pred_indices = []
        for r in ws:
            pred_indices.append(vi[vi >= int(r) + seq_len][:pred_len])
        splits[name] = {'window_starts': ws, 'pred_indices': pred_indices}
    return starts, splits


class _DatasetMicroBase(Dataset):
    """Shared **Route B** windowing for the microbiome regular-grid loaders.

    Route B (WINDOW_PROTOCOL.md): windows are *observation-anchored* - a window
    starts at each observed grid row (stride = 1 observation), spans seq_len grid
    rows (dense), and targets the next pred_len *observed* rows. The 80/10/10
    chronological split is taken over the resulting observation-window list, NOT
    over raw grid rows. Subclasses fill self.data_x / self.data_y (FULL series),
    self.data_stamp (FULL series) and self.valid_indices (FULL-series observed
    rows), then call self._route_b_split().
    """
    def _route_b_split(self):
        _, splits = compute_route_b_windows(
            self.valid_indices, len(self.data_x), self.seq_len, self.pred_len,
            purge=getattr(self.args, 'purge_split', 0)
        )
        flag = {0: 'train', 1: 'val', 2: 'test'}[self.set_type]
        self.window_starts = splits[flag]['window_starts']
        # Absolute grid rows of the pred_len observed targets per window (aligned
        # with self.window_starts); consumed by the abundance visualizer for
        # correct ground-truth alignment.
        self.pred_indices_per_window = splits[flag]['pred_indices']
        # Grid offset of each target from the forecast origin s_end = start + seq_len:
        # offset 0 is the first grid row after the window. Route B targets are the next
        # pred_len *observed* rows, so on a sparse grid these are not 0..pred_len-1.
        # Consumed by the zero-shot path (--zs_align_targets), which forecasts out to
        # the furthest offset and reads each target at its own offset -- the same rule
        # compute_arma.py uses -- instead of scoring grid step k against observation k.
        self.target_offsets = np.array(
            [np.asarray(p, dtype=int) - (int(s) + self.seq_len)
             for s, p in zip(self.window_starts, self.pred_indices_per_window)],
            dtype=int).reshape(len(self.window_starts), self.pred_len)
        # Per-grid-row observation mask, 1.0 = observed BEFORE --impute ran. Shape
        # (n_rows, 1): missingness in these loaders is all-or-nothing per row
        # (orig_valid_mask uses .any(axis=1)), so one column broadcasts across
        # features everywhere the mask is applied and costs a column instead of N.
        # Reconstructed from valid_indices rather than plumbed through each
        # __read_data__ -- exact, because border1 == 0 in all five loaders.
        #
        # run_augmentation_single runs before this and can change len(data_x) while
        # valid_indices still describes the pre-augmentation grid, which would put
        # row_mask out of step with the data. Windowing is already inconsistent in
        # that case; refuse rather than hand RevIN a mask pointing at the wrong rows.
        if getattr(self.args, 'augmentation_ratio', 0) > 0 and \
                getattr(self.args, 'mask_revin', 0):
            raise ValueError(
                f'{type(self).__name__}: --mask_revin is incompatible with '
                f'--augmentation_ratio > 0. Augmentation resizes data_x after '
                f'valid_indices is computed, so the observation mask would no longer '
                f'line up with the series.')
        self.row_mask = np.zeros((len(self.data_x), 1), dtype=np.float32)
        self.row_mask[self.valid_indices] = 1.0
        self._assert_dense_windows()
        self._report_mask_density()

    def _report_mask_density(self):
        """One-line-per-split diagnostic: how many observed rows each window holds.

        Under --mask_revin a window with a single observed row has zero masked
        variance, so it normalises to the all-zero tensor and the model can only
        predict the window mean. That is a property of the sampling grid, not a
        bug, but it is invisible unless something prints it -- so print it.
        """
        if len(self.window_starts) == 0:
            return
        counts = np.array([self.row_mask[s:s + self.seq_len].sum()
                           for s in self.window_starts])
        flag = {0: 'train', 1: 'val', 2: 'test'}[self.set_type]
        print(f'[{type(self).__name__}/{flag}] observed rows per window '
              f'(seq_len={self.seq_len}): min={counts.min():.0f} '
              f'median={np.median(counts):.0f} mean={counts.mean():.1f} '
              f'max={counts.max():.0f}; {(counts < 2).mean():.1%} of '
              f'{len(counts)} windows have <2 observations')

    def _assert_dense_windows(self):
        """Every sampled window must be NaN-free once imputation has run.

        Exception: ``--impute none`` deliberately leaves the input windows unfilled so
        that models with native missing-data handling see the real pattern. That mode
        is gated in run.py to zero_shot_forecast (no RevIN, no training) and to models
        that build an isnan mask, so the reduction hazard described below cannot arise.

        Still required now that ``self.row_mask`` carries missingness downstream:
        ``NaN * 0 == NaN`` in IEEE-754, so a NaN sitting in a masked position would
        poison the masked reduction in RevIN and take the whole batch with it.
        ``--impute`` therefore stays mandatory even under ``--mask_revin``, where
        the imputed *value* no longer matters -- only its finiteness does. A NaN
        slipping through would otherwise surface as a NaN loss hours into a job,
        so fail here, at dataset construction, where the cause is still obvious.
        """
        if self.impute == 'none':
            return
        for s in self.window_starts:
            if np.isnan(self.data_x[s:s + self.seq_len]).any():
                raise ValueError(
                    f'{type(self).__name__}: the window starting at grid row {s} still '
                    f'contains NaN after impute={self.impute!r}. Every sampled window '
                    f'must be dense before it reaches the model.'
                )

    def _window_mean_fill(self, seq_x, seq_y, s_begin):
        """``--impute mean_fill``: fill a window's unobserved rows with its own mean.

        The mean is taken column-wise over the OBSERVED rows of *this input window*
        only (``row_mask == 1``) and written into every unobserved row of the same
        window. That makes the fill window-local: unlike forward/backward/zero fill,
        which are decided once for the whole series, each sampled window carries a
        fill value computed from the ``seq_len`` rows the model is about to see.

        Reading the observed rows straight off the already-imputed ``data_x`` is
        exact, not an approximation: every fill in this module only ever rewrites
        rows that were entirely NaN (missingness is all-or-nothing per row), and CLR
        is row-wise, so an observed row holds the same values under every arm.

        seq_y's label half is the last ``label_len`` rows of the same window, so it
        takes the same window mean. Its prediction half is left alone -- Route B
        targets are observed rows by construction, so nothing there is imputed.

        Called after the seq_x/seq_y slices are built; returns filled copies.
        """
        obs = self.row_mask[s_begin:s_begin + self.seq_len, 0].astype(bool)
        # A Route B window is anchored on an observed row, so obs.any() always holds;
        # the guard costs nothing and keeps this honest if the anchoring ever changes.
        if obs.all() or not obs.any():
            return seq_x, seq_y
        window_mean = seq_x[obs].mean(axis=0)
        seq_x = seq_x.copy()
        seq_x[~obs] = window_mean
        if self.label_len > 0:
            seq_y = seq_y.copy()
            label_obs = obs[self.seq_len - self.label_len:]
            seq_y[:self.label_len][~label_obs] = window_mean
        return seq_x, seq_y

    def _emit(self, index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask):
        """Return one sample; zero-shot runs with --zs_align_targets also get the
        (pred_len,) grid offsets of this window's targets as a 6th element.

        The trained path is untouched: it keeps the 5-tuple, whose 5th element is
        the observed-row mask consumed by --mask_revin.
        """
        if (getattr(self.args, 'task_name', '') == 'zero_shot_forecast'
                and getattr(self.args, 'zs_align_targets', 0)):
            return (seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask,
                    self.target_offsets[index])
        return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask

    def __len__(self):
        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_EastSound(_DatasetMicroBase):
    """
    EastSound microbiome data loader that preserves NaN values exactly as they are.

    Data: Data/Metagenomics_Sci_Data/mts_preprocessed_4h_backup.csv -- the **4-hourly**
    padded grid (132 rows, 128 observed, 3.0% missing).

    There are two padded grids for this dataset and picking the wrong one silently
    rescales every window. `mts_preprocessed.csv` was regenerated in June 2026 on a
    **1-hourly** grid (525 rows, 75.6% missing); with _HOURS_PER_ROW = 4 below, a
    `--seq_len 48` window on that file spans 12 rows = 12 hours holding ~3
    observations, not 48 hours holding 12. The scripts therefore name the 4-hourly
    file explicitly. Irregular-Multivariate-Time-Series-Models/analysis_results/eastsound_variants.py enumerates
    all three readings and calls the mismatched one 'EastSound_TSLib_effective'.

    For prediction:
    - label_len: the number of time steps for overlap/context window between input and prediction
    - pred_len: the number of valid (non-NaN) observations to predict after the input sequence

    The loader will skip NaN rows to find the next pred_len valid observations for prediction.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='mts_preprocessed_4h_backup.csv',
                 target='OT', timeenc=0, freq='h', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]
        # seq_len / label_len arrive in HOURS; rows of the 4-hourly grid are 4 hours
        # apart, so hours // 4 gives row counts. This only holds for the 4-hourly
        # file -- see the class docstring before pointing --data_path elsewhere.
        _HOURS_PER_ROW = 4
        self.args = args
        # info
        if size == None:
            self.seq_len   = (24 * 4 * 4) // _HOURS_PER_ROW
            self.label_len = (24 * 4)     // _HOURS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            # Guard against double-conversion: _build_model triggers one dataset load
            # to update args before model construction; subsequent loads must not
            # re-divide the already-converted row counts.
            if not getattr(args, '_eastsound_size_converted', False):
                self.seq_len   = size[0] // _HOURS_PER_ROW  # hours → rows
                self.label_len = size[1] // _HOURS_PER_ROW  # hours → rows
                args.seq_len   = self.seq_len
                args.label_len = self.label_len
                args._eastsound_size_converted = True
            else:
                self.seq_len   = size[0]  # already in rows
                self.label_len = size[1]
            self.pred_len  = size[2]      # observation count, no conversion
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.use_clr = use_clr
        self.impute = impute

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        local_fp = os.path.join(self.root_path, self.data_path)

        # Read the CSV file
        df_raw = pd.read_csv(local_fp)

        # Split train/val/test: 80% train, 10% val, 10% test
        # Route B: keep the FULL series; the 80/10/10 split is taken over the
        # observation-window list in _route_b_split(), not over raw grid rows.
        border1 = 0
        border2 = len(df_raw)

        # Extract features (all columns except the date column)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # Skip TimepointDate column
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            # For single feature, use the last column if target not specified
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[df_raw.columns[-1:]]

        # Simplex projection: normalize each valid row to sum to 1
        data_np = simplex_projection(df_data.values)
        # Capture original validity mask BEFORE forward imputation
        orig_valid_mask = ~np.isnan(data_np).any(axis=1)
        if self.impute == 'forward_fill':
            data_np = forward_impute(data_np)
        elif self.impute == 'backward_fill':
            data_np = backward_impute(data_np)
        elif self.impute == 'zero_fill':
            data_np = zero_impute(data_np)
        elif self.impute == 'mean_fill':
            # Base fill only; __getitem__ overwrites each window's unobserved rows
            # with that window's own observed mean (see _window_mean_fill).
            data_np = mean_impute(data_np)

        # Apply CLR transformation if requested
        if self.use_clr:
            data = clr_transform(data_np)
        else:
            data = data_np

        # Process timestamp
        df_stamp = df_raw[['TimepointDate']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp['TimepointDate'])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['TimepointDate', 'date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.border1 = border1
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

        # Valid indices reflect the ORIGINAL missingness pattern (before imputation)
        self.valid_indices = np.where(orig_valid_mask[border1:border2])[0]
        self._route_b_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        # For prediction:
        # - r_begin to s_end (label_len time steps): overlap/context window
        # - After s_end: find the next pred_len valid observations to predict

        # Get the label portion (overlap with input, in time steps)
        seq_y_label = self.data_y[r_begin:s_end]
        seq_y_label_mark = self.data_stamp[r_begin:s_end]

        # Get valid indices that are >= s_end (after the input sequence)
        valid_pred_indices = self.valid_indices[self.valid_indices >= s_end]

        if len(valid_pred_indices) >= self.pred_len:
            # Take the first pred_len valid observations
            selected_indices = valid_pred_indices[:self.pred_len]
            seq_y_pred = self.data_y[selected_indices]
            seq_y_pred_mark = self.data_stamp[selected_indices]
        else:
            # Not enough valid observations remaining
            # This should be prevented by __len__, but handle gracefully
            # Take all available valid observations
            if len(valid_pred_indices) > 0:
                seq_y_pred = self.data_y[valid_pred_indices]
                seq_y_pred_mark = self.data_stamp[valid_pred_indices]
            else:
                # No valid observations, take regular indices
                r_end = min(s_end + self.pred_len, len(self.data_y))
                seq_y_pred = self.data_y[s_end:r_end]
                seq_y_pred_mark = self.data_stamp[s_end:r_end]

            # Pad to reach pred_len if necessary
            if len(seq_y_pred) < self.pred_len:
                padding_needed = self.pred_len - len(seq_y_pred)
                if len(seq_y_pred) > 0:
                    # Repeat the last available row
                    last_value = np.repeat(seq_y_pred[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_pred_mark[-1:], padding_needed, axis=0)
                else:
                    # Use the last value from label portion
                    last_value = np.repeat(seq_y_label[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_label_mark[-1:], padding_needed, axis=0)
                seq_y_pred = np.concatenate([seq_y_pred, last_value], axis=0)
                seq_y_pred_mark = np.concatenate([seq_y_pred_mark, last_mark], axis=0)

        # Concatenate label and prediction portions
        seq_y = np.concatenate([seq_y_label, seq_y_pred], axis=0)
        seq_y_mark = np.concatenate([seq_y_label_mark, seq_y_pred_mark], axis=0)

        seq_x = self.data_x[s_begin:s_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        # 5th element: (seq_len, 1) observed-row mask, consumed by --mask_revin.
        # Stock TSLib loaders still return 4-tuples; the exp loop unpacks batch[:4].
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        # Calculate the maximum starting index where we can still have enough valid observations
        # for prediction (pred_len valid observations after the input sequence)
        if len(self.valid_indices) < self.pred_len:
            # Not enough valid observations in the entire dataset
            # Return 0 to indicate no valid samples
            return 0

        # Find the last valid index that allows us to have pred_len valid observations after s_end
        # We need the (pred_len)th valid observation to be available
        last_valid_for_pred = self.valid_indices[-self.pred_len]

        # The maximum s_end is last_valid_for_pred (since we need pred_len valid obs starting from s_end)
        # s_end = s_begin + seq_len, so s_begin = s_end - seq_len
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_SPOT(_DatasetMicroBase):
    """
    SPOT(2022b) microbiome data loader that preserves NaN values exactly as they are.

    Data: Data/SPOT(2022b)/mts_preprocessed/
    Available datasets:
    - Eukaryotic18S.csv (17 features, 163 time points)
    - FreelivingProkaryotic16S.csv (8 features, 163 time points)
    - ParticleAssociatedProkaryotic16S.csv (11 features, 163 time points)
    - PhytoplanktonChloroplast16S.csv (9 features, 163 time points)

    This loader keeps NaN values in the dataset without any imputation.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='Eukaryotic18S.csv',
                 target='OT', timeenc=0, freq='M', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]
        # seq_len / label_len are expressed in months; CSV rows are 1 month apart.
        _MONTHS_PER_ROW = 1
        self.args = args
        # info
        if size == None:
            self.seq_len   = (24 * 4 * 4) // _MONTHS_PER_ROW
            self.label_len = (24 * 4)     // _MONTHS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            self.seq_len   = size[0] // _MONTHS_PER_ROW  # months → rows
            self.label_len = size[1] // _MONTHS_PER_ROW  # months → rows
            self.pred_len  = size[2]                      # observation count, no conversion
        # Sync args so the model is built with row-based dimensions
        args.seq_len   = self.seq_len
        args.label_len = self.label_len
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.use_clr = use_clr
        self.impute = impute

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        local_fp = os.path.join(self.root_path, self.data_path)

        # Read the CSV file
        df_raw = pd.read_csv(local_fp)

        # Split train/val/test: 80% train, 10% val, 10% test
        # Route B: keep the FULL series; the 80/10/10 split is taken over the
        # observation-window list in _route_b_split(), not over raw grid rows.
        border1 = 0
        border2 = len(df_raw)

        # Extract features (all columns except the first unnamed date column)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # Skip 'Unnamed: 0' column
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            # For single feature, use the last column if target not specified
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[df_raw.columns[-1:]]

        # Simplex projection: normalize each valid row to sum to 1
        data_np = simplex_projection(df_data.values)
        # Capture original validity mask BEFORE forward imputation
        orig_valid_mask = ~np.isnan(data_np).any(axis=1)
        if self.impute == 'forward_fill':
            data_np = forward_impute(data_np)
        elif self.impute == 'backward_fill':
            data_np = backward_impute(data_np)
        elif self.impute == 'zero_fill':
            data_np = zero_impute(data_np)
        elif self.impute == 'mean_fill':
            # Base fill only; __getitem__ overwrites each window's unobserved rows
            # with that window's own observed mean (see _window_mean_fill).
            data_np = mean_impute(data_np)

        # Apply CLR transformation if requested
        if self.use_clr:
            data = clr_transform(data_np)
        else:
            data = data_np

        # Process timestamp
        df_stamp = df_raw[[df_raw.columns[0]]][border1:border2]  # Use first column as date
        df_stamp['date'] = pd.to_datetime(df_stamp.iloc[:, 0])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop([df_stamp.columns[0], 'date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.border1 = border1
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

        # Valid indices reflect the ORIGINAL missingness pattern (before imputation)
        self.valid_indices = np.where(orig_valid_mask[border1:border2])[0]
        self._route_b_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        # Get the label portion (overlap with input, in time steps)
        seq_y_label = self.data_y[r_begin:s_end]
        seq_y_label_mark = self.data_stamp[r_begin:s_end]

        # Get valid indices that are >= s_end (after the input sequence)
        valid_pred_indices = self.valid_indices[self.valid_indices >= s_end]

        if len(valid_pred_indices) >= self.pred_len:
            selected_indices = valid_pred_indices[:self.pred_len]
            seq_y_pred = self.data_y[selected_indices]
            seq_y_pred_mark = self.data_stamp[selected_indices]
        else:
            if len(valid_pred_indices) > 0:
                seq_y_pred = self.data_y[valid_pred_indices]
                seq_y_pred_mark = self.data_stamp[valid_pred_indices]
            else:
                r_end = min(s_end + self.pred_len, len(self.data_y))
                seq_y_pred = self.data_y[s_end:r_end]
                seq_y_pred_mark = self.data_stamp[s_end:r_end]

            # Pad to reach pred_len if necessary
            if len(seq_y_pred) < self.pred_len:
                padding_needed = self.pred_len - len(seq_y_pred)
                if len(seq_y_pred) > 0:
                    last_value = np.repeat(seq_y_pred[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_pred_mark[-1:], padding_needed, axis=0)
                else:
                    last_value = np.repeat(seq_y_label[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_label_mark[-1:], padding_needed, axis=0)
                seq_y_pred = np.concatenate([seq_y_pred, last_value], axis=0)
                seq_y_pred_mark = np.concatenate([seq_y_pred_mark, last_mark], axis=0)

        # Concatenate label and prediction portions
        seq_y = np.concatenate([seq_y_label, seq_y_pred], axis=0)
        seq_y_mark = np.concatenate([seq_y_label_mark, seq_y_pred_mark], axis=0)

        seq_x = self.data_x[s_begin:s_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        # 5th element: (seq_len, 1) observed-row mask, consumed by --mask_revin.
        # Stock TSLib loaders still return 4-tuples; the exp loop unpacks batch[:4].
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        if len(self.valid_indices) < self.pred_len:
            return 0

        last_valid_for_pred = self.valid_indices[-self.pred_len]
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_Limony(_DatasetMicroBase):
    """
    Limony microbiome data loader that preserves NaN values exactly as they are.

    Data: Data/limony/mts_preprocessed/
    Available datasets (7 taxonomic levels × 2 variants = 14 datasets):
    - Kingdom_table.csv / Kingdom_table_standard.csv (4 features)
    - Phylum_table.csv / Phylum_table_standard.csv (39 features)
    - Class_table.csv / Class_table_standard.csv (90 features)
    - Order_table.csv / Order_table_standard.csv (205 features)
    - Family_Lineage_table.csv / Family_Lineage_table_standard.csv (346 features)
    - Genus_Clade_table.csv / Genus_Clade_table_standard.csv (575/574 features)
    - Species_Tribe_table.csv / Species_Tribe_table_standard.csv (613/612 features)

    Standard vs non-standard: Standard versions have filtered time points.
    Time points: 6980 (non-standard) or 6576 (standard)
    Date range: 2000-03-15 to 2019-04-24 (non-standard) or 2001-04-23 to 2019-04-24 (standard)

    This loader keeps NaN values in the dataset without any imputation.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='Class_table.csv',
                 target='OT', timeenc=0, freq='D', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]
        # seq_len / label_len are expressed in days; CSV rows are 1 day apart.
        _DAYS_PER_ROW = 1
        self.args = args
        # info
        if size == None:
            self.seq_len   = (24 * 4 * 4) // _DAYS_PER_ROW
            self.label_len = (24 * 4)     // _DAYS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            self.seq_len   = size[0] // _DAYS_PER_ROW  # days → rows
            self.label_len = size[1] // _DAYS_PER_ROW  # days → rows
            self.pred_len  = size[2]                    # observation count, no conversion
        # Sync args so the model is built with row-based dimensions
        args.seq_len   = self.seq_len
        args.label_len = self.label_len
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.use_clr = use_clr
        self.impute = impute

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        local_fp = os.path.join(self.root_path, self.data_path)

        # Read the CSV file
        df_raw = pd.read_csv(local_fp)

        # Split train/val/test: 80% train, 10% val, 10% test
        # Route B: keep the FULL series; the 80/10/10 split is taken over the
        # observation-window list in _route_b_split(), not over raw grid rows.
        border1 = 0
        border2 = len(df_raw)

        # Extract features (all columns except the date column)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # Skip 'date' column
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            # For single feature, use the last column if target not specified
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[df_raw.columns[-1:]]

        # Simplex projection: normalize each valid row to sum to 1
        data_np = simplex_projection(df_data.values)
        # Capture original validity mask BEFORE forward imputation
        orig_valid_mask = ~np.isnan(data_np).any(axis=1)
        if self.impute == 'forward_fill':
            data_np = forward_impute(data_np)
        elif self.impute == 'backward_fill':
            data_np = backward_impute(data_np)
        elif self.impute == 'zero_fill':
            data_np = zero_impute(data_np)
        elif self.impute == 'mean_fill':
            # Base fill only; __getitem__ overwrites each window's unobserved rows
            # with that window's own observed mean (see _window_mean_fill).
            data_np = mean_impute(data_np)

        # Apply CLR transformation if requested
        if self.use_clr:
            data = clr_transform(data_np)
        else:
            data = data_np

        # Process timestamp
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.border1 = border1
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

        # Valid indices reflect the ORIGINAL missingness pattern (before imputation)
        self.valid_indices = np.where(orig_valid_mask[border1:border2])[0]
        self._route_b_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        # Get the label portion (overlap with input, in time steps)
        seq_y_label = self.data_y[r_begin:s_end]
        seq_y_label_mark = self.data_stamp[r_begin:s_end]

        # Get valid indices that are >= s_end (after the input sequence)
        valid_pred_indices = self.valid_indices[self.valid_indices >= s_end]

        if len(valid_pred_indices) >= self.pred_len:
            selected_indices = valid_pred_indices[:self.pred_len]
            seq_y_pred = self.data_y[selected_indices]
            seq_y_pred_mark = self.data_stamp[selected_indices]
        else:
            if len(valid_pred_indices) > 0:
                seq_y_pred = self.data_y[valid_pred_indices]
                seq_y_pred_mark = self.data_stamp[valid_pred_indices]
            else:
                r_end = min(s_end + self.pred_len, len(self.data_y))
                seq_y_pred = self.data_y[s_end:r_end]
                seq_y_pred_mark = self.data_stamp[s_end:r_end]

            # Pad to reach pred_len if necessary
            if len(seq_y_pred) < self.pred_len:
                padding_needed = self.pred_len - len(seq_y_pred)
                if len(seq_y_pred) > 0:
                    last_value = np.repeat(seq_y_pred[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_pred_mark[-1:], padding_needed, axis=0)
                else:
                    last_value = np.repeat(seq_y_label[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_label_mark[-1:], padding_needed, axis=0)
                seq_y_pred = np.concatenate([seq_y_pred, last_value], axis=0)
                seq_y_pred_mark = np.concatenate([seq_y_pred_mark, last_mark], axis=0)

        # Concatenate label and prediction portions
        seq_y = np.concatenate([seq_y_label, seq_y_pred], axis=0)
        seq_y_mark = np.concatenate([seq_y_label_mark, seq_y_pred_mark], axis=0)

        seq_x = self.data_x[s_begin:s_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        # 5th element: (seq_len, 1) observed-row mask, consumed by --mask_revin.
        # Stock TSLib loaders still return 4-tuples; the exp loop unpacks batch[:4].
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        if len(self.valid_indices) < self.pred_len:
            return 0

        last_valid_for_pred = self.valid_indices[-self.pred_len]
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_MovingQiita(_DatasetMicroBase):
    """
    Moving Qiita microbiome data loader that preserves NaN values exactly as they are.

    Data: Data/moving_qiita/split_by_host_site_relative_abundance/padded/
    Available datasets:
    - F4_Tongue_otu_table_padded.csv (293 features, 186 time points)
    - M3_Tongue_otu_table_padded.csv (394 features, 444 time points)

    CSV structure:
    - Column 0: collection_timestamp (date)
    - Column 1: days_since_experiment_start (integer)
    - Columns 2+: OTU features (already in relative abundance, rows sum to 1.0)

    This loader keeps NaN values in the dataset without any imputation.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='F4_Tongue_otu_table_padded.csv',
                 target='OT', timeenc=0, freq='d', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # seq_len / label_len are expressed in days; CSV rows are 1 day apart.
        _DAYS_PER_ROW = 1
        self.args = args
        if size == None:
            self.seq_len   = (24 * 4 * 4) // _DAYS_PER_ROW
            self.label_len = (24 * 4)     // _DAYS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            self.seq_len   = size[0] // _DAYS_PER_ROW  # days → rows
            self.label_len = size[1] // _DAYS_PER_ROW  # days → rows
            self.pred_len  = size[2]                    # observation count, no conversion
        # Sync args so the model is built with row-based dimensions
        args.seq_len   = self.seq_len
        args.label_len = self.label_len
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.use_clr = use_clr
        self.impute = impute

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        local_fp = os.path.join(self.root_path, self.data_path)

        df_raw = pd.read_csv(local_fp)

        # Route B: keep the FULL series; the 80/10/10 split is taken over the
        # observation-window list in _route_b_split(), not over raw grid rows.
        border1 = 0
        border2 = len(df_raw)

        # Extract features (skip collection_timestamp and days_since_experiment_start)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[2:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[df_raw.columns[-1:]]

        # Simplex projection: normalize each valid row to sum to 1
        data_np = simplex_projection(df_data.values)
        # Capture original validity mask BEFORE forward imputation
        orig_valid_mask = ~np.isnan(data_np).any(axis=1)
        if self.impute == 'forward_fill':
            data_np = forward_impute(data_np)
        elif self.impute == 'backward_fill':
            data_np = backward_impute(data_np)
        elif self.impute == 'zero_fill':
            data_np = zero_impute(data_np)
        elif self.impute == 'mean_fill':
            # Base fill only; __getitem__ overwrites each window's unobserved rows
            # with that window's own observed mean (see _window_mean_fill).
            data_np = mean_impute(data_np)

        if self.use_clr:
            data = clr_transform(data_np)
        else:
            data = data_np

        # Process timestamp
        df_stamp = df_raw[['collection_timestamp']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp['collection_timestamp'])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['collection_timestamp', 'date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.border1 = border1
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

        # Valid indices reflect the ORIGINAL missingness pattern (before imputation)
        self.valid_indices = np.where(orig_valid_mask[border1:border2])[0]
        self._route_b_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        seq_y_label = self.data_y[r_begin:s_end]
        seq_y_label_mark = self.data_stamp[r_begin:s_end]

        valid_pred_indices = self.valid_indices[self.valid_indices >= s_end]

        if len(valid_pred_indices) >= self.pred_len:
            selected_indices = valid_pred_indices[:self.pred_len]
            seq_y_pred = self.data_y[selected_indices]
            seq_y_pred_mark = self.data_stamp[selected_indices]
        else:
            if len(valid_pred_indices) > 0:
                seq_y_pred = self.data_y[valid_pred_indices]
                seq_y_pred_mark = self.data_stamp[valid_pred_indices]
            else:
                r_end = min(s_end + self.pred_len, len(self.data_y))
                seq_y_pred = self.data_y[s_end:r_end]
                seq_y_pred_mark = self.data_stamp[s_end:r_end]

            if len(seq_y_pred) < self.pred_len:
                padding_needed = self.pred_len - len(seq_y_pred)
                if len(seq_y_pred) > 0:
                    last_value = np.repeat(seq_y_pred[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_pred_mark[-1:], padding_needed, axis=0)
                else:
                    last_value = np.repeat(seq_y_label[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_label_mark[-1:], padding_needed, axis=0)
                seq_y_pred = np.concatenate([seq_y_pred, last_value], axis=0)
                seq_y_pred_mark = np.concatenate([seq_y_pred_mark, last_mark], axis=0)

        seq_y = np.concatenate([seq_y_label, seq_y_pred], axis=0)
        seq_y_mark = np.concatenate([seq_y_label_mark, seq_y_pred_mark], axis=0)

        seq_x = self.data_x[s_begin:s_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        # 5th element: (seq_len, 1) observed-row mask, consumed by --mask_revin.
        # Stock TSLib loaders still return 4-tuples; the exp loop unpacks batch[:4].
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        if len(self.valid_indices) < self.pred_len:
            return 0

        last_valid_for_pred = self.valid_indices[-self.pred_len]
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_MC_Microbiome(_DatasetMicroBase):
    """
    MC Microbiome dataset for TSLib (regular-grid windowing).

    Reads the daily-padded mts_preprocessed.csv produced by
    MC-prediction/results/data_reformatted/pad_missing_dates.py.
    Missing dates are represented as NaN rows (same convention as
    Dataset_Limony and Dataset_EastSound).

    Data: MC-prediction/results/data_reformatted/mts_preprocessed.csv
    Columns: date, <taxa features...>

    Args:
        args:       TSLib argument namespace
        root_path:  directory containing mts_preprocessed.csv
        data_path:  filename of the padded CSV (default 'mts_preprocessed.csv')
        use_clr:    apply CLR transform after simplex projection
        impute:     imputation method: 'forward_fill', 'backward_fill', 'zero_fill'
                    or 'mean_fill' (window-local; see _window_mean_fill)
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='mts_preprocessed.csv',
                 target='OT', timeenc=0, freq='D', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # seq_len / label_len are expressed in days; CSV rows are 1 day apart.
        _DAYS_PER_ROW = 1
        self.args = args
        if size is None:
            self.seq_len   = (24 * 4 * 4) // _DAYS_PER_ROW
            self.label_len = (24 * 4)     // _DAYS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            self.seq_len   = size[0] // _DAYS_PER_ROW  # days → rows
            self.label_len = size[1] // _DAYS_PER_ROW  # days → rows
            self.pred_len  = size[2]                    # observation count, no conversion
        # Sync args so the model is built with row-based dimensions
        args.seq_len   = self.seq_len
        args.label_len = self.label_len
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.use_clr = use_clr
        self.impute = impute

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        local_fp = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(local_fp)

        # Split train/val/test: 80% train, 10% val, 10% test
        # Route B: keep the FULL series; the 80/10/10 split is taken over the
        # observation-window list in _route_b_split(), not over raw grid rows.
        border1 = 0
        border2 = len(df_raw)

        # Extract features (all columns except 'date')
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # skip 'date' column
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[df_raw.columns[-1:]]

        data_np = df_data.values.astype(float)

        # Simplex projection: normalize each valid row to sum to 1
        data_np = simplex_projection(data_np)
        # Capture original validity mask BEFORE forward imputation
        orig_valid_mask = ~np.isnan(data_np).any(axis=1)
        if self.impute == 'forward_fill':
            data_np = forward_impute(data_np)
        elif self.impute == 'backward_fill':
            data_np = backward_impute(data_np)
        elif self.impute == 'zero_fill':
            data_np = zero_impute(data_np)
        elif self.impute == 'mean_fill':
            # Base fill only; __getitem__ overwrites each window's unobserved rows
            # with that window's own observed mean (see _window_mean_fill).
            data_np = mean_impute(data_np)

        # Apply CLR transformation if requested
        if self.use_clr:
            data = clr_transform(data_np)
        else:
            data = data_np

        # Process timestamp
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.border1 = border1
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(
                self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

        # Valid indices reflect the ORIGINAL missingness pattern (before imputation)
        self.valid_indices = np.where(orig_valid_mask[border1:border2])[0]
        self._route_b_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        seq_y_label = self.data_y[r_begin:s_end]
        seq_y_label_mark = self.data_stamp[r_begin:s_end]

        valid_pred_indices = self.valid_indices[self.valid_indices >= s_end]

        if len(valid_pred_indices) >= self.pred_len:
            selected_indices = valid_pred_indices[:self.pred_len]
            seq_y_pred = self.data_y[selected_indices]
            seq_y_pred_mark = self.data_stamp[selected_indices]
        else:
            if len(valid_pred_indices) > 0:
                seq_y_pred = self.data_y[valid_pred_indices]
                seq_y_pred_mark = self.data_stamp[valid_pred_indices]
            else:
                r_end = min(s_end + self.pred_len, len(self.data_y))
                seq_y_pred = self.data_y[s_end:r_end]
                seq_y_pred_mark = self.data_stamp[s_end:r_end]

            if len(seq_y_pred) < self.pred_len:
                padding_needed = self.pred_len - len(seq_y_pred)
                if len(seq_y_pred) > 0:
                    last_value = np.repeat(seq_y_pred[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_pred_mark[-1:], padding_needed, axis=0)
                else:
                    last_value = np.repeat(seq_y_label[-1:], padding_needed, axis=0)
                    last_mark = np.repeat(seq_y_label_mark[-1:], padding_needed, axis=0)
                seq_y_pred = np.concatenate([seq_y_pred, last_value], axis=0)
                seq_y_pred_mark = np.concatenate([seq_y_pred_mark, last_mark], axis=0)

        seq_y = np.concatenate([seq_y_label, seq_y_pred], axis=0)
        seq_y_mark = np.concatenate([seq_y_label_mark, seq_y_pred_mark], axis=0)

        seq_x = self.data_x[s_begin:s_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        # 5th element: (seq_len, 1) observed-row mask, consumed by --mask_revin.
        # Stock TSLib loaders still return 4-tuples; the exp loop unpacks batch[:4].
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        if len(self.valid_indices) < self.pred_len:
            return 0

        last_valid_for_pred = self.valid_indices[-self.pred_len]
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_Chrismas(Dataset_MC_Microbiome):
    """
    Chrismas (Christmas et al. 2023) daily-grid loader.

    Identical preprocessing/windowing contract to Dataset_MC_Microbiome
    (daily-padded mts_preprocessed CSV: 'date' column + per-taxon relative
    abundances; per-row simplex projection; forward-fill the input; targets are
    the next pred_len *observed* timepoints via the pre-imputation valid mask).

    Data: Data/chrismas_et_al_2023/mts_preprocessed/<level>_table.csv
        Genus_table.csv  (91 taxa)   Species_table.csv (187 taxa)
    """
    pass
