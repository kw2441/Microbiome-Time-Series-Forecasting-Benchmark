import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from utils.timefeatures import time_features
from utils.augmentation import run_augmentation_single


def clr_transform(data):
    """CLR transform; adds 1e-6 to non-NaN values, NaN preserved."""
    epsilon = 1e-6
    data_copy = data.copy().astype(float)
    # Add epsilon to non-NaN values; NaN stays NaN and propagates through log
    data_safe = np.where(np.isnan(data_copy), np.nan, data_copy + epsilon)
    log_data = np.log(data_safe)
    geometric_mean = np.exp(np.nanmean(log_data, axis=1, keepdims=True))
    return np.log(data_safe / geometric_mean)


def inverse_clr_transform(clr_data):
    """Inverse CLR back to relative abundances (rows sum to 1); NaN preserved."""
    exp_data = np.exp(clr_data)
    return exp_data / np.nansum(exp_data, axis=1, keepdims=True)


def simplex_projection(data):
    """Normalise each non-NaN row to sum to 1; all-zero rows become NaN (missing), as in the IMTS arm."""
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
    """Fill NaN rows with zeros (abundance scale, before CLR)."""
    return np.nan_to_num(data.copy().astype(float), nan=0.0)


def mean_impute(data):
    """Fill NaN rows with the observed column means (base fill for --impute mean_fill).

    The model sees the window-local mean from _DatasetMicroBase._window_mean_fill.
    """
    data_copy = data.copy().astype(float)
    nan_rows = np.isnan(data_copy).any(axis=1)
    if not nan_rows.any():
        return data_copy
    if nan_rows.all():
        # Nothing observed to average; zero-fill.
        return np.nan_to_num(data_copy, nan=0.0)
    data_copy[nan_rows] = data_copy[~nan_rows].mean(axis=0)
    return data_copy


def gap_split_positions(first_target, last_target, n_train, n_val):
    """Positions of the gapped train and validation windows (--split_gap 1).

    first_target / last_target: position of each window's first and last target, windows
    ordered by start. Test windows (positions n_train + n_val onward) are unchanged.
    Validation is the last n_val windows whose every target precedes the first test target;
    training is every earlier window whose every target precedes the first validation
    target. The IMTS fork applies the same rule (utils/gap_split.py, compute_arma.py).
    """
    first_target = np.asarray(first_target)
    last_target = np.asarray(last_target)
    t0 = n_train + n_val
    cand = np.flatnonzero(last_target[:t0] < first_target[t0])
    if len(cand) == 0:
        raise ValueError('gap split: no validation window ends before the first test target')
    val = cand[-n_val:]
    train = np.flatnonzero(last_target[:val[0]] < first_target[val[0]])
    if len(train) == 0:
        raise ValueError('gap split: no training window ends before the first validation target')
    return train, val


def compute_anchored_windows(valid_indices, n_total, seq_len, pred_len, purge=0, gap=0):
    """Observation-anchored windows and their chronological 80/10/10 split.

    Returns (starts_all, splits): every window start, and per split the absolute
    window_starts and pred_indices (grid rows of the pred_len observed targets).
    purge=1 drops training windows whose targets reach the first test target. gap=1
    (benchmark) applies gap_split_positions, so no observation is a target in two splits.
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
    if gap and n_train > 0 and n_val > 0 and n_test > 0:
        first_t = np.array([int(vi[vi >= int(r) + seq_len][0]) for r in starts])
        last_t = np.array([int(vi[vi >= int(r) + seq_len][:pred_len][-1]) for r in starts])
        tr, va = gap_split_positions(first_t, last_t, n_train, n_val)
        split_starts['train'] = starts[tr]
        split_starts['val'] = starts[va]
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
    """Shared observation-anchored windowing for the microbiome regular-grid loaders.

    Subclasses set data_x, data_y, data_stamp and valid_indices on the full series,
    then call _anchored_split().
    """
    def _anchored_split(self):
        _, splits = compute_anchored_windows(
            self.valid_indices, len(self.data_x), self.seq_len, self.pred_len,
            purge=getattr(self.args, 'purge_split', 0),
            gap=getattr(self.args, 'split_gap', 0)
        )
        flag = {0: 'train', 1: 'val', 2: 'test'}[self.set_type]
        self.window_starts = splits[flag]['window_starts']
        # Grid rows of each window's observed targets (used by the visualizer).
        self.pred_indices_per_window = splits[flag]['pred_indices']
        # Grid offset of each target after the window (0 = first row after it); used by
        # --zs_align_targets.
        self.target_offsets = np.array(
            [np.asarray(p, dtype=int) - (int(s) + self.seq_len)
             for s, p in zip(self.window_starts, self.pred_indices_per_window)],
            dtype=int).reshape(len(self.window_starts), self.pred_len)
        # (n_rows, 1) mask, 1 = observed before --impute (missingness is per row). It is
        # rebuilt from valid_indices, which augmentation would invalidate.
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
        """Print how many observed rows each split's windows hold."""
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
        """Every sampled window must be NaN-free after imputation (NaN * 0 = NaN in RevIN).

        --impute none is exempt; run.py limits it to zero-shot models that handle NaN.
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
        """--impute mean_fill: fill the window's unobserved rows with its observed mean.

        The label half of seq_y gets the same mean; targets are observed. Returns filled copies.
        """
        obs = self.row_mask[s_begin:s_begin + self.seq_len, 0].astype(bool)
        # Windows are anchored on an observed row, so obs.any() always holds.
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
        """Return one sample; zero-shot runs with --zs_align_targets also get the targets'
        grid offsets as a 6th element, and --target_time 1 the target times
        tau_j = d_j / seq_len, d_j = grid steps from the last input step to target j.
        """
        if (getattr(self.args, 'task_name', '') == 'zero_shot_forecast'
                and getattr(self.args, 'zs_align_targets', 0)):
            return (seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask,
                    self.target_offsets[index])
        if int(getattr(self.args, 'target_time', 0) or 0):
            tau = (self.target_offsets[index] + 1).astype(np.float32) / np.float32(self.seq_len)
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask, tau
        return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask

    def __len__(self):
        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_EastSound(_DatasetMicroBase):
    """EastSound loader on the 4-hourly grid (mts_preprocessed_4h_backup.csv), NaN preserved.

    Windows are given in hours (// 4 = rows), which is only correct for this file;
    targets are the next pred_len observed rows.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='mts_preprocessed_4h_backup.csv',
                 target='OT', timeenc=0, freq='h', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]; seq_len/label_len in hours, 4 hours per row.
        _HOURS_PER_ROW = 4
        self.args = args
        # info
        if size == None:
            self.seq_len   = (24 * 4 * 4) // _HOURS_PER_ROW
            self.label_len = (24 * 4)     // _HOURS_PER_ROW
            self.pred_len  = 24 * 4
        else:
            # Convert only once; the dataset is loaded again after _build_model.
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

        # Keep the full series; the 80/10/10 split is over windows (_anchored_split).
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
            # Base fill only; __getitem__ applies each window's mean (_window_mean_fill).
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
        self._anchored_split()

    def __getitem__(self, index):
        s_begin = self.window_starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len

        # Label half: r_begin to s_end; then the next pred_len observed rows.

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
            # Too few observations left (prevented by __len__); take what is available.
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
        # 5th element: (seq_len, 1) observed-row mask for --mask_revin.
        seq_x_mask = self.row_mask[s_begin:s_end]

        if self.impute == 'mean_fill':
            seq_x, seq_y = self._window_mean_fill(seq_x, seq_y, s_begin)

        return self._emit(index, seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_mask)

    def __len__(self):
        # Need pred_len observations after the input window.
        if len(self.valid_indices) < self.pred_len:
            # Too few observations in the whole series.
            return 0

        # The pred_len-th observation from the end.
        last_valid_for_pred = self.valid_indices[-self.pred_len]

        # Latest start with s_end (= s_begin + seq_len) at or before that observation.
        max_start_idx = last_valid_for_pred - self.seq_len

        return len(self.window_starts)

    def inverse_transform(self, data):
        return data


class Dataset_SPOT(_DatasetMicroBase):
    """SPOT loader (Data/SPOT/mts_preprocessed/), NaN preserved; one row per month."""
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='Eukaryotic18S.csv',
                 target='OT', timeenc=0, freq='M', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]; in months, one row per month.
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

        # Keep the full series; the 80/10/10 split is over windows (_anchored_split).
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
            # Base fill only; __getitem__ applies each window's mean (_window_mean_fill).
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
        self._anchored_split()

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
        # 5th element: (seq_len, 1) observed-row mask for --mask_revin.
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
    """Limony loader (Data/limony/mts_preprocessed/), NaN preserved; one row per day."""
    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='Class_table.csv',
                 target='OT', timeenc=0, freq='D', seasonal_patterns=None,
                 use_clr=False, impute='forward_fill'):
        # size [seq_len, label_len, pred_len]; in days, one row per day.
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

        # Keep the full series; the 80/10/10 split is over windows (_anchored_split).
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
            # Base fill only; __getitem__ applies each window's mean (_window_mean_fill).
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
        self._anchored_split()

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
        # 5th element: (seq_len, 1) observed-row mask for --mask_revin.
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
    """Moving Pictures tongue loader (Data/moving_qiita/.../padded/), NaN preserved; one row per day.

    Columns: collection_timestamp, days_since_experiment_start, OTU relative abundances.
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

        # Keep the full series; the 80/10/10 split is over windows (_anchored_split).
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
            # Base fill only; __getitem__ applies each window's mean (_window_mean_fill).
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
        self._anchored_split()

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
        # 5th element: (seq_len, 1) observed-row mask for --mask_revin.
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
    """MC-prediction dataset on its daily-padded grid (mts_preprocessed.csv); NaN rows are missing dates."""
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

        # Keep the full series; the 80/10/10 split is over windows (_anchored_split).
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
            # Base fill only; __getitem__ applies each window's mean (_window_mean_fill).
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
        self._anchored_split()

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
        # 5th element: (seq_len, 1) observed-row mask for --mask_revin.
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
    """Chrismas (Christmas et al. 2023) daily-grid loader; same contract as Dataset_MC_Microbiome."""
    pass
