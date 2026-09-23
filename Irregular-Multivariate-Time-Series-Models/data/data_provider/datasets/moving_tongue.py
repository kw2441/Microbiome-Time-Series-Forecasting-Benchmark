# Tongue Microbiome Dataset (Moving Pictures / QIITA)
# Data from Forecasting/Data/moving_qiita/split_by_host_site_relative_abundance/
# Supports: F4_Tongue_otu_table.csv, M3_Tongue_otu_table.csv
import math
import warnings
import os

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from utils.globals import logger
from utils.ExpConfigs import ExpConfigs

warnings.filterwarnings('ignore')

__all__ = ['Data', 'collate_fn', 'collate_fn_patch', 'collate_fn_tpatch']


def clr_transform(data):
    """
    Apply centered log-ratio (CLR) transformation to compositional data.

    CLR(x_i) = log(x_i / geometric_mean(x))

    Args:
        data: numpy array of shape (n_samples, n_features) with relative abundances

    Returns:
        CLR-transformed data of same shape
    """
    # Add small constant to avoid log(0)
    epsilon = 1e-6
    data_safe = data + epsilon

    # Compute geometric mean for each sample (across features)
    geometric_mean = np.exp(np.mean(np.log(data_safe), axis=1, keepdims=True))

    # Apply CLR transformation
    clr_data = np.log(data_safe / geometric_mean)

    return clr_data


def inverse_clr_transform(clr_data):
    """
    Inverse centered log-ratio (CLR) transformation to get back relative abundances.

    Args:
        clr_data: CLR-transformed data

    Returns:
        Relative abundances (non-normalized, need to be divided by sum for proper composition)
    """
    # Exponentiate
    exp_data = np.exp(clr_data)

    # Normalize to sum to 1 (as proportions)
    abundances = exp_data / np.sum(exp_data, axis=1, keepdims=True)

    return abundances


class Data(Dataset):
    '''
    wrapper for Tongue microbiome dataset (irregular time series with missing data)

    - dataset: Tongue OTU relative abundance (Moving Pictures / QIITA)
    - supported files: F4_Tongue_otu_table.csv, M3_Tongue_otu_table.csv
    - tasks: forecasting
    - sampling rate: irregular daily observations with missing dates
    - F4_Tongue: 135 observations over 186 days, 293 OTU taxa
    - M3_Tongue: 374 observations over 445 days, 394 OTU taxa
    - number of samples: created from single time series with sliding window
    '''
    def __init__(
        self,
        configs: ExpConfigs,
        flag: str = 'train',
        **kwargs
    ):
        self.configs = configs
        assert flag in ["train", "val", "test", "test_all"]
        self.flag = flag

        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len

        self.dataset_root_path = configs.dataset_root_path
        self.use_clr = getattr(configs, 'use_clr', False)

        # Load and preprocess the data
        self.preprocess()

        # Split samples into train/val/test
        N_SAMPLES = len(self.samples)
        sample_index_all = torch.arange(N_SAMPLES)
        sample_index_train_val, sample_index_test = train_test_split(
            sample_index_all, test_size=0.1, shuffle=False
        )
        sample_index_train, sample_index_val = train_test_split(
            sample_index_train_val, test_size=1/9, shuffle=False  # (1/9)*0.9 = 0.1 overall → 80/10/10
        )

        if flag == "train":
            self.sample_index = sample_index_train
            if getattr(configs, 'purge_split', 0) and len(sample_index_test) and len(sample_index_train):
                # Drop training windows whose targets reach the first test target, so no
                # observation is both a training target and a test target. Samples are
                # ordered by start, so the first test sample holds the earliest test target.
                # Mirrors Regular-.../micro_loader.py::compute_route_b_windows(purge=1).
                first_test_target = self.samples[int(sample_index_test[0])]['y_obs_first']
                keep = torch.tensor([self.samples[int(i)]['y_obs_last'] < first_test_target
                                     for i in sample_index_train], dtype=torch.bool)
                self.sample_index = sample_index_train[keep]
        elif flag == "val":
            self.sample_index = sample_index_val
        elif flag == "test":
            self.sample_index = sample_index_test
        elif flag == "test_all":
            self.sample_index = sample_index_all
        else:
            raise NotImplementedError(f"Unknown {flag=}")

    def __getitem__(self, index):
        sample_dict = self.samples[self.sample_index[index]]

        x = sample_dict['x']
        x_mark = sample_dict['x_mark']
        x_mask = sample_dict['x_mask']

        # Temporal permutation: shuffle input values and mask (but not timestamps) for sanity check
        if self.flag == "test" and getattr(self.configs, 'permute_test_input', 0):
            n_obs = x.shape[0]
            generator = torch.Generator()
            generator.manual_seed(int(self.sample_index[index].item()) + 42)
            perm = torch.randperm(n_obs, generator=generator)
            x = x[perm]
            x_mask = x_mask[perm]

        # Feature permutation: shuffle feature columns of input values and mask, keeping timestamps
        if self.flag == "test" and getattr(self.configs, 'permute_feature_test_input', 0):
            n_features = x.shape[1]
            generator = torch.Generator()
            generator.manual_seed(int(self.sample_index[index].item()) + 43)
            perm = torch.randperm(n_features, generator=generator)
            x = x[:, perm]
            x_mask = x_mask[:, perm]

        # Full input randomization: shuffle feature columns then shuffle rows, leaving
        # timestamps (x_mark) intact. Uses the original observed values throughout.
        if self.flag == "test" and getattr(self.configs, 'randomize_test_input', 0):
            n_obs = x.shape[0]
            n_features = x.shape[1]
            generator = torch.Generator()
            seed_base = int(self.sample_index[index].item()) + 44
            # Step 1: shuffle feature columns
            generator.manual_seed(seed_base)
            feat_perm = torch.randperm(n_features, generator=generator)
            x = x[:, feat_perm]
            x_mask = x_mask[:, feat_perm]
            # Step 2: shuffle rows (observations), keeping x_mark in place
            if n_obs > 1:
                generator.manual_seed(seed_base + 1)
                row_perm = torch.randperm(n_obs, generator=generator)
                x = x[row_perm]
                x_mask = x_mask[row_perm]

        # WARNING: this is not the final input to the model, they should be processed by collate_fn!
        out = {
            "x": x,
            "x_mark": x_mark,
            "x_mask": x_mask,
            "y": sample_dict['y'],
            "y_mark": sample_dict['y_mark'],
            "y_mask": sample_dict['y_mask'],
            "sample_ID": self.sample_index[index],
            "_configs": self.configs,
        }
        return out

    def __len__(self):
        return len(self.sample_index)

    def preprocess(self):
        """
        Preprocess Tongue microbiome data as irregular time series with missing dates.
        Columns: sample_name, collection_timestamp, days_since_experiment_start, <OTU columns...>
        Data values are already relative abundances (proportions summing to ~1).
        """
        # Load raw data
        df_raw = pd.read_csv(
            os.path.join(self.dataset_root_path, self.configs.dataset_file_name)
        )

        # Parse date column and drop non-feature columns
        df_raw['collection_timestamp'] = pd.to_datetime(df_raw['collection_timestamp'])
        df_raw = df_raw.rename(columns={'collection_timestamp': 'date'})
        df_raw = df_raw.drop(columns=['sample_name', 'days_since_experiment_start'], errors='ignore')

        # Sort by timestamp
        df_raw = df_raw.sort_values('date').reset_index(drop=True)

        # Remove rows where all feature values are missing
        feature_cols = [col for col in df_raw.columns if col != 'date']

        # Drop fully-observed all-zero observations (carry no valid composition).
        # All-NaN / partially-missing rows are kept (masking/imputation handles them).
        _feat = df_raw[feature_cols].apply(pd.to_numeric, errors='coerce')
        _all_zero = _feat.notna().all(axis=1) & (_feat.sum(axis=1) == 0)
        if _all_zero.any():
            logger.info(f"moving_tongue: dropping {int(_all_zero.sum())} fully-observed all-zero observation(s)")
            df_raw = df_raw.loc[~_all_zero].reset_index(drop=True)
        df_raw = df_raw.dropna(subset=feature_cols, how='all').reset_index(drop=True)

        dataset_label = self.configs.dataset_file_name.replace('_otu_table.csv', '')
        logger.info(f"moving_tongue ({dataset_label}): Loaded {len(df_raw)} irregular observations (after removing completely empty rows)")

        # Create samples using sliding window on irregular observations
        # seq_len represents input period in days
        # pred_len represents number of future irregular observations to predict
        self.samples = []
        total_len = len(df_raw)

        # Normalise timestamps within each sample's window: x_mark = (date - window_start) / L_TOTAL_td,
        # so x_mark is in [0, seq_len/L_TOTAL) for input observations and y_mark is in
        # [seq_len/L_TOTAL, 1) for target observations.  This matches the patch-boundary
        # thresholds used in collate_fn_patch: boundary_i = (i+1)*patch_len / L_TOTAL.
        # Option B: L_TOTAL_td is computed per-window from the actual last y-target date,
        # guaranteeing all y_marks < 1 even when data gaps push y-targets far beyond seq_len days.
        seq_len_td = pd.Timedelta(days=self.seq_len)

        # Iterate through each potential starting point
        i = 0
        while i < total_len:
            start_time = df_raw.iloc[i]['date']
            end_time = start_time + seq_len_td

            # Find all observations within the input time window
            x_window = (df_raw['date'] >= start_time) & (df_raw['date'] < end_time)
            x_indices = df_raw[x_window].index

            if len(x_indices) == 0:
                i += 1
                continue

            # Find the next pred_len observations after the input window
            last_x_idx = x_indices[-1]
            if last_x_idx + self.pred_len >= total_len:
                break

            # Prediction sequence - next pred_len irregular observations
            y_indices = range(last_x_idx + 1, last_x_idx + 1 + self.pred_len)
            y_data = df_raw.iloc[y_indices][feature_cols].values

            # Per-window L_TOTAL_td: span from window start to just past the last y-target date.
            # This ensures all y_marks are in [0, 1) regardless of how far the y-targets fall.
            last_y_date = df_raw.iloc[y_indices[-1]]['date']
            L_TOTAL_td = last_y_date - start_time + pd.Timedelta(seconds=1)

            # Input sequence - all observations within seq_len days
            x_data = df_raw.loc[x_indices, feature_cols].values
            x_time = ((df_raw.loc[x_indices, 'date'] - start_time) / L_TOTAL_td).values

            y_time = ((df_raw.iloc[y_indices]['date'] - start_time) / L_TOTAL_td).values

            # Create masks for available (non-NaN) data
            x_mask = ~np.isnan(x_data)
            y_mask = ~np.isnan(y_data)

            # Normalize each time point so all features sum to 1
            # All-zero observations are already dropped in preprocess(), so every
            # fully-observed row here has a positive sum; the guard only protects
            # against residual partially-missing (NaN) rows.
            x_row_sums = np.nansum(x_data, axis=1, keepdims=True)
            x_row_sums = np.where(x_row_sums == 0, 1, x_row_sums)
            x_data = x_data / x_row_sums
            y_row_sums = np.nansum(y_data, axis=1, keepdims=True)
            y_row_sums = np.where(y_row_sums == 0, 1, y_row_sums)
            y_data = y_data / y_row_sums

            # Apply CLR if requested
            if self.use_clr:
                x_data = clr_transform(x_data)
                y_data = clr_transform(y_data)

            # Convert to tensors
            x_tensor = torch.from_numpy(x_data).float()
            y_tensor = torch.from_numpy(y_data).float()
            x_time_tensor = torch.from_numpy(x_time).float()
            y_time_tensor = torch.from_numpy(y_time).float()
            x_mask_tensor = torch.from_numpy(x_mask).float()
            y_mask_tensor = torch.from_numpy(y_mask).float()

            sample = {
                'x': x_tensor,
                'x_mark': x_time_tensor,
                'x_mask': x_mask_tensor,
                'y': y_tensor,
                'y_mark': y_time_tensor,
                'y_mask': y_mask_tensor,
            }
            # Observation indices of this window's first/last target, for --purge_split.
            sample['y_obs_first'] = int(y_indices[0])
            sample['y_obs_last'] = int(y_indices[-1])
            self.samples.append(sample)

            # Move to next starting point (advance by 1 observation)
            i += 1

        # Determine max sequence lengths for padding
        if self.flag != "val":
            self.seq_len_max_irr = 0
            self.pred_len_max_irr = 0
            self.patch_len_max_irr = 0

            SEQ_LEN = self.configs.seq_len
            PRED_LEN = self.configs.pred_len
            PATCH_LEN = self.configs.patch_len

            # Determine maximum actual observations in input/output sequences
            for sample in self.samples:
                if sample['x'].shape[0] > self.seq_len_max_irr:
                    self.seq_len_max_irr = sample['x'].shape[0]
                if sample['y'].shape[0] > self.pred_len_max_irr:
                    self.pred_len_max_irr = sample['y'].shape[0]

                # For patch-based methods, calculate max observations per patch
                if self.configs.collate_fn == "collate_fn_patch":
                    assert SEQ_LEN % PATCH_LEN == 0, f"seq_len {SEQ_LEN} should be divisible by patch_len {PATCH_LEN}"
                    n_patch: int = SEQ_LEN // PATCH_LEN
                    n_patch_y: int = math.ceil(PRED_LEN / PATCH_LEN)

                    patch_i_end_previous = 0
                    for i in range(n_patch):
                        observations = sample['x_mark'] < ((i + 1) * PATCH_LEN / (SEQ_LEN + PRED_LEN))
                        patch_i_end = observations.sum()
                        sample_mask = slice(patch_i_end_previous, patch_i_end)
                        x_patch_i = sample['x'][sample_mask]
                        if len(x_patch_i) > self.patch_len_max_irr:
                            self.patch_len_max_irr = len(x_patch_i)

                        patch_i_end_previous = patch_i_end

                    patch_j_end_previous = 0
                    for j in range(n_patch_y):
                        observations = sample['y_mark'] < (((n_patch + j + 1) * PATCH_LEN) / (SEQ_LEN + PRED_LEN))
                        patch_j_end = observations.sum()
                        sample_mask = slice(patch_j_end_previous, patch_j_end)
                        y_patch_j = sample['y'][sample_mask]
                        if len(y_patch_j) > self.patch_len_max_irr:
                            self.patch_len_max_irr = len(y_patch_j)

                        patch_j_end_previous = patch_j_end

            if self.configs.collate_fn == "collate_fn_patch":
                n_patch: int = SEQ_LEN // PATCH_LEN
                n_patch_y: int = math.ceil(PRED_LEN / PATCH_LEN)
                self.seq_len_max_irr = max(self.seq_len_max_irr, self.patch_len_max_irr * n_patch)
                self.pred_len_max_irr = max(self.pred_len_max_irr, self.patch_len_max_irr * n_patch_y)

            # Create a new field in global configs to pass information to models
            self.configs.seq_len_max_irr = self.seq_len_max_irr
            self.configs.pred_len_max_irr = self.pred_len_max_irr
            if self.configs.collate_fn in ["collate_fn_patch", "collate_fn_tpatch"]:
                self.configs.patch_len_max_irr = self.patch_len_max_irr
                logger.debug(f"{self.configs.patch_len_max_irr=}")
            logger.debug(f"{self.configs.seq_len_max_irr=}")
            logger.debug(f"{self.configs.pred_len_max_irr=}")

        logger.info(f"moving_tongue ({dataset_label}): Created {len(self.samples)} samples using {'CLR transformation' if self.use_clr else 'original relative abundance'}")


def fix_nan_x_mark(x_mark, seq_len, pred_len):
    """Fix NaN values in x_mark timestamps"""
    L_TOTAL = seq_len + pred_len
    BATCH_SIZE, SEQ_LEN_MAX_IRR, _ = x_mark.shape
    indices = torch.linspace(
        start=seq_len / L_TOTAL - 2 * 0.01,
        end=seq_len / L_TOTAL - 0.001,
        steps=SEQ_LEN_MAX_IRR
    ).to(x_mark.device).view(1, -1, 1).repeat(BATCH_SIZE, 1, 1)

    nan_mask = torch.isnan(x_mark)
    x_mark[nan_mask] = indices[nan_mask]

    return x_mark


def fix_nan_y_mark(y_mark):
    """Fix NaN values in y_mark timestamps"""
    BATCH_SIZE, PRED_LEN, _ = y_mark.shape
    indices = torch.linspace(
        start=1 - 2 * 0.01,
        end=1 - 0.001,
        steps=PRED_LEN
    ).to(y_mark.device).view(1, -1, 1).repeat(BATCH_SIZE, 1, 1)

    nan_mask = torch.isnan(y_mark)
    y_mark[nan_mask] = indices[nan_mask]

    return y_mark


def collate_fn(
    batch: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    '''
    Standard collate function for irregular time series
    '''
    configs = batch[0]["_configs"]
    seq_len_max_irr: int = configs.seq_len_max_irr
    pred_len_max_irr: int = configs.pred_len_max_irr

    xs: list[Tensor] = []
    ys: list[Tensor] = []
    x_marks: list[Tensor] = []
    y_marks: list[Tensor] = []
    x_masks: list[Tensor] = []
    y_masks: list[Tensor] = []
    sample_IDs: list[int] = []

    for sample_dict in batch:
        xs.append(sample_dict['x'])
        x_marks.append(sample_dict['x_mark'])
        x_masks.append(sample_dict['x_mask'])
        ys.append(sample_dict['y'])
        y_marks.append(sample_dict['y_mark'])
        y_masks.append(sample_dict['y_mask'])
        sample_IDs.append(sample_dict["sample_ID"])

    ENC_IN = xs[0].shape[-1]

    # Pad sequences to max length
    xs.append(torch.zeros(seq_len_max_irr, ENC_IN))
    x_marks.append(torch.zeros(seq_len_max_irr))
    x_masks.append(torch.zeros(seq_len_max_irr, ENC_IN))
    ys.append(torch.zeros(pred_len_max_irr, ENC_IN))
    y_marks.append(torch.zeros(pred_len_max_irr))
    y_masks.append(torch.zeros(pred_len_max_irr, ENC_IN))

    xs = pad_sequence(xs, batch_first=True, padding_value=float("nan"))
    x_marks = pad_sequence(x_marks, batch_first=True, padding_value=float("nan"))
    x_masks = pad_sequence(x_masks, batch_first=True)
    ys = pad_sequence(ys, batch_first=True, padding_value=float("nan"))
    y_marks = pad_sequence(y_marks, batch_first=True, padding_value=float("nan"))
    y_masks = pad_sequence(y_masks, batch_first=True)

    # Remove padding sample
    xs = xs[:-1]
    x_marks = x_marks[:-1]
    x_masks = x_masks[:-1]
    ys = ys[:-1]
    y_marks = y_marks[:-1]
    y_masks = y_masks[:-1]

    sample_IDs = torch.tensor(sample_IDs).float()

    # Apply manual masking if specified
    if configs.missing_rate > 0:
        flat_mask = x_masks.view(-1)
        flat_x = xs.view(-1)

        available_flat_indices = torch.where(flat_mask == 1)[0]
        num_available = available_flat_indices.size(0)
        num_to_mask = int(configs.missing_rate * num_available)

        if num_to_mask > 0:
            perm = torch.randperm(num_available, device=available_flat_indices.device)
            selected_flat = available_flat_indices[perm[:num_to_mask]]

            flat_x[selected_flat] = torch.nan
            flat_mask[selected_flat] = 0
        else:
            logger.warning(
                f"Number of observations {num_available} * missing rate {configs.missing_rate} = "
                f"{num_to_mask} observations to be masked."
            )

    out = {
        "x": torch.nan_to_num(xs),
        "x_mark": fix_nan_x_mark(x_marks.unsqueeze(-1), seq_len=configs.seq_len, pred_len=configs.pred_len).float(),
        "x_mask": x_masks.float(),
        "y": torch.nan_to_num(ys),
        "y_mark": fix_nan_y_mark(y_marks.unsqueeze(-1)).float(),
        "y_mask": y_masks.float(),
        "sample_ID": sample_IDs
    }
    return out


def collate_fn_patch(
    batch: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    '''
    Patch-based collate function for irregular time series
    '''
    configs = batch[0]["_configs"]
    seq_len_max_irr: int = configs.seq_len_max_irr
    pred_len_max_irr: int = configs.pred_len_max_irr
    patch_len_max_irr: int = configs.patch_len_max_irr

    xs: list[Tensor] = []
    ys: list[Tensor] = []
    x_marks: list[Tensor] = []
    y_marks: list[Tensor] = []
    x_masks: list[Tensor] = []
    y_masks: list[Tensor] = []
    sample_IDs: list[int] = []

    PATCH_LEN = configs.patch_len
    SEQ_LEN = configs.seq_len
    assert SEQ_LEN % PATCH_LEN == 0, f"seq_len {SEQ_LEN} should be divisible by patch_len {PATCH_LEN}"
    n_patch: int = SEQ_LEN // PATCH_LEN
    n_patch_y: int = math.ceil(configs.pred_len / PATCH_LEN)

    L_TOTAL = getattr(configs, 'L_TOTAL', SEQ_LEN + configs.pred_len)

    for sample_dict in batch:
        x = sample_dict['x']
        x_mark = sample_dict['x_mark']
        x_mask = sample_dict['x_mask']
        y = sample_dict['y']
        y_mark = sample_dict['y_mark']
        y_mask = sample_dict['y_mask']
        sample_ID = sample_dict["sample_ID"]

        patch_i_end_previous = 0

        for i in range(n_patch):
            observations = x_mark < ((i + 1) * PATCH_LEN / L_TOTAL)
            patch_i_end = observations.sum()
            sample_mask = slice(patch_i_end_previous, patch_i_end)
            x_patch_i = x[sample_mask]
            if len(x_patch_i) == 0:
                xs.append(torch.full((1, x.shape[-1]), fill_value=float("nan"), device=x.device))
                x_marks.append(torch.zeros((1), device=x.device))
                x_masks.append(torch.zeros((1, x.shape[-1]), device=x.device))
            else:
                xs.append(x_patch_i)
                x_marks.append(x_mark[sample_mask])
                x_masks.append(x_mask[sample_mask])

            patch_i_end_previous = patch_i_end

        patch_j_end_previous = 0

        for j in range(n_patch_y):
            observations = y_mark < (((n_patch + j + 1) * PATCH_LEN) / L_TOTAL)
            patch_j_end = observations.sum()
            sample_mask = slice(patch_j_end_previous, patch_j_end)
            y_patch_j = y[sample_mask]
            if len(y_patch_j) == 0:
                ys.append(torch.full((1, y.shape[-1]), fill_value=float("nan"), device=y.device))
                y_marks.append(torch.zeros((1), device=y.device))
                y_masks.append(torch.zeros((1, y.shape[-1]), device=y.device))
            else:
                ys.append(y_patch_j)
                y_marks.append(y_mark[sample_mask])
                y_masks.append(y_mask[sample_mask])

            patch_j_end_previous = patch_j_end

        sample_IDs.append(sample_ID)

    ENC_IN = xs[0].shape[-1]

    # Pad to patch_len_max_irr
    xs.append(torch.zeros(patch_len_max_irr, ENC_IN))
    x_marks.append(torch.zeros(patch_len_max_irr))
    x_masks.append(torch.zeros(patch_len_max_irr, ENC_IN))
    ys.append(torch.zeros(patch_len_max_irr, ENC_IN))
    y_marks.append(torch.zeros(patch_len_max_irr))
    y_masks.append(torch.zeros(patch_len_max_irr, ENC_IN))

    xs = pad_sequence(xs, batch_first=True, padding_value=float("nan"))
    x_marks = pad_sequence(x_marks, batch_first=True)
    x_masks = pad_sequence(x_masks, batch_first=True)
    ys = pad_sequence(ys, batch_first=True, padding_value=float("nan"))
    y_marks = pad_sequence(y_marks, batch_first=True)
    y_masks = pad_sequence(y_masks, batch_first=True)

    xs = xs[:-1]
    x_marks = x_marks[:-1]
    x_masks = x_masks[:-1]
    ys = ys[:-1]
    y_marks = y_marks[:-1]
    y_masks = y_masks[:-1]

    sample_IDs = torch.tensor(sample_IDs).float()

    if configs.missing_rate > 0:
        flat_mask = x_masks.view(-1)
        flat_x = xs.view(-1)

        available_flat_indices = torch.where(flat_mask == 1)[0]
        num_available = available_flat_indices.size(0)
        num_to_mask = int(configs.missing_rate * num_available)

        if num_to_mask > 0:
            perm = torch.randperm(num_available, device=available_flat_indices.device)
            selected_flat = available_flat_indices[perm[:num_to_mask]]

            flat_x[selected_flat] = torch.nan
            flat_mask[selected_flat] = 0
        else:
            logger.warning(
                f"Number of observations {num_available} * missing rate {configs.missing_rate} = "
                f"{num_to_mask} observations to be masked."
            )

    out = {
        "x": torch.nan_to_num(xs.view(-1, patch_len_max_irr * n_patch, ENC_IN)),
        "x_mark": x_marks.view(-1, patch_len_max_irr * n_patch).unsqueeze(-1).float(),
        "x_mask": x_masks.view(-1, patch_len_max_irr * n_patch, ENC_IN).float(),
        "y": torch.nan_to_num(ys.view(-1, patch_len_max_irr * n_patch_y, ENC_IN)),
        "y_mark": y_marks.view(-1, patch_len_max_irr * n_patch_y).unsqueeze(-1).float(),
        "y_mask": y_masks.view(-1, patch_len_max_irr * n_patch_y, ENC_IN).float(),
        "sample_ID": sample_IDs
    }
    return out


def collate_fn_tpatch(
    batch: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    '''
    tPatchGNN collate function for irregular time series
    '''
    configs = batch[0]["_configs"]

    xs: list[Tensor] = []
    ys: list[Tensor] = []
    x_marks: list[Tensor] = []
    y_marks: list[Tensor] = []
    x_masks: list[Tensor] = []
    y_masks: list[Tensor] = []
    sample_IDs: list[int] = []

    PATCH_LEN = configs.patch_len
    SEQ_LEN = configs.seq_len
    assert SEQ_LEN % PATCH_LEN == 0, f"seq_len {SEQ_LEN} should be divisible by patch_len {PATCH_LEN}"
    n_patch: int = SEQ_LEN // PATCH_LEN
    n_patch_y: int = math.ceil(configs.pred_len / PATCH_LEN)

    L_TOTAL = getattr(configs, 'L_TOTAL', SEQ_LEN + configs.pred_len)

    for sample_dict in batch:
        x = sample_dict['x']
        x_mark = sample_dict['x_mark']
        x_mask = sample_dict['x_mask']
        y = sample_dict['y']
        y_mark = sample_dict['y_mark']
        y_mask = sample_dict['y_mask']
        sample_ID = sample_dict["sample_ID"]

        patch_i_end_previous = 0

        for i in range(n_patch):
            observations = x_mark < ((i + 1) * PATCH_LEN / L_TOTAL)
            patch_i_end = observations.sum()
            sample_mask = slice(patch_i_end_previous, patch_i_end)
            x_patch_i = x[sample_mask]
            for variable in range(x_patch_i.shape[-1]):
                x_patch_i_variable = x_patch_i[:, variable]
                x_mask_patch_i_variable = x_mask[sample_mask, variable]
                non_zero_mask = x_mask_patch_i_variable > 0
                x_patch_i_non_zero = x_patch_i_variable[non_zero_mask]
                if len(x_patch_i_variable) == 0:
                    xs.append(torch.full((1,), fill_value=float("nan"), device=x.device))
                    x_marks.append(torch.zeros((1), device=x.device))
                    x_masks.append(torch.zeros((1), device=x.device))
                else:
                    xs.append(x_patch_i_non_zero)
                    x_marks.append(x_mark[sample_mask][non_zero_mask])
                    x_masks.append(x_mask_patch_i_variable[non_zero_mask])

            patch_i_end_previous = patch_i_end

        patch_j_end_previous = 0

        for j in range(n_patch_y):
            observations = y_mark < (((n_patch + j + 1) * PATCH_LEN) / L_TOTAL)
            patch_j_end = observations.sum()
            sample_mask = slice(patch_j_end_previous, patch_j_end)
            y_patch_j = y[sample_mask]
            for variable in range(y_patch_j.shape[-1]):
                y_patch_j_variable = y_patch_j[:, variable]
                y_mask_patch_j_variable = y_mask[sample_mask, variable]
                non_zero_mask = y_mask_patch_j_variable > 0
                y_patch_j_non_zero = y_patch_j_variable[non_zero_mask]
                if len(y_patch_j_variable) == 0:
                    ys.append(torch.full((1,), fill_value=float("nan"), device=y.device))
                    y_marks.append(torch.zeros((1), device=y.device))
                    y_masks.append(torch.zeros((1), device=y.device))
                else:
                    ys.append(y_patch_j_non_zero)
                    y_marks.append(y_mark[sample_mask][non_zero_mask])
                    y_masks.append(y_mask_patch_j_variable[non_zero_mask])

            patch_j_end_previous = patch_j_end

        sample_IDs.append(sample_ID)

    xs = pad_sequence(xs, batch_first=True, padding_value=float("nan"))
    x_marks = pad_sequence(x_marks, batch_first=True)
    x_masks = pad_sequence(x_masks, batch_first=True)
    ys = pad_sequence(ys, batch_first=True, padding_value=float("nan"))
    y_marks = pad_sequence(y_marks, batch_first=True)
    y_masks = pad_sequence(y_masks, batch_first=True)

    sample_IDs = torch.tensor(sample_IDs).float()

    if configs.missing_rate > 0:
        flat_mask = x_masks.view(-1)
        flat_x = xs.view(-1)

        available_flat_indices = torch.where(flat_mask == 1)[0]
        num_available = available_flat_indices.size(0)
        num_to_mask = int(configs.missing_rate * num_available)

        if num_to_mask > 0:
            perm = torch.randperm(num_available, device=available_flat_indices.device)
            selected_flat = available_flat_indices[perm[:num_to_mask]]

            flat_x[selected_flat] = torch.nan
            flat_mask[selected_flat] = 0
        else:
            logger.warning(
                f"Number of observations {num_available} * missing rate {configs.missing_rate} = "
                f"{num_to_mask} observations to be masked."
            )

    out = {
        "x": torch.nan_to_num(xs),
        "x_mark": x_marks.unsqueeze(-1).float(),
        "x_mask": x_masks.float(),
        "y": torch.nan_to_num(ys),
        "y_mark": y_marks.unsqueeze(-1).float(),
        "y_mask": y_masks.float(),
        "sample_ID": sample_IDs
    }
    return out
