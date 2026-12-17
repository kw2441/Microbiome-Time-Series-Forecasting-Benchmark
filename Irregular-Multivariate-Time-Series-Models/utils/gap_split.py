"""Gapped chronological split for the observation-anchored microbiome datasets (--split_gap 1).

The same rule as gap_split_positions in the MTS fork's data_provider/micro_loader.py and --gap-split
in compute_arma.py, so all methods train, select and test on the same windows.
"""
import torch


def gap_split_indices(samples, sample_index_train, sample_index_val, sample_index_test):
    """Return (train, val) sample indices with no target shared between splits.

    ``samples`` are ordered by window start and carry ``y_obs_first`` / ``y_obs_last``,
    the observation indices of each window's first and last target (non-decreasing
    in the window order). The test windows are left exactly as in the ungapped 80/10/10
    split. Validation becomes the last ``len(sample_index_val)`` windows whose every
    target precedes the first test target, and training every earlier window whose
    every target precedes the first validation target.
    """
    n_val = len(sample_index_val)
    t0 = int(sample_index_test[0])
    first_test_target = samples[t0]['y_obs_first']
    cand = [i for i in range(t0) if samples[i]['y_obs_last'] < first_test_target]
    if not cand:
        raise ValueError('gap split: no validation window ends before the first test target')
    val = cand[-n_val:]
    first_val_target = samples[val[0]]['y_obs_first']
    train = [i for i in range(val[0]) if samples[i]['y_obs_last'] < first_val_target]
    if not train:
        raise ValueError('gap split: no training window ends before the first validation target')
    dtype = sample_index_train.dtype if torch.is_tensor(sample_index_train) else torch.long
    return torch.tensor(train, dtype=dtype), torch.tensor(val, dtype=dtype)
