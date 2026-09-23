"""Verify micro_loader emits a correct per-row observation mask.

Run directly:  python tests/test_micro_loader_mask.py

Checks the three things --mask_revin depends on: the mask reaches the batch with the
right shape, it really is the pre-imputation validity pattern, and it is identical
across --impute arms (which is what makes masked runs fill-agnostic).
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider.micro_loader import Dataset_Chrismas, forward_impute, zero_impute

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

LIMONY_ROOT = (_DATA_ROOT + '/'
               'limony/mts_preprocessed')
SEQ_LEN, LABEL_LEN, PRED_LEN = 30, 15, 3


def _args():
    return argparse.Namespace(
        augmentation_ratio=0, mask_revin=0, seq_len=SEQ_LEN,
        label_len=LABEL_LEN, pred_len=PRED_LEN,
    )


def _build(impute, flag='test'):
    return Dataset_Chrismas(
        args=_args(), root_path=LIMONY_ROOT, flag=flag,
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features='M',
        data_path='Class_table_standard.csv', target='OT', timeenc=0, freq='d',
        use_clr=False, impute=impute,
    )


def test_batch_carries_mask():
    ds = _build('forward_fill')
    loader = DataLoader(ds, batch_size=4, shuffle=False, drop_last=False)
    batch = next(iter(loader))

    assert len(batch) == 5, f'expected a 5-element batch, got {len(batch)}'
    mask = batch[4]
    B = batch[0].shape[0]
    assert mask.shape == (B, SEQ_LEN, 1), f'mask shape {tuple(mask.shape)} != (B, {SEQ_LEN}, 1)'
    assert mask.dtype == torch.float32, f'mask dtype {mask.dtype} != float32'
    assert set(mask.unique().tolist()) <= {0.0, 1.0}, 'mask is not binary'
    print(f'ok  batch is a 5-tuple, mask {tuple(mask.shape)} {mask.dtype}, binary')


def test_route_b_anchors_on_observed_row():
    """Every window starts on an observation, so masked count >= 1 always holds.

    This is the real guarantee behind RevIN's clamp(min=1) -- the clamp is a
    belt-and-braces guard, not something the sampler actually relies on.
    """
    for flag in ('train', 'val', 'test'):
        ds = _build('forward_fill', flag=flag)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        seen = 0
        for batch in loader:
            mask = batch[4]
            assert (mask[:, 0, :] == 1.0).all(), f'{flag}: a window does not start observed'
            assert (mask.sum(dim=1) >= 1).all(), f'{flag}: a window has zero observations'
            seen += mask.shape[0]
        print(f'ok  {flag}: all {seen} windows anchor on an observed row')


def test_row_mask_is_the_pre_impute_pattern():
    """row_mask must equal ~isnan(data) computed before --impute ran."""
    ds = _build('forward_fill')
    rebuilt = np.zeros((len(ds.data_x), 1), dtype=np.float32)
    rebuilt[ds.valid_indices] = 1.0
    assert np.array_equal(ds.row_mask, rebuilt), 'row_mask != valid_indices indicator'

    # A forward-filled row that was originally NaN is a duplicate of its predecessor;
    # the mask must mark it missing even though the values are now finite.
    assert not np.isnan(ds.data_x).any(), 'data_x still holds NaN after impute'
    n_missing = int((ds.row_mask == 0).sum())
    assert n_missing > 0, 'Chrismas should have missing rows; mask says none'
    print(f'ok  row_mask matches the pre-impute validity pattern '
          f'({n_missing}/{len(ds.row_mask)} rows missing, '
          f'{100 * n_missing / len(ds.row_mask):.1f}%)')


def test_mask_is_identical_across_impute_arms():
    """The mask describes the data, not the fill -- so it cannot depend on --impute."""
    ff = _build('forward_fill')
    zf = _build('zero_fill')

    assert np.array_equal(ff.row_mask, zf.row_mask), 'row_mask differs between fills'
    assert np.array_equal(ff.window_starts, zf.window_starts), 'window_starts differ'
    # The data itself must differ, or the test proves nothing.
    assert not np.array_equal(ff.data_x, zf.data_x), 'ffill and zfill produced identical data'

    # And the imputed rows are exactly the ones the mask marks missing.
    missing = ff.row_mask[:, 0] == 0
    assert np.allclose(zf.data_x[missing], 0.0), 'zero_fill did not zero the masked rows'
    print('ok  mask is fill-independent; zero_fill zeroes exactly the masked rows')


def test_observed_rows_survive_imputation_untouched():
    """Blanking masked rows inverts imputation exactly -- what MC_prediction relies on."""
    ff = _build('forward_fill')
    zf = _build('zero_fill')
    observed = ff.row_mask[:, 0] == 1
    assert np.allclose(ff.data_x[observed], zf.data_x[observed]), \
        'observed rows differ between fills; imputation is not confined to missing rows'
    print('ok  observed rows are identical across fills (imputation is invertible)')


if __name__ == '__main__':
    if not os.path.isdir(LIMONY_ROOT):
        print(f'SKIP: {LIMONY_ROOT} not found')
        sys.exit(0)
    test_batch_carries_mask()
    test_route_b_anchors_on_observed_row()
    test_row_mask_is_the_pre_impute_pattern()
    test_mask_is_identical_across_impute_arms()
    test_observed_rows_survive_imputation_untouched()
    print('\nall micro_loader mask tests passed')
