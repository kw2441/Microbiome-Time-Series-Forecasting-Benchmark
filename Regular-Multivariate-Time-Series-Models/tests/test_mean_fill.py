"""--impute mean_fill must fill each window's missing rows with its observed mean.

Also checks that observed rows and row_mask are unchanged and no NaN remains.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider.micro_loader import (
    Dataset_EastSound, Dataset_Limony, Dataset_MovingQiita, Dataset_SPOT,
)

# Site paths: BENCHMARK_ROOT (repo root) and DATA_ROOT (datasets).
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

# (label, class, root_path, data_path, freq, seq_len, label_len, pred_len);
# seq_len is in hours for EastSound, grid rows elsewhere.
CASES = [
    ('EastSound', Dataset_EastSound,
     f'{DATA_ROOT}/Metagenomics_Sci_Data', 'mts_preprocessed_4h_backup.csv',
     'h', 48, 24, 3),
    ('Limony/Genus', Dataset_Limony,
     f'{DATA_ROOT}/limony/mts_preprocessed', 'Genus_Clade_table_standard.csv',
     'd', 30, 15, 3),
    ('MovingQiita/F4_Tongue', Dataset_MovingQiita,
     f'{DATA_ROOT}/moving_qiita/split_by_host_site_relative_abundance/padded',
     'F4_Tongue_otu_table_padded.csv', 'd', 30, 15, 3),
    ('SPOT/Eukaryotic18S', Dataset_SPOT,
     f'{DATA_ROOT}/SPOT/mts_preprocessed', 'Eukaryotic18S.csv', 'm', 24, 12, 3),
]


def _build(case, impute, flag='test'):
    _, cls, root, path, freq, seq_len, label_len, pred_len = case
    # Fresh Namespace per build: EastSound converts seq_len in place.
    args = argparse.Namespace(augmentation_ratio=0, mask_revin=0, seq_len=seq_len,
                              label_len=label_len, pred_len=pred_len)
    # timeenc=1, as data_factory passes under the default --embed timeF.
    return cls(args=args, root_path=root, data_path=path, flag=flag,
               size=[seq_len, label_len, pred_len], features='M', target='OT',
               timeenc=1, freq=freq, use_clr=False, impute=impute)


def test_window_rows_equal_that_windows_observed_mean(case):
    """The core contract: unobserved row == mean over the SAME window's observed rows."""
    name = case[0]
    ds = _build(case, 'mean_fill')
    assert len(ds) > 0, f'{name}: empty test split'

    n_windows_with_gaps = 0
    for i in range(len(ds)):
        seq_x, seq_y = ds[i][0], ds[i][1]
        s = ds.window_starts[i]
        obs = ds.row_mask[s:s + ds.seq_len, 0].astype(bool)
        assert not np.isnan(seq_x).any(), f'{name}: NaN in window {i}'
        if obs.all():
            continue
        n_windows_with_gaps += 1
        expected = seq_x[obs].mean(axis=0)
        got = seq_x[~obs]
        assert np.allclose(got, expected[None, :], rtol=0, atol=0), (
            f'{name}: window {i} filled rows are not the window mean '
            f'(max |diff| = {np.abs(got - expected[None, :]).max():.3e})')
        # The label half of seq_y is the tail of the same window, same mean.
        if ds.label_len > 0:
            lab_obs = obs[ds.seq_len - ds.label_len:]
            if not lab_obs.all():
                assert np.allclose(seq_y[:ds.label_len][~lab_obs], expected[None, :],
                                   rtol=0, atol=0), \
                    f'{name}: seq_y label half of window {i} does not carry the window mean'

    print(f'ok  {name}: {n_windows_with_gaps}/{len(ds)} windows had gaps; every '
          f'filled row equals its own window mean')
    return n_windows_with_gaps


def test_fill_is_window_local(case):
    """A shared missing row must be filled differently in different windows."""
    name = case[0]
    ds = _build(case, 'mean_fill')
    # row -> list of (window index, filled value) for every window covering it
    seen = {}
    for i in range(len(ds)):
        seq_x = ds[i][0]
        s = ds.window_starts[i]
        obs = ds.row_mask[s:s + ds.seq_len, 0].astype(bool)
        for off in np.where(~obs)[0]:
            seen.setdefault(s + int(off), []).append(seq_x[off])

    shared = {r: v for r, v in seen.items() if len(v) > 1}
    if not shared:
        print(f'--  {name}: no missing row is covered by two windows; locality '
              f'untestable here (vacuously satisfied)')
        return
    differing = sum(1 for v in shared.values()
                    if not np.allclose(v[0], v[-1], rtol=0, atol=0))
    assert differing > 0, (
        f'{name}: every multiply-covered missing row got an identical fill in all '
        f'{len(shared)} cases -- the fill is behaving like a series-level mean')
    print(f'ok  {name}: {differing}/{len(shared)} multiply-covered missing rows get a '
          f'window-dependent fill')


def test_observations_and_mask_survive(case):
    """mean_fill must change only the missing rows -- observations and mask are data."""
    name = case[0]
    ds_mean = _build(case, 'mean_fill')
    ds_zero = _build(case, 'zero_fill')
    ds_fwd = _build(case, 'forward_fill')

    for other, label in ((ds_zero, 'zero_fill'), (ds_fwd, 'forward_fill')):
        assert np.array_equal(ds_mean.row_mask, other.row_mask), \
            f'{name}: row_mask differs between mean_fill and {label}'
        assert np.array_equal(ds_mean.window_starts, other.window_starts), \
            f'{name}: window_starts differ between mean_fill and {label}'
        obs = ds_mean.row_mask[:, 0].astype(bool)
        assert np.allclose(ds_mean.data_x[obs], other.data_x[obs], rtol=0, atol=0), \
            f'{name}: mean_fill perturbed OBSERVED rows relative to {label}'

    # Control: the fill arms must differ on missing rows.
    missing = ~ds_mean.row_mask[:, 0].astype(bool)
    if missing.any():
        i0 = ds_mean.window_starts[0]
        covered = missing.copy()
        covered[:i0] = False
        if covered.any():
            assert not np.allclose(ds_mean.data_x[covered], ds_zero.data_x[covered]), \
                f'{name}: control failed -- mean_fill and zero_fill agree on missing rows'
    print(f'ok  {name}: observed rows, row_mask and windowing identical across arms')


if __name__ == '__main__':
    for case in CASES:
        print(f'\n=== {case[0]} ===')
        test_window_rows_equal_that_windows_observed_mean(case)
        test_fill_is_window_local(case)
        test_observations_and_mask_survive(case)
    print('\nall mean_fill checks passed')
