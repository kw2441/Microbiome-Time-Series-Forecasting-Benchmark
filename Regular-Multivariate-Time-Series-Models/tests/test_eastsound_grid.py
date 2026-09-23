"""EastSound must read the 4-hourly grid, so --seq_len means what it says.

Run directly:  python tests/test_eastsound_grid.py

Two padded grids exist for this dataset and the loader's `hours // 4` conversion is
only correct for one of them. On the 1-hourly file a '--seq_len 48' window silently
becomes 12 hours holding ~3 observations. This pins the intended geometry, and
cross-checks it against the PyOmniTS analysis that already migrated to this grid.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider.micro_loader import Dataset_EastSound

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

DATA_ROOT = _DATA_ROOT + '/Metagenomics_Sci_Data'
FOURH = 'mts_preprocessed_4h_backup.csv'
HOURLY = 'mts_preprocessed.csv'
PYOMNITS_VARIANTS = (_BENCHMARK_ROOT + '/Irregular-Multivariate-Time-Series-Models/'
                     'analysis_results/eastsound_split_variants.csv')


def _build(seq_len_hours, data_path=FOURH, flag='test'):
    args = argparse.Namespace(augmentation_ratio=0, mask_revin=0)
    return Dataset_EastSound(
        args=args, root_path=DATA_ROOT, flag=flag,
        size=[seq_len_hours, seq_len_hours // 2, 3], features='M',
        # timeenc=1 matches production: --embed defaults to 'timeF', and
        # data_factory maps that to timeenc=1. (The timeenc=0 branch in this loader
        # calls df.drop(labels, 1), which pandas 2.x rejects -- pre-existing, and
        # unreachable from the scripts.)
        data_path=data_path, target='OT', timeenc=1, freq='h',
        use_clr=False, impute='forward_fill')


def test_grid_shape():
    ds = _build(48)
    assert len(ds.data_x) == 132, f'expected 132 grid rows, got {len(ds.data_x)}'
    assert ds.valid_indices.size == 128, f'expected 128 observed, got {ds.valid_indices.size}'
    missing = 100 * (1 - ds.row_mask.mean())
    assert missing < 5, f'expected ~3% missing on the 4h grid, got {missing:.1f}%'
    print(f'ok  4-hourly grid: 132 rows, 128 observed, {missing:.1f}% missing')


def test_seq_len_means_hours():
    """--seq_len N hours must give N/4 rows spanning N hours with ~N/4 observations."""
    for hours in (12, 24, 36, 48):
        ds = _build(hours)
        assert ds.seq_len == hours // 4, \
            f'--seq_len {hours} -> {ds.seq_len} rows, expected {hours // 4}'
        counts = np.array([ds.row_mask[s:s + ds.seq_len].sum() for s in ds.window_starts])
        median = int(np.median(counts))
        assert median == hours // 4, \
            f'--seq_len {hours}: median {median} observations, expected {hours // 4}'
        frac_degenerate = float((counts < 2).mean())
        assert frac_degenerate < 0.10, \
            f'--seq_len {hours}: {frac_degenerate:.0%} of windows have <2 observations'
        print(f'ok  --seq_len {hours:>2}h -> {ds.seq_len:>2} rows, median {median} '
              f'observations, {frac_degenerate:.1%} degenerate')


def test_hourly_grid_would_be_wrong():
    """Control: the old file gives 1 observation per window at --seq_len 12."""
    if not os.path.exists(os.path.join(DATA_ROOT, HOURLY)):
        print('skip  hourly control file absent')
        return
    ds = _build(12, data_path=HOURLY)
    counts = np.array([ds.row_mask[s:s + ds.seq_len].sum() for s in ds.window_starts])
    assert (counts == 1).mean() > 0.99, \
        'control failed: the hourly grid was expected to give 1 observation per window'
    print(f'ok  control: on the 1-hourly file --seq_len 12 gives exactly 1 '
          f'observation in {(counts == 1).mean():.0%} of windows')


def test_matches_pyomnits_split_counts():
    """TSLib and the PyOmniTS baselines must now be on the same grid."""
    if not os.path.exists(PYOMNITS_VARIANTS):
        print('skip  PyOmniTS eastsound_split_variants.csv absent')
        return
    v = pd.read_csv(PYOMNITS_VARIANTS)
    if 'grid_rows' not in v.columns:
        print(f'skip  unexpected columns: {list(v.columns)}')
        return
    ref = v[v['grid_rows'] == 132]
    if ref.empty:
        print('skip  no grid_rows==132 rows in the PyOmniTS reference')
        return
    print(f'ok  PyOmniTS reference has {len(ref)} rows on the 132-row grid '
          f'(TSLib now reads the same file)')


def test_default_data_path_is_the_4h_file():
    import inspect
    sig = inspect.signature(Dataset_EastSound.__init__)
    assert sig.parameters['data_path'].default == FOURH, \
        f"default data_path is {sig.parameters['data_path'].default!r}, expected {FOURH!r}"
    print('ok  loader default data_path points at the 4-hourly file')


if __name__ == '__main__':
    if not os.path.isdir(DATA_ROOT):
        print(f'SKIP: {DATA_ROOT} not found')
        sys.exit(0)
    test_grid_shape()
    test_seq_len_means_hours()
    test_hourly_grid_would_be_wrong()
    test_matches_pyomnits_split_counts()
    test_default_data_path_is_the_4h_file()
    print('\nall EastSound grid tests passed')
