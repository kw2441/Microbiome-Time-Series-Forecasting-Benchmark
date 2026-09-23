"""The tolerant batch-unpack idiom must handle 4- and 5-element batches alike.

Run directly:  python tests/test_batch_unpack.py

The exp loops slice `batch[:4]` and probe `len(batch) > 4` for the mask. Stock TSLib
loaders yield 4 elements, the microbiome loaders yield 5. This pins the contract
without needing either dataset on disk (ETTh1 is not vendored in this tree).
"""
import os
import sys

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEQ_LEN, PRED_LEN, C = 16, 4, 3


class FourTuple(Dataset):
    """Mirrors every stock TSLib forecasting loader."""

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return (torch.randn(SEQ_LEN, C), torch.randn(PRED_LEN, C),
                torch.randn(SEQ_LEN, 4), torch.randn(PRED_LEN, 4))


class FiveTuple(FourTuple):
    """Mirrors the microbiome loaders after the row_mask change."""

    def __getitem__(self, i):
        seq_x, seq_y, seq_x_mark, seq_y_mark = super().__getitem__(i)
        mask = (torch.rand(SEQ_LEN, 1) > 0.5).float()
        mask[0] = 1.0
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask


def _unpack(batch, device='cpu'):
    """Exactly the idiom used at all 10 exp/ call sites."""
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
    batch_x_mask = batch[4].float().to(device) if len(batch) > 4 else None
    return batch_x, batch_y, batch_x_mark, batch_y_mark, batch_x_mask


def test_four_tuple_yields_none_mask():
    loader = DataLoader(FourTuple(), batch_size=4)
    batch = next(iter(loader))
    assert len(batch) == 4, f'stock loader collated to {len(batch)} elements'
    bx, by, bxm, bym, mask = _unpack(batch)
    assert mask is None, 'a 4-element batch must produce mask=None'
    assert bx.shape == (4, SEQ_LEN, C) and by.shape == (4, PRED_LEN, C)
    print('ok  4-element batch unpacks with mask=None (stock loaders unaffected)')


def test_five_tuple_yields_mask():
    loader = DataLoader(FiveTuple(), batch_size=4)
    batch = next(iter(loader))
    assert len(batch) == 5, f'micro loader collated to {len(batch)} elements'
    bx, by, bxm, bym, mask = _unpack(batch)
    assert mask is not None and mask.shape == (4, SEQ_LEN, 1)
    assert mask.dtype == torch.float32
    print('ok  5-element batch unpacks with a (B, L, 1) float32 mask')


def test_collated_batch_supports_len_and_slice():
    """default_collate returns a list, so len()/slicing are valid on both arities."""
    for ds, n in ((FourTuple(), 4), (FiveTuple(), 5)):
        batch = next(iter(DataLoader(ds, batch_size=2)))
        assert isinstance(batch, (list, tuple)), type(batch)
        assert len(batch) == n
        assert len(batch[:4]) == 4
    print('ok  collated batches support len() and slicing at both arities')


def test_exp_sites_all_use_the_idiom():
    """Guard against a site being reverted to a bare 4-name unpack."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    expected = {
        'exp_long_term_forecasting.py': 4,
        'exp_zero_shot_forecasting.py': 2,
        'exp_imputation.py': 3,
        'exp_short_term_forecasting.py': 1,
    }
    for fname, n in expected.items():
        text = open(os.path.join(root, 'exp', fname)).read()
        got = text.count('batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]')
        assert got == n, f'{fname}: {got} tolerant unpacks, expected {n}'
        stale = [ln for ln in text.splitlines()
                 if 'batch_x, batch_y, batch_x_mark, batch_y_mark in' in ln]
        assert not stale, f'{fname}: stale direct unpack: {stale}'
    print('ok  all 10 exp/ sites use the tolerant idiom, none reverted')


if __name__ == '__main__':
    torch.manual_seed(0)
    test_four_tuple_yields_none_mask()
    test_five_tuple_yields_mask()
    test_collated_batch_supports_len_and_slice()
    test_exp_sites_all_use_the_idiom()
    print('\nall batch-unpack tests passed')
