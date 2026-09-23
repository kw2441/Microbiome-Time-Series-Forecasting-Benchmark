"""Unit tests for the mask-aware branch of layers.StandardNorm.Normalize.

Run directly:  python tests/test_masked_revin.py

These cover the properties the --mask_revin feature rests on: that the unmasked path
is untouched, that the masked path makes the --impute fill value irrelevant, and that
the degenerate windows behave rather than producing NaN.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from layers.StandardNorm import Normalize


def _mk(B=8, L=96, C=7, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, L, C, generator=g, dtype=torch.float64).to(dtype)


def test_all_ones_mask_matches_unmasked():
    """An all-ones mask must reproduce the unmasked statistics.

    Not bit-identical: torch.mean/torch.var reduce in a different order from
    (x*m).sum()/n. Asserting the float64 residual is ~1e-12 while float32 is ~1e-6 is
    what shows the gap is accumulation order and not a different formula.
    """
    for dtype, tol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        x = _mk(seed=1, dtype=dtype)
        mask = torch.ones(x.shape[0], x.shape[1], 1, dtype=dtype)

        plain = Normalize(x.shape[-1], affine=False)
        masked = Normalize(x.shape[-1], affine=False)

        out_plain = plain(x.clone(), 'norm')
        out_masked = masked(x.clone(), 'norm', mask=mask)

        assert torch.isfinite(out_masked).all()
        d = (out_plain - out_masked).abs().max().item()
        assert d < tol, f'{dtype}: all-ones mask diverged by {d:.3e} (tol {tol:.0e})'

        dm = (plain.mean - masked.mean).abs().max().item()
        ds = (plain.stdev - masked.stdev).abs().max().item()
        assert dm < tol and ds < tol, f'{dtype}: stats diverged mean={dm:.3e} std={ds:.3e}'
    print('ok  all-ones mask matches unmasked (float32 <1e-6, float64 <1e-12)')


def test_fill_invariance_is_bitwise():
    """The value sitting in a masked position must not affect the output at all.

    This is the property that makes --mask_revin runs fill-agnostic, so it is asserted
    with torch.equal rather than a tolerance: the fill only ever multiplies by zero.
    """
    x = _mk(B=4, L=32, C=5, seed=2)
    mask = (torch.rand(4, 32, 1, generator=torch.Generator().manual_seed(3)) > 0.4).float()
    mask[:, 0, :] = 1.0  # Route B anchors every window on an observed row

    outs = []
    for fill in (0.0, 1e3, -7.5, float(x.mean())):
        xf = torch.where(mask.bool().expand_as(x), x, torch.full_like(x, fill))
        outs.append(Normalize(x.shape[-1], affine=False)(xf, 'norm', mask=mask))

    for i, o in enumerate(outs[1:], start=1):
        assert torch.equal(outs[0], o), f'fill variant {i} changed the normalised output'

    # And the fill really is gone: masked positions are exactly zero.
    zeroed = outs[0] * (1 - mask)
    assert torch.equal(zeroed, torch.zeros_like(zeroed)), 'masked positions are not exactly 0'
    print('ok  fill invariance is bitwise, masked positions exactly 0')


def test_single_observation_window_is_all_zero():
    """One observed row => zero variance => the whole normalised window is 0.

    Documented behaviour, not a bug: with a single observation there is no scale to
    estimate, so the model sees nothing and the denormalised prediction collapses to
    the window mean.
    """
    x = _mk(B=2, L=12, C=3, seed=4)
    mask = torch.zeros(2, 12, 1)
    mask[:, 0, :] = 1.0

    layer = Normalize(x.shape[-1], affine=False)
    out = layer(x.clone(), 'norm', mask=mask)

    assert torch.equal(out, torch.zeros_like(out)), 'single-observation window is not all-zero'
    assert torch.allclose(layer.stdev, torch.full_like(layer.stdev, layer.eps ** 0.5))
    # The observed row's value survives in the stats, so denorm still recovers it.
    back = layer(out, 'denorm')
    assert torch.allclose(back[:, 0, :], x[:, 0, :], atol=1e-5)
    print('ok  single-observation window normalises to exactly zero, denorm recovers it')


def test_all_missing_window_is_finite():
    """The clamp(min=1) guard: an empty mask must not divide by zero."""
    x = _mk(B=2, L=10, C=4, seed=5)
    mask = torch.zeros(2, 10, 1)

    layer = Normalize(x.shape[-1], affine=False)
    out = layer(x.clone(), 'norm', mask=mask)

    assert torch.isfinite(out).all(), 'all-missing window produced NaN/Inf'
    assert torch.isfinite(layer.mean).all() and torch.isfinite(layer.stdev).all()
    assert torch.equal(out, torch.zeros_like(out))
    print('ok  all-missing window stays finite (clamp guard)')


def test_unmasked_path_matches_canonical_formula():
    """Regression guard for TimeMixer / TimeFilter, which call Normalize without a mask.

    Compares against the canonical RevIN formula written out inline, so this fails if
    the unmasked branch is ever accidentally routed through the masked arithmetic.
    """
    for affine in (False, True):
        for subtract_last in (False, True):
            x = _mk(B=3, L=24, C=6, seed=6)
            layer = Normalize(x.shape[-1], affine=affine, subtract_last=subtract_last)
            out = layer(x.clone(), 'norm')

            dim2reduce = (1,)
            stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + 1e-5)
            if subtract_last:
                ref = x - x[:, -1, :].unsqueeze(1)
            else:
                ref = x - torch.mean(x, dim=dim2reduce, keepdim=True)
            ref = ref / stdev
            if affine:
                ref = ref * layer.affine_weight + layer.affine_bias

            assert torch.equal(out, ref), (
                f'unmasked path diverged (affine={affine}, subtract_last={subtract_last})')

            # round-trip
            assert torch.allclose(layer(out, 'denorm'), x, atol=1e-4)

    # non_norm short-circuits both branches
    x = _mk(B=2, L=8, C=3, seed=7)
    nn_layer = Normalize(x.shape[-1], affine=False, non_norm=True)
    assert torch.equal(nn_layer(x.clone(), 'norm'), x)
    print('ok  unmasked path is bit-identical to the canonical formula (all option combos)')


def test_mask_shapes_broadcast():
    """(B, L, 1) and (B, L, C) masks must both work; per-row is what micro_loader emits."""
    x = _mk(B=3, L=16, C=4, seed=8)
    m1 = (torch.rand(3, 16, 1, generator=torch.Generator().manual_seed(9)) > 0.3).float()
    m1[:, 0, :] = 1.0
    mc = m1.expand(-1, -1, x.shape[-1]).contiguous()

    a = Normalize(x.shape[-1], affine=False)(x.clone(), 'norm', mask=m1)
    b = Normalize(x.shape[-1], affine=False)(x.clone(), 'norm', mask=mc)
    assert torch.allclose(a, b, atol=1e-6), '(B,L,1) and (B,L,C) masks disagree'
    print('ok  (B, L, 1) and (B, L, C) masks agree')


if __name__ == '__main__':
    test_all_ones_mask_matches_unmasked()
    test_fill_invariance_is_bitwise()
    test_single_observation_window_is_all_zero()
    test_all_missing_window_is_finite()
    test_unmasked_path_matches_canonical_formula()
    test_mask_shapes_broadcast()
    print('\nall masked-RevIN unit tests passed')
