"""End-to-end: under --mask_revin, results must not depend on --impute.

Run directly:  python tests/test_fill_invariance.py

Masked statistics read observed rows only and unobserved rows are re-zeroed, so the
fill value never reaches the model. This drives a real Autoformer (encoder-decoder, so
dec_inp is exercised) over one deterministic batch under forward_fill and zero_fill
and requires the encoder input, decoder input and outputs to be bitwise equal.

Also checks the MC_prediction adjacency, which is learned outside RevIN and only
becomes fill-independent because _mc_graph_series blanks the imputed rows.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_model_module(name):
    """Import models/<name>.py directly.

    `from models import X` executes models/__init__.py, which pulls in Koopa ->
    data_factory -> m4 -> patoolib; patoolib is not installed in this env and has
    nothing to do with what is under test.
    """
    spec = importlib.util.spec_from_file_location(
        f'_direct_{name}', os.path.join(ROOT, 'models', f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

from data_provider.micro_loader import Dataset_Chrismas
from layers.StandardNorm import Normalize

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


def _args(mask_revin):
    return argparse.Namespace(
        augmentation_ratio=0, mask_revin=mask_revin, revin=1,
        seq_len=SEQ_LEN, label_len=LABEL_LEN, pred_len=PRED_LEN,
    )


def _ds(impute, mask_revin=1):
    return Dataset_Chrismas(
        args=_args(mask_revin), root_path=LIMONY_ROOT, flag='test',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features='M',
        data_path='Class_table_standard.csv', target='OT', timeenc=0, freq='d',
        use_clr=False, impute=impute,
    )


class _Harness:
    """The exact norm -> dec_inp -> denorm sequence the exp loop performs."""

    def __init__(self, mask_revin, enc_in):
        self.args = _args(mask_revin)
        self.revin_layer = Normalize(enc_in, affine=False)
        self.use_mask_revin = bool(mask_revin)

    def run(self, batch):
        batch_x, batch_y, _, _ = batch[:4]
        mask = batch[4].float() if len(batch) > 4 else None
        batch_x = batch_x.float()
        batch_y = batch_y.float()

        x = self.revin_layer(batch_x, 'norm',
                             mask=(mask if self.use_mask_revin else None))
        means, stdev = self.revin_layer.mean, self.revin_layer.stdev

        dec_inp = torch.zeros_like(batch_y[:, -PRED_LEN:, :]).float()
        dec_inp = torch.cat([batch_y[:, :LABEL_LEN, :], dec_inp], dim=1).float()
        dec_inp[:, :LABEL_LEN, :] = (dec_inp[:, :LABEL_LEN, :] - means) / stdev
        if self.use_mask_revin and mask is not None:
            dec_inp[:, :LABEL_LEN, :] = dec_inp[:, :LABEL_LEN, :] * mask[:, -LABEL_LEN:, :]
        return x, dec_inp


def _first_batch(impute):
    ds = _ds(impute)
    return ds, next(iter(DataLoader(ds, batch_size=8, shuffle=False)))


def test_encoder_and_decoder_inputs_are_fill_invariant():
    ds_ff, b_ff = _first_batch('forward_fill')
    ds_zf, b_zf = _first_batch('zero_fill')

    # sanity: the raw data really does differ between the two arms
    assert not torch.equal(b_ff[0], b_zf[0]), 'ffill and zfill gave identical raw input'

    h = _Harness(mask_revin=1, enc_in=b_ff[0].shape[-1])
    x_ff, dec_ff = h.run(b_ff)
    x_zf, dec_zf = h.run(b_zf)

    assert torch.equal(x_ff, x_zf), 'encoder input differs between fills under --mask_revin'
    assert torch.equal(dec_ff, dec_zf), 'decoder input differs between fills under --mask_revin'
    print('ok  encoder AND decoder inputs are bitwise identical across ffill/zfill')

    # control: without the mask the two arms must genuinely diverge, otherwise the
    # test above would pass for the wrong reason.
    h0 = _Harness(mask_revin=0, enc_in=b_ff[0].shape[-1])
    x0_ff, _ = h0.run(b_ff)
    x0_zf, _ = h0.run(b_zf)
    assert not torch.equal(x0_ff, x0_zf), \
        'without --mask_revin the fills should differ; control failed'
    print('ok  control: without --mask_revin the two fills DO differ')


def test_model_outputs_are_fill_invariant():
    """Same weights, same batch, two fills -> identical Autoformer output."""
    Autoformer = _load_model_module('Autoformer')

    ds_ff, b_ff = _first_batch('forward_fill')
    _, b_zf = _first_batch('zero_fill')
    enc_in = b_ff[0].shape[-1]

    cfg = argparse.Namespace(
        task_name='long_term_forecast', seq_len=SEQ_LEN, label_len=LABEL_LEN,
        pred_len=PRED_LEN, output_attention=False, enc_in=enc_in, dec_in=enc_in,
        # embed='fixed' matches the loader's timeenc=0 stamps (month/day/weekday/hour
        # as integers); 'timeF' would expect freq_map['d']==3 float columns instead.
        c_out=enc_in, d_model=16, embed='fixed', freq='d', dropout=0.0, factor=1,
        n_heads=2, d_ff=32, moving_avg=25, activation='gelu', e_layers=1, d_layers=1,
        revin=1, mask_revin=1,
    )
    torch.manual_seed(0)
    model = Autoformer.Model(cfg).float().eval()

    outs = []
    for b in (b_ff, b_zf):
        h = _Harness(mask_revin=1, enc_in=enc_in)
        x, dec_inp = h.run(b)
        with torch.no_grad():
            out = model(x, b[2].float(), dec_inp, b[3].float())
        outs.append(h.revin_layer(out[:, -PRED_LEN:, :], 'denorm'))

    assert torch.equal(outs[0], outs[1]), 'Autoformer outputs differ between fills'
    assert torch.isfinite(outs[0]).all(), 'non-finite outputs'
    print('ok  Autoformer outputs are bitwise identical across ffill/zfill')


def test_mc_prediction_adjacency_is_fill_invariant():
    """The graph is learned outside RevIN; blanking imputed rows is what fixes it."""
    build_graph_matrix = _load_model_module('MC_prediction').build_graph_matrix

    adjs = []
    for impute in ('forward_fill', 'zero_fill'):
        ds = _ds(impute)
        data_x = np.asarray(ds.data_x).copy()
        data_x[ds.row_mask[:, 0] == 0] = np.nan          # what _mc_graph_series does
        n_obs = int(np.isfinite(data_x).all(axis=1).sum())
        assert n_obs >= 2, f'{impute}: only {n_obs} complete rows, graph would degenerate'
        adjs.append(build_graph_matrix(data_x))

    assert np.array_equal(adjs[0], adjs[1]), 'MC_prediction adjacency differs between fills'
    print(f'ok  MC_prediction adjacency identical across fills '
          f'({adjs[0].shape[0]}x{adjs[0].shape[1]}, learned from observed rows only)')

    # control: the un-blanked (imputed) arrays give different graphs, which is the
    # behaviour this change removes.
    raw = [np.asarray(_ds(i).data_x) for i in ('forward_fill', 'zero_fill')]
    a_ff, a_zf = build_graph_matrix(raw[0]), build_graph_matrix(raw[1])
    assert not np.array_equal(a_ff, a_zf), \
        'control failed: imputed arrays already gave identical graphs'
    print('ok  control: on the imputed arrays the adjacency DOES differ')


if __name__ == '__main__':
    if not os.path.isdir(LIMONY_ROOT):
        print(f'SKIP: {LIMONY_ROOT} not found')
        sys.exit(0)
    test_encoder_and_decoder_inputs_are_fill_invariant()
    test_model_outputs_are_fill_invariant()
    test_mc_prediction_adjacency_is_fill_invariant()
    print('\nall fill-invariance tests passed')
