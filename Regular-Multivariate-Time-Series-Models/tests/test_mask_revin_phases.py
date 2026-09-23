"""--mask_revin must be applied in training, validation AND testing.

Run directly:  python tests/test_mask_revin_phases.py

Threading the mask into one loop and not another would be silent: the run would
finish, the numbers would look plausible, and only the masked phases would actually
be fill-independent. So this drives the real Exp_Long_Term_Forecast through a short
run and records, per phase, whether every RevIN 'norm' call received a mask.

The argparse parser is rebuilt from run.py itself (it lives under __main__, so it
cannot be imported) to get the real defaults rather than a hand-copied set.
"""
import argparse
import os
import re
import shutil
import sys
from collections import defaultdict

import torch

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LIMONY_ROOT = (_DATA_ROOT + '/'
               'limony/mts_preprocessed')
STORAGE = os.path.join(
    os.environ.get('TMPDIR', '/tmp'), 'mask_revin_phase_check')


def build_args(argv):
    """Rebuild run.py's parser verbatim and parse argv with it."""
    src = open(os.path.join(ROOT, 'run.py')).read()
    start = src.index('parser = argparse.ArgumentParser')
    end = src.index('args = parser.parse_args()')
    block = re.sub(r'^    ', '', src[start:end], flags=re.M)
    ns = {'argparse': argparse}
    exec(block, ns)
    return ns['parser'].parse_args(argv)


def main():
    if not os.path.isdir(LIMONY_ROOT):
        print(f'SKIP: {LIMONY_ROOT} not found')
        return 0

    args = build_args([
        '--task_name', 'long_term_forecast', '--is_training', '1',
        '--model_id', 'phasecheck', '--model', 'DLinear', '--data', 'Chrismas',
        '--root_path', LIMONY_ROOT, '--data_path', 'Class_table_standard.csv',
        '--features', 'M', '--freq', 'd',
        '--seq_len', '30', '--label_len', '15', '--pred_len', '3',
        '--enc_in', '90', '--dec_in', '90', '--c_out', '90',
        '--train_epochs', '1', '--itr', '1', '--batch_size', '16',
        '--revin', '1', '--mask_revin', '1', '--impute', 'forward_fill',
        '--storage', STORAGE, '--save_arrays', '0', '--save_split_arrays', '0',
        '--use_gpu', 'False', '--des', 'phasecheck',
    ])
    args.device = torch.device('cpu')
    args.use_gpu = False

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    from layers.StandardNorm import Normalize

    exp = Exp_Long_Term_Forecast(args)
    assert exp.use_mask_revin, 'Exp did not pick up --mask_revin'

    # Record every RevIN norm call and whether it carried a mask, tagged by phase.
    calls = defaultdict(lambda: {'masked': 0, 'unmasked': 0})
    phase = {'name': 'train'}
    orig = Normalize.forward

    def spy(self, x, mode, mask=None):
        if mode == 'norm':
            calls[phase['name']]['masked' if mask is not None else 'unmasked'] += 1
        return orig(self, x, mode, mask)

    Normalize.forward = spy

    orig_vali, orig_test = exp.vali, exp.test

    def vali_wrapped(*a, **kw):
        prev, phase['name'] = phase['name'], 'vali'
        try:
            return orig_vali(*a, **kw)
        finally:
            phase['name'] = prev

    def test_wrapped(*a, **kw):
        prev, phase['name'] = phase['name'], 'test'
        try:
            return orig_test(*a, **kw)
        finally:
            phase['name'] = prev

    exp.vali, exp.test = vali_wrapped, test_wrapped

    try:
        setting = 'Chrismas/phasecheck/30_3/phasecheck/0'
        exp.train(setting)
        exp.test(setting)
    finally:
        Normalize.forward = orig
        shutil.rmtree(STORAGE, ignore_errors=True)

    print()
    ok = True
    for ph in ('train', 'vali', 'test'):
        c = calls[ph]
        status = 'ok ' if (c['masked'] > 0 and c['unmasked'] == 0) else 'FAIL'
        if status == 'FAIL':
            ok = False
        print(f'  {status} {ph:<6} norm calls: masked={c["masked"]:<5} unmasked={c["unmasked"]}')

    unknown = set(calls) - {'train', 'vali', 'test'}
    if unknown:
        ok = False
        print(f'  FAIL unexpected phases recorded: {unknown}')

    if not ok:
        print('\nmask_revin is NOT applied uniformly across all three phases')
        return 1
    print('\nmask_revin applied in training, validation and testing; '
          'no unmasked normalisation anywhere')
    return 0


if __name__ == '__main__':
    sys.exit(main())
