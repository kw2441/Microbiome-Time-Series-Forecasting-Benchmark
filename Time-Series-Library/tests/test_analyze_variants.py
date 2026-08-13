"""analyze_results variant plumbing: _mrevin1 must not disturb existing _revin1 panels.

Run directly:  python tests/test_analyze_variants.py

The dangerous failure mode is silent: before the fix _canonical_name hardcoded
'revin1', so an _mrevin1 row was renamed into the _revin1 panel and then dropped by
drop_duplicates -- corrupting figures that had nothing to do with the new arm. These
tests pin the separation and the no-regression property.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyze_results as ar


def _row(model, dataset, value=1.0, metric='MAE (right)', seq_pred='30_3'):
    return {'model_name': model, 'dataset_name': dataset, 'seq_pred': seq_pred,
            'metric_name': metric, 'mean': value, 'std': 0.0, 'n_iters': 5,
            'eval_config_tag': 'eval_lossbray_curtis_softmax0_simplexproj1',
            'method_type': ar.classify_method_type(model)}


def test_detect_variant():
    cases = {
        'Chrismas_Genus_ffill_revin1': 'revin1',
        'Chrismas_Genus_mrevin1': 'mrevin1',
        'Chrismas_Genus_ffill_revin0': 'revin0',
        'Limony_Class_standard_NaN_norm1': 'revin1',      # legacy spelling
        'EastSound_zfill': None,                           # zero-shot, no suffix
    }
    for name, want in cases.items():
        got = ar._detect_variant(name)
        assert got == want, f'{name}: got {got!r}, want {want!r}'
    # the near-miss that must NOT be treated as plain revin1
    assert not 'x_mrevin1'.endswith('_revin1'), 'suffix overlap assumption broken'
    print('ok  _detect_variant maps every spelling, incl. legacy _norm1')


def test_variants_land_in_separate_panels():
    df = pd.DataFrame([
        _row('DLinear', 'DLinear_Chrismas_Genus_ffill_revin1', 1.0),
        _row('DLinear', 'DLinear_Chrismas_Genus_mrevin1', 2.0),
    ])
    out = ar._canonicalize_datasets(df)
    names = set(out['dataset_name'])

    assert 'Chrismas_Genus_ffill_revin1' in names, names
    assert 'Chrismas_Genus_ffill_mrevin1' in names, names
    # mrevin1 is fill-agnostic, so it is duplicated into every fill panel
    assert 'Chrismas_Genus_zfill_mrevin1' in names, names
    # and crucially the two arms did not collide: both values survive.
    # 1 revin1 row (already fill-tagged ffill) + 1 mrevin1 row per fill panel.
    assert len(out) == 1 + len(ar._FILLS), out[['dataset_name', 'mean']].to_string()
    vals = dict(zip(out['dataset_name'], out['mean']))
    assert vals['Chrismas_Genus_ffill_revin1'] == 1.0
    assert vals['Chrismas_Genus_ffill_mrevin1'] == 2.0
    print('ok  revin1 and mrevin1 land in separate panels; neither is dropped')


def test_mrevin1_does_not_perturb_existing_revin1_rows():
    """No-regression: canonicalising with or without mrevin1 present must give
    byte-identical revin1 rows."""
    base = [
        _row('DLinear', 'DLinear_Chrismas_Genus_ffill_revin1', 1.0),
        _row('PatchTST', 'PatchTST_Limony_Class_zfill_revin1', 3.0),
        _row('MeanForecast', 'Chrismas_Genus_NaN_norm1', 9.0),
        _row('Chronos2', 'Chronos2_EastSound_ffill', 5.0),
    ]
    before = ar._canonicalize_datasets(pd.DataFrame(base))
    after = ar._canonicalize_datasets(pd.DataFrame(
        base + [_row('DLinear', 'DLinear_Chrismas_Genus_mrevin1', 2.0)]))

    b = before[before['dataset_name'].str.endswith('_revin1')].reset_index(drop=True)
    a = after[after['dataset_name'].str.endswith('_revin1')].reset_index(drop=True)
    b = b.sort_values(list(b.columns)).reset_index(drop=True)
    a = a.sort_values(list(a.columns)).reset_index(drop=True)

    assert b.equals(a), (
        'adding an mrevin1 row changed the revin1 panels:\n'
        f'before:\n{b.to_string()}\nafter:\n{a.to_string()}')
    print(f'ok  adding mrevin1 leaves all {len(b)} revin1 rows byte-identical')


def test_baselines_and_zero_shot_appear_in_every_variant():
    df = pd.DataFrame([
        _row('MeanForecast', 'Chrismas_Genus_NaN_norm1', 9.0),
        _row('Chronos2', 'Chronos2_Chrismas_Genus_ffill', 5.0),
    ])
    out = ar._canonicalize_datasets(df)
    for model in ('MeanForecast', 'Chronos2'):
        got = set(out.loc[out['model_name'] == model, 'dataset_name'])
        for variant in ar._VARIANTS:
            assert any(n.endswith('_' + variant) for n in got), \
                f'{model} missing from {variant} panels: {got}'
    print('ok  baselines and zero-shot models appear in every variant panel')


def test_variant_suffix_lists_include_mrevin1():
    src = open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'analyze_results.py')).read()
    n = src.count("'_mrevin1', '_revin0', '_revin1', '_norm1', '_softmax1'")
    assert n == 2, f'expected _mrevin1 in both suffix tuples, found {n}'
    assert '_divmean1' not in src, '_divmean1 should have been removed'
    assert ar._base_dataset_name('Chrismas_Genus_mrevin1') == 'Chrismas_Genus'
    print('ok  both _VARIANT_SUFFIXES tuples updated; _divmean1 gone')


if __name__ == '__main__':
    test_detect_variant()
    test_variants_land_in_separate_panels()
    test_mrevin1_does_not_perturb_existing_revin1_rows()
    test_baselines_and_zero_shot_appear_in_every_variant()
    test_variant_suffix_lists_include_mrevin1()
    print('\nall analyze_results variant tests passed')
