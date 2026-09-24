"""Build the benchmark's per-setting score matrix from the two arms' result files.

A *setting* is one series observed through one input window T_in and scored at one
horizon h. This script

  1. enumerates the designed settings (Materials and Methods, Training configuration),
  2. keeps the admissible ones -- h no larger than the median number of observed rows
     in the input windows of the training split -- computing that median from the data
     with the same observation-anchored windowing the loaders use,
  3. selects, for each of the 33 methods, the result rows of the configuration the
     paper reports (IMTS: PyOmniTS, RevIN; MTS: Time-Series-Library, mask-aware RevIN;
     zero-shot: missing values passed through; ARMA and the naive rules: PyOmniTS), and
  4. writes the Bray-Curtis matrix (methods x settings), the matching seed-to-seed SD
     matrix, and a settings table.

Inputs are the results_summary.csv files written by each arm's analyze_results.py.

Usage:
    python analysis/build_score_matrix.py [--tslib-csv PATH] [--pyomnits-csv PATH]
        [--out-dir PATH] [--with-genus-species]
Paths default to $BENCHMARK_ROOT (else this repository) and $DATA_ROOT (else ./Data).
"""
import argparse
import math
import os
import re

import numpy as np
import pandas as pd

ROOT = os.environ.get('BENCHMARK_ROOT',
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get('DATA_ROOT', os.path.join(ROOT, 'Data'))
REG = os.path.join(ROOT, 'Regular-Multivariate-Time-Series-Models')
IRR = os.path.join(ROOT, 'Irregular-Multivariate-Time-Series-Models')
TSLIB_TAG = 'eval_lossbray_curtis_softmax0_simplexproj1'
PYO_TAG = 'eval_lossBrayCurtisLoss_softmax0_simplexproj1'

# series -> (grid file relative to DATA, grid rows per T_in unit, designed T_in values)
SERIES = {
    'limony Kingdom': ('limony/mts_preprocessed/Kingdom_table_standard.csv', 1, (30, 180, 360)),
    'limony Phylum': ('limony/mts_preprocessed/Phylum_table_standard.csv', 1, (30, 180, 360)),
    'limony Class': ('limony/mts_preprocessed/Class_table_standard.csv', 1, (30, 180, 360)),
    'limony Order': ('limony/mts_preprocessed/Order_table_standard.csv', 1, (30, 180, 360)),
    'limony Family': ('limony/mts_preprocessed/Family_Lineage_table_standard.csv', 1, (30, 180, 360)),
    'East Sound': ('Metagenomics_Sci_Data/mts_preprocessed_4h_backup.csv', 4, (12, 24, 36, 48)),
    'SPOT free-living 16S': ('SPOT/mts_preprocessed/FreelivingProkaryotic16S.csv', 1, (12, 24, 36, 48)),
    'SPOT particle 16S': ('SPOT/mts_preprocessed/ParticleAssociatedProkaryotic16S.csv', 1, (12, 24, 36, 48)),
    'SPOT chloroplast 16S': ('SPOT/mts_preprocessed/PhytoplanktonChloroplast16S.csv', 1, (12, 24, 36, 48)),
    'SPOT euk. 18S': ('SPOT/mts_preprocessed/Eukaryotic18S.csv', 1, (12, 24, 36, 48)),
    'F4_Tongue': ('moving_qiita/split_by_host_site_relative_abundance/padded/F4_Tongue_otu_table_padded.csv', 1, (15, 30)),
    'M3_Tongue': ('moving_qiita/split_by_host_site_relative_abundance/padded/M3_Tongue_otu_table_padded.csv', 1, (15, 30, 180, 360)),
}
EXCLUDED = {  # reported separately (Results): limony at the two finest levels
    'limony Genus': ('limony/mts_preprocessed/Genus_Clade_table_standard.csv', 1, (30, 180, 360)),
    'limony Species': ('limony/mts_preprocessed/Species_Tribe_table_standard.csv', 1, (30, 180, 360)),
}
HORIZONS = (3, 5, 10)

# dataset-name stem in either results file -> series
STEM = {
    'EastSound': 'East Sound',
    'SPOT_FreelivingProkaryotic': 'SPOT free-living 16S', 'FreelivingProkaryotic16S': 'SPOT free-living 16S',
    'SPOT_ParticleAssociatedProkaryotic': 'SPOT particle 16S', 'ParticleAssociatedProkaryotic16S': 'SPOT particle 16S',
    'SPOT_PhytoplanktonChloroplast': 'SPOT chloroplast 16S', 'PhytoplanktonChloroplast16S': 'SPOT chloroplast 16S',
    'SPOT_Eukaryotic': 'SPOT euk. 18S', 'Eukaryotic18S': 'SPOT euk. 18S',
    'moving_tongue_F4_Tongue': 'F4_Tongue', 'F4_Tongue': 'F4_Tongue',
    'moving_tongue_M3_Tongue': 'M3_Tongue', 'M3_Tongue': 'M3_Tongue',
    **{f'Limony_{lv}_standard': f'limony {lv}' for lv in
       ('Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species')},
    **{f'{lv}_Limony': f'limony {lv}' for lv in
       ('Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species')},
}
RENAME = {'GRU_D': 'GRU-D', 'LastValueForecast': 'LastValue', 'MC_prediction': 'MC-prediction',
          'Chronos2': 'Chronos-2', 'Moirai': 'Moirai-2', 'TimesFM': 'TimesFM-2.5',
          'Nonstationary_Transformer': 'Stationary'}
FAMILY = {
    **{m: 'IMTS' for m in ['tPatchGNN', 'GRU-D', 'Warpformer', 'APN', 'CRU', 'TimeCHEAT',
                           'NeuralFlows', 'GNeuralFlow', 'PrimeNet', 'GraFITi', 'HyperIMTS']},
    **{m: 'MTS' for m in ['DLinear', 'TSMixer', 'MC-prediction', 'MambaSimple', 'TimesNet',
                          'Autoformer', 'FEDformer', 'iTransformer', 'Crossformer', 'PatchTST',
                          'Stationary', 'TimeXer', 'Transformer', 'MicroProphet']},
    **{m: 'Foundation' for m in ['Moirai-2', 'Chronos-2', 'TiRex', 'TimesFM-2.5']},
    **{m: 'Baseline' for m in ['ARMA', 'MeanForecast', 'LastValue', 'SeasonalNaive']},
}
# which result rows constitute each family's reported configuration:
# (results file, dataset-name suffix, eval tag)
VARIANT = {
    'IMTS': ('pyo', r'_RelAbund_norm1$', PYO_TAG),
    'MTS': ('tsl', r'_mrevin1$', TSLIB_TAG),
    'Foundation': ('tsl', r'_nofill$', 'eval_unknown'),
    'ARMA': ('pyo', r'_RelAbund_norm1$', 'eval_loss_bray_curtis_softmax0_simplexproj1'),
    'Naive': ('pyo', r'_RelAbund_norm1$', 'NA'),
}
NAIVE = {'MeanForecast', 'LastValue', 'SeasonalNaive'}


def observed_rows(path):
    """Grid rows holding a usable composition (no NaN, not all zero)."""
    x = pd.read_csv(path).iloc[:, 1:].to_numpy(dtype=float)
    ok = ~np.isnan(x).any(axis=1)
    ok &= np.nansum(x, axis=1) > 0
    return np.flatnonzero(ok), len(x)


def train_window_starts(vi, n_rows, seq_len, pred_len):
    """Observation-anchored windows and their chronological 80/10/10 split, as in
    Regular-Multivariate-Time-Series-Models/data_provider/micro_loader.py
    ::compute_route_b_windows. Returns the training windows' start rows."""
    starts = []
    for r in vi:
        if r + seq_len > n_rows:
            break
        if (vi >= r + seq_len).sum() >= pred_len:
            starts.append(int(r))
    n = len(starts)
    n_test = math.ceil(0.1 * n)
    n_val = math.ceil((n - n_test) / 9.0)
    return np.array(starts[:n - n_test - n_val], dtype=int)


def settings_table(series_map):
    rows = []
    for series, (rel, unit, seqs) in series_map.items():
        vi, n_rows = observed_rows(os.path.join(DATA, rel))
        for t_in in seqs:
            seq_len = t_in // unit
            for h in HORIZONS:
                st = train_window_starts(vi, n_rows, seq_len, h)
                counts = [int(((vi >= s) & (vi < s + seq_len)).sum()) for s in st]
                med = float(np.median(counts)) if counts else float('nan')
                rows.append(dict(setting=f'{series}|{t_in}|{h}', series=series, T_in=t_in, h=h,
                                 train_windows=len(st), median_observed_rows=med,
                                 admissible=bool(counts) and h <= med))
    return pd.DataFrame(rows)


def load_results(tslib_csv, pyo_csv):
    py = pd.read_csv(pyo_csv)
    py['src'] = 'pyo'
    ts = pd.read_csv(tslib_csv)
    ts['src'] = 'tsl'
    ts['metric_name'] = ts.metric_name.str.replace(r'\s*\((right|left)\)', '', regex=True)
    keep = ['model_name', 'dataset_name', 'seq_pred', 'metric_name', 'mean', 'std',
            'n_iters', 'eval_config_tag', 'src']
    d = pd.concat([py[keep], ts[keep]], ignore_index=True)
    d['eval_config_tag'] = d.eval_config_tag.fillna('NA')
    d['model'] = d.model_name.replace(RENAME)

    def series_of(name):
        s = re.sub(r'_(ffill|zfill|mfill|nofill|NaN)?_?(norm1|revin0|revin1|mrevin1)?$', '', name)
        s = re.sub(r'_(mrevin1|mfill|nofill|ffill|zfill|NaN)$', '', s)
        return STEM.get(s.replace('_RelAbund', ''))

    d['series'] = d.dataset_name.map(series_of)
    d = d[d.series.notna()].copy()
    t_in, h = d.seq_pred.str.split('_', expand=True).astype(int).T.values
    d['setting'] = d.series + '|' + t_in.astype(str) + '|' + h.astype(str)
    out = []
    for m, g in d.groupby('model'):
        key = 'ARMA' if m == 'ARMA' else 'Naive' if m in NAIVE else FAMILY.get(m)
        if key is None:
            continue
        src, pat, tag = VARIANT[key]
        out.append(g[(g.src == src) & g.dataset_name.str.contains(pat, regex=True)
                     & (g.eval_config_tag == tag)])
    d = pd.concat(out, ignore_index=True)
    return d.sort_values('n_iters').drop_duplicates(['model', 'setting', 'metric_name'], keep='last')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tslib-csv', default=os.path.join(REG, 'analysis_results', TSLIB_TAG, 'results_summary.csv'))
    ap.add_argument('--pyomnits-csv', default=os.path.join(IRR, 'analysis_results', PYO_TAG, 'results_summary.csv'))
    ap.add_argument('--out-dir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--with-genus-species', action='store_true',
                    help='also score limony Genus and Species (excluded from the main benchmark)')
    a = ap.parse_args()

    series_map = {**SERIES, **(EXCLUDED if a.with_genus_species else {})}
    st = settings_table(series_map)
    keep = st[st.admissible]
    d = load_results(a.tslib_csv, a.pyomnits_csv)
    bc = d[d.metric_name == 'BrayCurtis']
    methods = sorted(set(bc.model) & set(FAMILY), key=lambda m: (list(FAMILY).index(m)))
    mean = bc.pivot_table(index='model', columns='setting', values='mean', aggfunc='first')
    sd = bc[bc.n_iters == 5].pivot_table(index='model', columns='setting', values='std', aggfunc='first')
    cols = list(keep.setting)
    mean = mean.reindex(index=methods, columns=cols)
    sd = sd.reindex(index=methods, columns=cols)
    nseeds = bc.pivot_table(index='model', columns='setting', values='n_iters', aggfunc='first').reindex(
        index=methods, columns=cols)

    os.makedirs(a.out_dir, exist_ok=True)
    # 10 significant digits: rank percentiles are computed from this table, and 6-decimal
    # rounding manufactures ties that can reorder near-tied methods.
    mean.rename_axis('method').to_csv(os.path.join(a.out_dir, 'score_matrix_braycurtis.csv'), float_format='%.10g')
    # Full precision: the SDs are compared against margins of the same order.
    sd.rename_axis('method').to_csv(os.path.join(a.out_dir, 'score_matrix_seed_sd.csv'), float_format='%.10g')
    nseeds.rename_axis('method').to_csv(os.path.join(a.out_dir, 'score_matrix_n_runs.csv'))
    pd.Series(FAMILY).rename_axis('method').rename('family').reindex(methods).to_csv(
        os.path.join(a.out_dir, 'method_families.csv'))
    st.to_csv(os.path.join(a.out_dir, 'settings.csv'), index=False)
    print(f'{len(st)} designed settings, {len(cols)} admissible; {len(methods)} methods; '
          f'{int(mean.notna().sum().sum())} scored cells -> {a.out_dir}')


if __name__ == '__main__':
    main()
