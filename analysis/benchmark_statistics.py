"""Compute the statistics the manuscript reports, from build_score_matrix.py's outputs.

Reads score_matrix_braycurtis.csv, score_matrix_seed_sd.csv and method_families.csv
from --matrix-dir (default: this folder) and writes benchmark_statistics.csv, one
row per reported quantity, plus per-method and per-series tables. Every number is
computed over each method's own defined settings.

Usage: python analysis/benchmark_statistics.py [--matrix-dir PATH]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BACKBONE = {'DLinear': 'Linear / MLP', 'TSMixer': 'Linear / MLP', 'MC-prediction': 'Graph NN',
            'MambaSimple': 'State space', 'TimesNet': 'Convolutional',
            **{m: 'Attention' for m in ['PatchTST', 'Crossformer', 'Transformer', 'Stationary',
                                        'FEDformer', 'MicroProphet', 'Autoformer', 'TimeXer',
                                        'iTransformer']}}


def rank_percentile(bc):
    """Within-setting rank percentile among the methods defined in that setting
    (0 = most accurate, 1 = least)."""
    r = bc.rank(axis=0, method='average')
    return (r - 1).div(bc.notna().sum(axis=0) - 1, axis=1)


def pct_better(bc, a, b):
    x, y = bc.loc[a], bc.loc[b]
    ok = x.notna() & y.notna()
    return 100 * float((x[ok] < y[ok]).mean()), int(ok.sum())


def paired_change(bc, series_of, win_of, h0, h1):
    """Matched (method, series, window) comparisons of horizon h1 against h0."""
    worse = total = 0
    inc, pct = [], {}
    for c0 in bc.columns:
        s, w, h = c0.split('|')
        if int(h) != h0 or f'{s}|{w}|{h1}' not in bc.columns:
            continue
        x, y = bc[c0], bc[f'{s}|{w}|{h1}']
        ok = x.notna() & y.notna()
        worse += int((y[ok] > x[ok]).sum())
        total += int(ok.sum())
        inc += list((y - x)[ok])
        pct.setdefault(s, []).extend(list(100 * (y[ok] / x[ok] - 1)))
    return worse, total, float(np.median(inc)), {s: float(np.median(v)) for s, v in pct.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matrix-dir', default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    bc = pd.read_csv(os.path.join(a.matrix_dir, 'score_matrix_braycurtis.csv'), index_col=0)
    sd = pd.read_csv(os.path.join(a.matrix_dir, 'score_matrix_seed_sd.csv'), index_col=0)
    fam = pd.read_csv(os.path.join(a.matrix_dir, 'method_families.csv'), index_col=0)['family']
    S = list(bc.columns)
    series_of = pd.Series({c: c.split('|')[0] for c in S})
    win_of = pd.Series({c: int(c.split('|')[1]) for c in S})
    fitted = [m for m in bc.index if fam[m] != 'Baseline']
    trained = [m for m in fitted if fam[m] != 'Foundation']
    out = []

    def put(q, v):
        out.append((q, v))

    P = rank_percentile(bc)
    mp, spct = P.mean(axis=1), P.std(axis=1)
    order = mp.sort_values()
    methods = pd.DataFrame({'family': fam, 'rank': order.rank().astype(int), 'mean_rank_pct': mp,
                            'rank_pct_sd': spct, 'n_settings': bc.notna().sum(axis=1)})
    beat = {}
    for m in fitted:
        r_mf, _ = pct_better(bc, m, 'MeanForecast')
        r_ar, _ = pct_better(bc, m, 'ARMA')
        x = bc.loc[m]
        ok = x.notna()
        both = 100 * float(((x[ok] < bc.loc['MeanForecast', ok]) & (x[ok] < bc.loc['ARMA', ok])).mean())
        med = 100 * float(np.median(x[ok] / bc.loc['MeanForecast', ok] - 1))
        beat[m] = (r_mf, r_ar, both, med)
    methods['pct_beats_MeanForecast'] = pd.Series({m: v[0] for m, v in beat.items()})
    methods['pct_beats_ARMA'] = pd.Series({m: v[1] for m, v in beat.items()})
    methods['pct_beats_both'] = pd.Series({m: v[2] for m, v in beat.items()})
    methods['median_pct_change_vs_MeanForecast'] = pd.Series({m: v[3] for m, v in beat.items()})
    methods.sort_values('mean_rank_pct').to_csv(os.path.join(a.matrix_dir, 'method_summary.csv'),
                                                float_format='%.4f')
    for m in ['MeanForecast', 'ARMA', 'tPatchGNN', 'GRU-D', 'Warpformer', 'MC-prediction',
              'MicroProphet']:
        put(f'rank of {m} (of {len(bc)})', int(methods.loc[m, 'rank']))
        put(f'mean rank percentile of {m}', round(float(mp[m]), 3))
    put('fitted/pretrained methods beating MeanForecast in >50%',
        f"{sum(v[0] > 50 for v in beat.values())} of {len(fitted)}")
    put('fitted/pretrained methods beating ARMA in >50%',
        f"{sum(v[1] > 50 for v in beat.values())} of {len(fitted)}")
    put('methods beating both in >50%', [m for m, v in beat.items() if v[2] > 50])
    best_rate = max(v[0] for v in beat.values())
    put('best rate vs MeanForecast (%)', (round(best_rate, 1), [m for m, v in beat.items() if v[0] == best_rate]))
    put('best median change vs MeanForecast (%)', sorted(((round(v[3], 1), m) for m, v in beat.items()))[:3])
    put('MeanForecast better than LastValue (%)', round(pct_better(bc, 'MeanForecast', 'LastValue')[0], 1))
    put('MeanForecast better than SeasonalNaive (%)', round(pct_better(bc, 'MeanForecast', 'SeasonalNaive')[0], 1))

    W = bc.idxmin(axis=0)
    put('distinct per-setting winners', int(W.nunique()))
    put('wins by family', W.map(fam).value_counts().to_dict())
    put('ARMA wins', int((W == 'ARMA').sum()))
    imp = 100 * (1 - bc.drop(index='MeanForecast').min(axis=0) / bc.loc['MeanForecast'])
    put('best-of-others improvement over MeanForecast: median / IQR (%)',
        (round(float(imp.median()), 1), round(float(imp.quantile(.25)), 1), round(float(imp.quantile(.75)), 1)))
    put('settings where no method improves on MeanForecast by >1% (%)', round(100 * float((imp <= 1).mean()), 1))
    put('settings where MeanForecast is best', list(W[W == 'MeanForecast'].index))

    first = np.array([np.sort(bc[c].dropna())[0] for c in S])
    second = np.array([np.sort(bc[c].dropna())[1] for c in S])
    marg = second - first
    seed = sd.loc[trained].to_numpy().ravel()
    seed = seed[~np.isnan(seed)]
    put('median 1st-2nd margin', float(np.median(marg)))
    put('margin as % of winner error (median)', round(100 * float(np.median(marg / first)), 2))
    put('median seed-to-seed SD (trained, 5 seeds)', float(np.median(seed)))
    put('settings with margin below median seed SD (%)', round(100 * float(np.mean(marg < np.median(seed))), 1))
    put('median methods within one seed SD of the winner',
        float(np.median([(bc[c] <= bc[c].min() + np.median(seed)).sum() for c in S])))

    fam_med = {f: float(np.median([mp[m] for m in bc.index if fam[m] == f])) for f in ['IMTS', 'MTS', 'Foundation']}
    put('family median of mean rank percentile', {k: round(v, 3) for k, v in fam_med.items()})
    put('backbone median of mean rank percentile',
        {b: round(float(np.median([mp[m] for m in BACKBONE if BACKBONE[m] == b])), 3)
         for b in sorted(set(BACKBONE.values()))})
    fs = pd.DataFrame({s: {f: np.nanmedian(P.loc[[m for m in P.index if fam[m] == f], series_of[series_of == s].index].values)
                           for f in ['IMTS', 'MTS', 'Foundation', 'Baseline']} for s in series_of.unique()}).T
    put('series where IMTS has the best family median', f"{int((fs.idxmin(axis=1) == 'IMTS').sum())} of {len(fs)}")
    put('series where IMTS family median beats MTS', f"{int((fs.IMTS < fs.MTS).sum())} of {len(fs)}")
    rho = pd.Series({m: spearmanr(P.loc[m], P.loc['MeanForecast'], nan_policy='omit').statistic for m in fitted})
    put('Spearman rho with MeanForecast (MC-prediction, DLinear, TSMixer)',
        tuple(round(float(rho[m]), 2) for m in ['MC-prediction', 'DLinear', 'TSMixer']))
    put('median rho, other 27 fitted methods', round(float(rho.drop(['MC-prediction', 'DLinear']).median()), 2))

    for h1 in (5, 10):
        w, t, m, per = paired_change(bc, series_of, win_of, 3, h1)
        put(f'h 3->{h1}: worse in (%) of matched pairs', (round(100 * w / t, 1), t))
        put(f'h 3->{h1}: median BC increase', round(m, 4))
        if h1 == 10:
            put('h 3->10: median % change per series', {s: round(v, 1) for s, v in per.items()})

    series = pd.DataFrame({
        'MeanForecast_mean_BC': {s: bc.loc['MeanForecast', series_of[series_of == s].index].mean() for s in series_of.unique()},
        'GRU-D_mean_BC': {s: bc.loc['GRU-D', series_of[series_of == s].index].mean() for s in series_of.unique()},
        'GRU-D_median_pct_change': {s: float(np.median(100 * (bc.loc['GRU-D', series_of[series_of == s].index]
                                                            / bc.loc['MeanForecast', series_of[series_of == s].index] - 1)))
                                    for s in series_of.unique()},
        'GRU-D_win_rate_pct': {s: 100 * float((bc.loc['GRU-D', series_of[series_of == s].index]
                                               < bc.loc['MeanForecast', series_of[series_of == s].index]).mean())
                               for s in series_of.unique()},
        'field_median_BC': {s: bc[series_of[series_of == s].index].median().mean() for s in series_of.unique()},
    })
    series.to_csv(os.path.join(a.matrix_dir, 'series_summary.csv'), float_format='%.4f')
    put('MeanForecast range across series', (round(series.MeanForecast_mean_BC.min(), 4), round(series.MeanForecast_mean_BC.max(), 4)))
    per_series = pd.DataFrame({s: bc[series_of[series_of == s].index].mean(axis=1)
                               for s in series_of.unique()}).median(axis=0)
    put('fold range of the median method across series', round(float(per_series.max() / per_series.min()), 1))

    res = pd.DataFrame(out, columns=['quantity', 'value'])
    res.to_csv(os.path.join(a.matrix_dir, 'benchmark_statistics.csv'), index=False)
    with pd.option_context('display.max_colwidth', 120, 'display.width', 200):
        print(res.to_string(index=False))


if __name__ == '__main__':
    main()
