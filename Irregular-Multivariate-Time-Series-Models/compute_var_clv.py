"""Multivariate statistical baselines: ridge VAR(1) and compositional Lotka-Volterra (cLV).

Windows, split and scoring are those of compute_arma.py. Coefficients are fitted on the rows before
the first validation window; the ridge penalty (and the pseudocount) is chosen on the validation
Bray-Curtis dissimilarity, and the chosen fit is applied to the test windows unchanged. A forecast
conditions on the window's last observed row and is evaluated at the targets' true grid offsets.

  VAR     z_{k+1} - z_k = dt_k (c + A z_k) + e_k in relative abundance (the benchmark's VAR), by
          ridge weighted with dt_k, forecast with the exact solution of dz/dt = c + A z.
  VARstd  the same with every taxon standardized by its mean and sd in the fitting rows.
  VARclr  the same in centred log-ratio coordinates, mapped back by softmax.
  cLV     d/dt log(x_i / x_D) = g_i + sum_j A_ij x_j, with D the most prevalent taxon (Joseph, Pasarkar
          and Pe'er 2020), by unweighted ridge as in the authors' estimator, integrated with RK4.

Pairs of consecutive observations further apart than --max-gap-factor times their median gap are left
out of the fits. Results go to {results}/{dataset}/{model}_{series}/{T_in}_{h}/best_lambda/ and, one row
per setting, to {results}/summary_var_clv.csv.

    python compute_var_clv.py --gap-split --results-dir DIR --data-root-dir DATA [--models VAR cLV]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).parent))
import compute_arma as A                                     # windows, split, dataset map

EVAL_TAG = A._EVAL_TAG
RUN_DIR = 'best_lambda'
MODELS = ['VAR', 'VARstd', 'VARclr', 'cLV']
ALPHAS = 10.0 ** np.arange(-6.0, 5.01, 0.5)                  # VAR: penalty / mean feature energy
CLV_ALPHAS = 10.0 ** np.arange(-5.0, 5.01, 1.0)              # cLV: decades, then +-0.5 around the best
EPSILONS = (1e-5, 1e-4, 1e-3)                                # pseudocounts
MAX_SUBSTEPS = 100                                           # cLV fits stiffer than this are not used
LEADERBOARD_SERIES = [d for d in A._DATASET_CSV_MAP if 'Genus' not in d and 'Species' not in d]


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------

def bray_curtis(pred, y):
    """Mean BC over (window, step), as utils.metrics.BrayCurtis with a full mask (quiet)."""
    num = np.abs(pred - y).sum(-1)
    den = (pred + y).sum(-1)
    return float(np.nanmean(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)))


def last_obs(xw, offsets, seq_len):
    """Last observed row of each window and the targets' time since it, in grid units."""
    obs = ~np.isnan(xw).any(axis=2)                                    # (N, seq_len)
    last = seq_len - 1 - np.argmax(obs[:, ::-1], axis=1)
    x0 = xw[np.arange(len(xw)), last]
    tau = seq_len + offsets - last[:, None]                            # (N, h), >= 1
    return x0, tau.astype(int)


def fit_pairs(block, max_gap_factor):
    """Consecutive observed rows of the fit block, with their gaps; long gaps are dropped."""
    obs = np.flatnonzero(~np.isnan(block).any(axis=1))
    dt = np.diff(obs).astype(float)
    med = float(np.median(dt))
    keep = dt <= max_gap_factor * med
    info = dict(n_pairs=int(len(dt)), n_pairs_used=int(keep.sum()), median_gap=med,
                max_gap=float(max_gap_factor * med), n_obs_rows=int(len(obs)))
    return block[obs[:-1][keep]], block[obs[1:][keep]], dt[keep], info


def ridge_path(F, Y, w, alphas):
    """Weighted ridge Y ~ b0 + F B for each alpha, the intercept penalized with the rest, so that strong
    shrinkage gives zero rate of change (persistence of the last observation), not the fit block's
    average drift. lambda = alpha x the mean energy of the weighted design's columns.
    Returns [(B (p, q), b0 (q,))]."""
    sw = np.sqrt(w)[:, None]
    Fa = np.concatenate([F, np.ones((len(F), 1))], axis=1) * sw
    U, s, Vt = np.linalg.svd(Fa, full_matrices=False)
    UtY = U.T @ (Y * sw)
    scale = float((s ** 2).sum() / Fa.shape[1]) or 1.0
    out = []
    for a in alphas:
        Ba = Vt.T @ ((s / (s ** 2 + a * scale))[:, None] * UtY)
        out.append((Ba[:-1], Ba[-1]))
    return out


def record(tau, n_out):
    """Allocate (N, h, n_out) and a per-time index list for filling forecasts at integer times."""
    need = {int(t): np.argwhere(tau == t) for t in np.unique(tau)}
    return np.empty(tau.shape + (n_out,)), need


def project(p):
    """Clip and renormalize onto the simplex: the benchmark's own utils.tools.simplex_project_np."""
    from utils.tools import simplex_project_np                       # imports torch: once per worker
    return simplex_project_np(p)


# ---------------------------------------------------------------------------
# ridge VAR(1)
# ---------------------------------------------------------------------------

def var_forecast(Amat, c, z0, tau, clip=1e6):
    V = Amat.shape[0]
    M = np.zeros((V + 1, V + 1))
    M[:V, :V], M[:V, V] = Amat, c
    E = expm(M)                                                       # one grid unit, exact
    S = np.concatenate([z0, np.ones((len(z0), 1))], axis=1).T         # (V+1, N)
    out, need = record(tau, V)
    for t in range(1, int(tau.max()) + 1):
        S = np.clip(E @ S, -clip, clip)
        if t in need:
            ij = need[t]
            out[ij[:, 0], ij[:, 1]] = S[:V, ij[:, 0]].T
    return out


def run_var(train, val, test, max_gap_factor, standardize=False):
    obs = train[~np.isnan(train).any(axis=1)]
    mu, sd = (obs.mean(0), obs.std(0)) if standardize else (0.0, 1.0)
    sd = np.where(sd > 0, sd, 1.0)
    X0, X1, dt, info = fit_pairs(train, max_gap_factor)
    Z0, Z1 = (X0 - mu) / sd, (X1 - mu) / sd
    path = ridge_path(Z0, (Z1 - Z0) / dt[:, None], dt, ALPHAS)

    def predict(B, b0, part):
        z = var_forecast(B.T, b0, (part['x0'] - mu) / sd, part['tau'])
        return project(z * sd + mu)

    curve = []
    for a, (B, b0) in zip(ALPHAS, path):
        curve.append(bray_curtis(predict(B, b0, val), val['y']))
    k = int(np.nanargmin(curve))
    B, b0 = path[k]
    eig = np.linalg.eigvals(B.T)
    info.update(alpha=float(ALPHAS[k]), val_bc=float(curve[k]),
                val_curve={f'{a:g}': float(v) for a, v in zip(ALPHAS, curve)},
                n_params=int(B.size + b0.size), spectral_abscissa=float(eig.real.max()),
                stable=bool(eig.real.max() < 1e-8))
    return predict(B, b0, test), info


def run_varstd(train, val, test, max_gap_factor):
    return run_var(train, val, test, max_gap_factor, standardize=True)


# ---------------------------------------------------------------------------
# ridge VAR(1) in centred log-ratio coordinates
# ---------------------------------------------------------------------------

def clr(x):
    lx = np.log(x)
    return lx - lx.mean(-1, keepdims=True)


def inv_clr(w):
    w = w - w.max(-1, keepdims=True)
    e = np.exp(w)
    return e / e.sum(-1, keepdims=True)


def run_varclr(train, val, test, max_gap_factor):
    """The VAR above in w = clr(closed x + eps): dw/dt = c + A w, exact solution, softmax back to the
    simplex. Bounded on the simplex, so a taxon far outside its fit-block range cannot blow up."""
    X0, X1, dt, info = fit_pairs(train, max_gap_factor)
    best, curve = (np.inf, None), {}
    for eps in EPSILONS:
        W0, W1 = clr(close(X0, eps)), clr(close(X1, eps))
        path = ridge_path(W0, (W1 - W0) / dt[:, None], dt, ALPHAS)
        for a, (B, b0) in zip(ALPHAS, path):
            w = var_forecast(B.T, b0, clr(close(val['x0'], eps)), val['tau'], clip=1e3)
            v = bray_curtis(inv_clr(w), val['y'])
            curve[f'eps={eps:g},alpha={a:.3g}'] = v
            if np.isfinite(v) and v < best[0]:
                best = (v, (eps, a, B, b0))
    v, (eps, a, B, b0) = best
    w = var_forecast(B.T, b0, clr(close(test['x0'], eps)), test['tau'], clip=1e3)
    eig = np.linalg.eigvals(B.T)
    info.update(alpha=float(a), pseudocount=float(eps), val_bc=float(v), val_curve=curve,
                n_params=int(B.size + b0.size), spectral_abscissa=float(eig.real.max()),
                stable=bool(eig.real.max() < 1e-8))
    return project(inv_clr(w)), info


# ---------------------------------------------------------------------------
# compositional Lotka-Volterra
# ---------------------------------------------------------------------------

def close(x, eps):
    x = np.clip(x, 0.0, None) + eps
    return x / x.sum(-1, keepdims=True)


def alr(x, ref):
    lx = np.log(x)
    return np.delete(lx - lx[..., [ref]], ref, axis=-1)


def inv_alr(y, ref):
    full = np.insert(y, ref, 0.0, axis=-1)
    full = full - full.max(-1, keepdims=True)
    e = np.exp(full)
    return e / e.sum(-1, keepdims=True)


def clv_substeps(Amat):
    """RK4 substeps per grid unit: the right side is Lipschitz in y with constant at most ||A||_2."""
    return int(max(1, np.ceil(np.linalg.norm(Amat, 2) / 2.0)))


def clv_forecast(g, Amat, ref, x0, tau, eps):
    """RK4 on dy/dt = g + A pi(y), from the closed last observation, in steps of 1/nsub grid units."""
    nsub = clv_substeps(Amat)
    h = 1.0 / nsub
    y = alr(close(x0, eps), ref)
    out, need = record(tau, x0.shape[1])

    def f(y):
        return g + inv_alr(y, ref) @ Amat.T

    for t in range(1, int(tau.max()) + 1):
        for _ in range(nsub):
            k1 = f(y)
            k2 = f(y + 0.5 * h * k1)
            k3 = f(y + 0.5 * h * k2)
            k4 = f(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if t in need:
            ij = need[t]
            out[ij[:, 0], ij[:, 1]] = inv_alr(y[ij[:, 0]], ref)
    return out, nsub


def run_clv(train, val, test, max_gap_factor):
    X0, X1, dt, info = fit_pairs(train, max_gap_factor)
    obs = train[~np.isnan(train).any(axis=1)]
    prevalence = (obs > 0).mean(0)
    ref = int(np.lexsort((obs.mean(0), prevalence))[-1])               # most prevalent, then most abundant
    best = (np.inf, None)
    curve = {}

    def scan(eps, alphas):
        nonlocal best
        P0, P1 = close(X0, eps), close(X1, eps)
        path = ridge_path(P0, (alr(P1, ref) - alr(P0, ref)) / dt[:, None], np.ones_like(dt), alphas)
        for a, (B, b0) in zip(alphas, path):
            key = f'eps={eps:g},alpha={a:.3g}'
            if key in curve:
                continue
            if clv_substeps(B.T) > MAX_SUBSTEPS:
                curve[key] = None                                      # too stiff to integrate
                continue
            pred, _ = clv_forecast(b0, B.T, ref, val['x0'], val['tau'], eps)
            v = bray_curtis(pred, val['y'])
            curve[key] = v
            if np.isfinite(v) and v < best[0]:
                best = (v, (eps, a, B, b0))

    for eps in EPSILONS:
        scan(eps, CLV_ALPHAS)
    if best[1] is None:
        raise RuntimeError('no cLV fit could be integrated')
    scan(best[1][0], best[1][1] * 10.0 ** np.array([-0.5, 0.5]))
    v, (eps, a, B, b0) = best
    pred, nsub = clv_forecast(b0, B.T, ref, test['x0'], test['tau'], eps)
    info.update(alpha=float(a), pseudocount=float(eps), val_bc=float(v), val_curve=curve,
                reference_taxon=ref, reference_prevalence=float(prevalence[ref]),
                n_params=int(B.size + b0.size), rk4_substeps=nsub)
    return project(pred), info


# ---------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------

def run_cell(series, n_rows, obs_rows, dataset_name, seq_len, seq_label, pred_len, models,
             results_dir, eval_ts, max_gap_factor, n_eval_steps, force, gap_split):
    A._GAP_SPLIT = bool(gap_split)                                     # set per worker process
    cfg, top = A._DATASET_CSV_MAP[dataset_name], A._TOP_DATASET[dataset_name]
    ds = A._load_dataset(series, n_rows, obs_rows, seq_len, pred_len)
    if ds is None:
        return []
    seq_pred = f'{seq_label}_{pred_len}'
    obs_frac = float(ds['x_mask'].mean())
    if obs_frac < cfg.min_obs_frac:                                   # as in compute_arma.py
        return [dict(dataset=dataset_name, seq_pred=seq_pred, model=m, status=f'skip obs_frac {obs_frac:.3f}')
                for m in models]
    train = series[:ds['fit_end_train']]
    val = dict(zip(('x0', 'tau'), last_obs(ds['val_x'], ds['val_offsets'], seq_len)), y=ds['val_y'])
    test = dict(zip(('x0', 'tau'), last_obs(ds['input_x'], ds['offsets'], seq_len)), y=ds['input_y'])
    N, h, F = ds['input_y'].shape
    tru = A._first_k_valid_mask(ds['y_mask'], k=n_eval_steps)
    y_mask = np.broadcast_to(tru[:, :, None], (N, h, F)).copy()
    xm = np.nanmean(ds['input_x'], axis=1)                            # MeanForecast on the same windows
    naive = dict(MeanForecast=bray_curtis(np.repeat(xm[:, None], h, 1), ds['input_y']),
                 LastValue=bray_curtis(np.repeat(test['x0'][:, None], h, 1), ds['input_y']))
    rows = []
    for m in models:
        out_dir = results_dir / top / f'{m}_{dataset_name}' / seq_pred / RUN_DIR
        if not force and (out_dir / 'selection.json').exists():
            sel = json.load(open(out_dir / 'selection.json'))
            rows.append(sel['summary'])
            continue
        t0 = time.time()
        pred, info = dict(VAR=run_var, VARstd=run_varstd, VARclr=run_varclr, cLV=run_clv)[m](train, val, test, max_gap_factor)
        from utils.metrics import metric
        met = metric(pred=pred, y=ds['input_y'], y_mask=y_mask)
        ev = out_dir / 'iter0' / f'{EVAL_TAG}_{eval_ts}'
        ev.mkdir(parents=True, exist_ok=True)
        np.save(ev / 'output_pred.npy', pred)
        np.save(ev / 'input_y.npy', ds['input_y'])
        np.save(ev / 'input_y_mask.npy', y_mask)
        json.dump({k: float(v) for k, v in met.items()}, open(ev / 'metric.json', 'w'), indent=2)
        yaml.dump(dict(model=m, model_id=f'{m}_{dataset_name}', dataset_name=dataset_name, seq_len=seq_label,
                       pred_len=pred_len, split_gap=int(A._GAP_SPLIT), enc_in=int(F), c_out=int(F),
                       fit_rows=[0, int(ds['fit_end_train'])], max_gap_factor=max_gap_factor),
                  open(out_dir / 'iter0' / 'configs.yaml', 'w'))
        summary = dict(dataset=dataset_name, seq_pred=seq_pred, model=m, status='ok', taxa=int(F),
                       n_train=ds['n_train'], n_val=ds['n_val'], n_test=ds['n_test'],
                       BrayCurtis=float(met['BrayCurtis']), MSE=float(met['MSE']),
                       MeanForecast=naive['MeanForecast'], LastValue=naive['LastValue'],
                       val_bc=info['val_bc'], alpha=info['alpha'], pseudocount=info.get('pseudocount'),
                       n_params=info['n_params'], pairs_used=info['n_pairs_used'], pairs=info['n_pairs'],
                       stable=info.get('stable'), seconds=round(time.time() - t0, 1))
        info['summary'] = summary
        json.dump(info, open(out_dir / 'selection.json', 'w'), indent=2)
        rows.append(summary)
        print(f"  {m:4s} {dataset_name} {seq_pred}: BC {met['BrayCurtis']:.4f} (Mean {naive['MeanForecast']:.4f}, "
              f"Last {naive['LastValue']:.4f}) alpha {info['alpha']:g}"
              + (f" eps {info['pseudocount']:g}" if 'pseudocount' in info else '') + f" [{summary['seconds']} s]",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results-dir', required=True)
    ap.add_argument('--data-root-dir', default=str(Path(__file__).parent.parent / 'Data'))
    ap.add_argument('--dataset-names', nargs='+', default=LEADERBOARD_SERIES)
    ap.add_argument('--seq-lens', type=int, nargs='+', default=None)
    ap.add_argument('--pred-lens', type=int, nargs='+', default=None)
    ap.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    ap.add_argument('--max-gap-factor', type=float, default=4.0)
    ap.add_argument('--n-eval-steps', type=int, default=10)
    ap.add_argument('--n-jobs', type=int, default=2)
    ap.add_argument('--gap-split', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    A._GAP_SPLIT = bool(a.gap_split)
    results_dir, data_root = Path(a.results_dir).resolve(), Path(a.data_root_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_ts = datetime.now().strftime('%Y_%m%d_%H%M')
    from utils.tools import simplex_project_observations_np
    jobs = []
    for name in a.dataset_names:
        cfg, top = A._DATASET_CSV_MAP[name], A._TOP_DATASET[name]
        raw = pd.read_csv(data_root / cfg.csv_rel).iloc[:, cfg.n_skip:].values.astype(float)
        series = simplex_project_observations_np(raw)
        obs_rows = np.where(~np.isnan(series).any(axis=1))[0]
        units = A._UNITS_PER_ROW.get(name, 1)
        for s, p in A._SEQ_PRED_BY_TOP[top]:
            if (a.seq_lens and s not in a.seq_lens) or (a.pred_lens and p not in a.pred_lens):
                continue
            jobs.append(dict(series=series, n_rows=len(series), obs_rows=obs_rows, dataset_name=name,
                             seq_len=s // units, seq_label=s, pred_len=p))
    # big cells first, so the long ones do not end up last on one worker
    jobs.sort(key=lambda j: -(j['series'].shape[1] ** 2) * j['pred_len'])
    print(f'{len(jobs)} cells x {a.models}; gap split {A._GAP_SPLIT}; results -> {results_dir}', flush=True)
    out = Parallel(n_jobs=a.n_jobs, backend='loky', verbose=0)(
        delayed(run_cell)(**j, models=a.models, results_dir=results_dir, eval_ts=eval_ts,
                          max_gap_factor=a.max_gap_factor, n_eval_steps=a.n_eval_steps, force=a.force,
                          gap_split=A._GAP_SPLIT)
        for j in jobs)
    rows = [r for rs in out for r in rs]
    summ = results_dir / 'summary_var_clv.csv'
    df = pd.DataFrame(rows)
    if summ.exists() and not a.force:
        old = pd.read_csv(summ)
        df = pd.concat([old, df]).drop_duplicates(['dataset', 'seq_pred', 'model'], keep='last')
    df.to_csv(summ, index=False)
    print(f'\nwrote {summ} ({len(df)} rows)')


if __name__ == '__main__':
    main()
