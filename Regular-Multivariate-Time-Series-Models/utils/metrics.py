# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((true - pred) / true))


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))


def BrayCurtis(pred, true):
    numerator   = np.sum(np.abs(pred - true), axis=-1)   # (N, T)
    denominator = np.sum(pred + true, axis=-1)            # (N, T)
    valid = denominator > 0
    bc_vals = np.where(valid, numerator / np.where(valid, denominator, 1.0), np.nan)
    n_nan = int(np.isnan(bc_vals).sum())
    if n_nan > 0:
        print(f"[BrayCurtis] {n_nan} NaN time-points (denominator was 0)")
    return float(np.nanmean(bc_vals))


def Pearson(pred, true):
    p = pred.ravel()
    t = true.ravel()
    if len(p) < 2 or np.std(p) == 0 or np.std(t) == 0:
        print("[Pearson] Skipped: fewer than 2 observations or constant signal.")
        return float('nan')
    return float(np.corrcoef(p, t)[0, 1])


def CosineSimilarity(pred, true):
    dot    = np.sum(pred * true, axis=-1)
    norm_p = np.sqrt(np.sum(pred ** 2, axis=-1))
    norm_t = np.sqrt(np.sum(true ** 2, axis=-1))
    denom  = norm_p * norm_t
    valid  = denom > 1e-12
    cos    = np.where(valid, dot / np.where(valid, denom, 1.0), np.nan)
    n_nan = int(np.isnan(cos).sum())
    if n_nan > 0:
        print(f"[CosineSimilarity] {n_nan} NaN time-points (both vectors were zero)")
    return float(np.nanmean(cos))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    bc   = BrayCurtis(pred, true)
    pear = Pearson(pred, true)
    cos  = CosineSimilarity(pred, true)

    return mae, mse, rmse, mape, mspe, bc, pear, cos
