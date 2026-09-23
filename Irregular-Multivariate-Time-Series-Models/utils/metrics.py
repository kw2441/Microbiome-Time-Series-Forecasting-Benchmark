# Code from: https://github.com/Ladbaby/PyOmniTS
import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))

def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    d += 1e-12
    return 0.01*(u / d).mean(-1)

def MAE(pred, true, mask=None):
    if mask is None:
        return np.mean(np.abs(pred - true))
    else:
        residual = (pred - true) * mask
        num_eval = np.sum(mask)
        return np.sum(np.abs(residual)) / (num_eval if num_eval > 0 else 1)

def MSE(pred, true, mask=None):
    if mask is None:
        return np.mean((pred - true) ** 2)
    else:
        residual = (pred - true) * mask
        num_eval = np.sum(mask)
        return np.sum(residual ** 2) / (num_eval if num_eval > 0 else 1)

def RMSE(pred, true, mask=None):
    return np.sqrt(MSE(pred, true, mask))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def BrayCurtis(pred, true, mask=None):
    if mask is None:
        mask = np.ones_like(true)
    numerator   = np.sum(np.abs(pred - true) * mask, axis=-1)   # (N, T)
    denominator = np.sum((pred + true) * mask, axis=-1)          # (N, T)
    valid = denominator > 0
    bc_vals = np.where(valid, numerator / np.where(valid, denominator, 1.0), np.nan)
    n_nan = int(np.isnan(bc_vals).sum())
    if n_nan > 0:
        print(f"[BrayCurtis] {n_nan} NaN time-points (denominator was 0)")
    return float(np.nanmean(bc_vals))

def Pearson(pred, true, mask=None):
    """Pearson r computed on all elements of pred and true flattened into 1-D arrays.
    If a mask is provided, only valid (non-zero) positions are included."""
    p = pred.ravel()
    t = true.ravel()
    if mask is not None:
        m = mask.astype(bool).ravel()
        p = p[m]
        t = t[m]
    if len(p) < 2 or np.std(p) == 0 or np.std(t) == 0:
        print("[Pearson] Skipped: fewer than 2 observations or constant signal.")
        return float('nan')
    r = np.corrcoef(p, t)[0, 1]
    return float(r)

def CosineSimilarity(pred, true, mask=None):
    """Mean cosine similarity per time point."""
    if mask is None:
        mask = np.ones_like(true)
    p = pred * mask
    t = true * mask
    dot    = np.sum(p * t, axis=-1)                    # (N, T)
    norm_p = np.sqrt(np.sum(p**2, axis=-1))             # (N, T)
    norm_t = np.sqrt(np.sum(t**2, axis=-1))             # (N, T)
    denom  = norm_p * norm_t
    valid  = denom > 1e-12
    cos    = np.where(valid, dot / np.where(valid, denom, 1.0), np.nan)
    n_nan = int(np.isnan(cos).sum())
    if n_nan > 0:
        print(f"[CosineSimilarity] {n_nan} NaN time-points (both vectors were zero)")
    return float(np.nanmean(cos))

def one_hot(y_):
    y_ = y_.reshape(len(y_))

    y_ = [int(x) for x in y_]
    n_values = np.max(y_) + 1
    return np.eye(n_values)[np.array(y_, dtype=np.int32)]

def metric(
    pred: np.ndarray,
    y: np.ndarray,
    y_mask: np.ndarray = None,
    **kwargs
):
    print(f"[metric] pred: shape={pred.shape}, range=[{pred.min():.4f}, {pred.max():.4f}]")
    print(f"[metric] y:    shape={y.shape},    range=[{y.min():.4f}, {y.max():.4f}]")
    if y_mask is not None:
        print(f"[metric] y_mask: valid={int(y_mask.sum())}/{y_mask.size} ({100*y_mask.mean():.1f}%)")
    mae = MAE(pred, y, y_mask)
    mse = MSE(pred, y, y_mask)

    mse_per_sample = []
    for sample in range(pred.shape[0]):
        if y_mask is not None:
            mse_per_sample.append(MSE(pred[sample], y[sample], y_mask[sample]))
        else:
            mse_per_sample.append(MSE(pred[sample], y[sample]))

    # rmse = RMSE(pred, true, mask)
    # mape = MAPE(pred, true)
    # mspe = MSPE(pred, true)
    # rse = RSE(pred, true)
    # corr = CORR(pred, true)

    # return mae, mse, rmse, mape, mspe, rse, corr
    return {
        "MAE":        mae,
        "MSE":        mse,
        "BrayCurtis": BrayCurtis(pred, y, y_mask),
        "Pearson":    Pearson(pred, y, y_mask),
        "Cosine":     CosineSimilarity(pred, y, y_mask),
        # "MSE_per_sample": mse_per_sample
    }

def metric_classification(
    pred_class: np.ndarray, 
    y_class: np.ndarray, 
    n_classes: int,
    **kwargs
):
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    if len(y_class.shape) == 2:
        # [BATCH_SIZE, N_CLASSES] -> [BATCH_SIZE]
        y_class = np.argmax(y_class, axis=1)
    ypred = np.argmax(pred_class, axis=1)

    denoms = np.sum(np.exp(pred_class), axis=1).reshape((-1, 1))
    probs = np.exp(pred_class) / denoms

    acc = np.sum(y_class.ravel() == ypred.ravel()) / y_class.shape[0] * 100
    if n_classes == 2:
        auc = roc_auc_score(y_class, probs[:, 1]) * 100
        aupr = average_precision_score(y_class, probs[:, 1]) * 100
        return {
            "Accuracy": acc,
            "AUROC": auc,
            "AUPRC": aupr
        }
    else:
        # auc = roc_auc_score(one_hot(y_class), probs) * 100
        # aupr = average_precision_score(one_hot(y_class), probs) * 100
        precision = precision_score(y_class, ypred, average='macro', ) * 100
        recall = recall_score(y_class, ypred, average='macro', ) * 100
        F1 = f1_score(y_class, ypred, average='macro', ) * 100
        return {
            "Accuracy": acc,
            # "AUROC": auc,
            # "AUPRC": aupr,
            "Precision": precision,
            "Recall": recall,
            "F1": F1
        }
