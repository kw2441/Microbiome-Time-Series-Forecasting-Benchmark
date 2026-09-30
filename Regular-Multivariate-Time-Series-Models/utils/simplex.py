"""Simplex projection helpers for training, evaluation, baselines and analysis.

All-non-positive rows fall back to the uniform composition for predictions and
to NaN (missing) for observations, never to an all-zero row.
"""

import numpy as np


def simplex_project_np(pred, clip_negative=True):
    """Project the last axis onto the simplex; all-non-positive rows become 1/C."""
    out = np.asarray(pred, dtype=float)
    if clip_negative:
        out = np.clip(out, 0.0, None)
    num_features = out.shape[-1]
    row_sums = out.sum(axis=-1, keepdims=True)
    normalized = out / np.where(row_sums > 0, row_sums, 1.0)
    return np.where(row_sums > 0, normalized, 1.0 / num_features)


def simplex_project_torch(pred, clip_negative=True):
    """Torch version of simplex_project_np (autograd-safe)."""
    if clip_negative:
        pred = pred.clamp(min=0)
    num_features = pred.shape[-1]
    row_sums = pred.sum(dim=-1, keepdim=True)
    uniform = pred.new_full(pred.shape, 1.0 / num_features)
    normalized = pred / row_sums.clamp(min=1e-12)
    return torch.where(row_sums > 0, normalized, uniform)


def simplex_project_observations(data):
    """Project observation rows onto the simplex; all-zero rows become NaN."""
    out = np.array(data, dtype=float, copy=True)
    valid = ~np.isnan(out).any(axis=1)
    valid_rows = out[valid]
    row_sums = valid_rows.sum(axis=1, keepdims=True)
    normalized = valid_rows / np.where(row_sums == 0, 1.0, row_sums)
    out[valid] = np.where(row_sums == 0, np.nan, normalized)
    return out


# Lazy torch import keeps the numpy-only scripts free of torch.
try:
    import torch
except ImportError:  # pragma: no cover - torch absent in analysis-only envs
    torch = None
