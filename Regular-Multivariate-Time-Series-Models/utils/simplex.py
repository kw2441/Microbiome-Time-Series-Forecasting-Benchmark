"""Simplex projection helpers shared by the training, evaluation, baseline and
analysis paths.

A row whose entries are all non-positive carries no usable composition. Dividing
such a row by a floored row sum (the ``.clip(min=1e-12)`` idiom) leaves it as an
all-zero row that sums to 0 rather than 1, which silently breaks the
compositional invariant every downstream metric assumes. Bray-Curtis is the
clearest casualty: with ``sum(pred) == 0`` its denominator becomes
``sum(pred) + sum(true) == 1`` instead of 2, so the row scores 1.0 (maximum
dissimilarity) while contributing only ``1/C`` to MAE. The identity
``BrayCurtis == (C/2) * MAE`` then fails by exactly the fraction of degenerate
rows.

Two fallbacks, matching what each side of the codebase already does elsewhere:

- Predictions fall back to the uniform composition (``1/C`` per channel), as in
  ``Irregular-Multivariate-Time-Series-Models/exp/exp_main.py::Exp_Main._simplex_project_outputs``, so a model
  that emits nothing usable is scored as an uninformative-but-valid forecast.
- Observation rows fall back to NaN, i.e. "missing", as in
  ``data_provider/micro_loader.py::simplex_projection``, so an all-zero
  observation is dropped from the scored set rather than counted as a valid
  composition summing to 0.
"""

import numpy as np


def simplex_project_np(pred, clip_negative=True):
    """Project the last axis of a numpy array onto the probability simplex.

    Args:
        pred          : (..., C) array of raw predictions.
        clip_negative : clamp negatives to 0 before normalising (default True).
    Returns:
        Array of the same shape whose last axis sums to 1 everywhere. Rows that
        are all non-positive become the uniform composition 1/C.
    """
    out = np.asarray(pred, dtype=float)
    if clip_negative:
        out = np.clip(out, 0.0, None)
    num_features = out.shape[-1]
    row_sums = out.sum(axis=-1, keepdims=True)
    normalized = out / np.where(row_sums > 0, row_sums, 1.0)
    return np.where(row_sums > 0, normalized, 1.0 / num_features)


def simplex_project_torch(pred, clip_negative=True):
    """Torch counterpart of :func:`simplex_project_np` (autograd-safe).

    Used in the train/val loss path, so the degenerate branch must stay
    differentiable-shaped: ``torch.where`` keeps both operands finite.
    """
    if clip_negative:
        pred = pred.clamp(min=0)
    num_features = pred.shape[-1]
    row_sums = pred.sum(dim=-1, keepdim=True)
    uniform = pred.new_full(pred.shape, 1.0 / num_features)
    normalized = pred / row_sums.clamp(min=1e-12)
    return torch.where(row_sums > 0, normalized, uniform)


def simplex_project_observations(data):
    """Project observation rows onto the simplex; degenerate rows become NaN.

    Mirrors ``micro_loader.simplex_projection``: a valid row that is entirely
    zero carries no composition, so it is marked missing and handled downstream
    as a dropped observation (never a window anchor or target, imputed as
    input). Rows that already contain NaN are left untouched.

    Args:
        data : (n_samples, n_features) array of raw abundances.
    """
    out = np.array(data, dtype=float, copy=True)
    valid = ~np.isnan(out).any(axis=1)
    valid_rows = out[valid]
    row_sums = valid_rows.sum(axis=1, keepdims=True)
    normalized = valid_rows / np.where(row_sums == 0, 1.0, row_sums)
    out[valid] = np.where(row_sums == 0, np.nan, normalized)
    return out


# torch is imported lazily so the numpy-only analysis scripts (analyze_results,
# compute_baselines) can import this module without pulling in the deep-learning
# stack.
try:
    import torch
except ImportError:  # pragma: no cover - torch absent in analysis-only envs
    torch = None
