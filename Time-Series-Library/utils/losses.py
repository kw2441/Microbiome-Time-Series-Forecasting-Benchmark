# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
Loss functions for PyTorch.
"""

import torch as t
import torch.nn as nn
import numpy as np
import pdb


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """
    result = a / b
    result[result != result] = .0
    result[result == np.inf] = .0
    return result


class mape_loss(nn.Module):
    def __init__(self):
        super(mape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        weights = divide_no_nan(mask, target)
        return t.mean(t.abs((forecast - target) * weights))


class smape_loss(nn.Module):
    def __init__(self):
        super(smape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        return 200 * t.mean(divide_no_nan(t.abs(forecast - target),
                                          t.abs(forecast.data) + t.abs(target.data)) * mask)


class mase_loss(nn.Module):
    def __init__(self):
        super(mase_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf

        :param insample: Insample values. Shape: batch, time_i
        :param freq: Frequency value
        :param forecast: Forecast values. Shape: batch, time_o
        :param target: Target values. Shape: batch, time_o
        :param mask: 0/1 mask. Shape: batch, time_o
        :return: Loss value
        """
        masep = t.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)
        masked_masep_inv = divide_no_nan(mask, masep[:, None])
        return t.mean(t.abs(target - forecast) * masked_masep_inv)


class masked_mse_loss(nn.Module):
    """
    Masked MSE loss for microbiome data with missing values.

    The loss is computed on observed ground truth only. Route B guarantees this by
    construction: ``compute_route_b_windows`` emits a window only when ``pred_len``
    *observed* rows follow it, and the experiment loop scores just that slice
    (``batch_y[:, -pred_len:, :]``), never the label half. So no imputed or padded
    value is ever a target.

    The NaN mask below therefore never fires in the Route B arms and this reduces to
    plain MSE. It is kept because it is the thing that makes "observed only" true for
    any caller that does not come through Route B, rather than merely true by
    coincidence of how the windows happen to be sampled.
    """
    def forward(self, forecast: t.Tensor, target: t.Tensor) -> t.float:
        """
        Compute masked MSE loss.

        :param forecast: Forecast values. Shape: (batch, time, features)
        :param target: Target values. Shape: (batch, time, features)
        :return: Loss value (scalar)
        """
        # 1 where target is observed, 0 where NaN
        target_mask = ~t.isnan(target)

        # NaN would propagate through the subtraction, so zero those entries out
        squared_error = (forecast - target) ** 2
        squared_error = t.where(target_mask, squared_error, t.zeros_like(squared_error))

        num_valid = t.sum(target_mask)
        if num_valid > 0:
            loss = t.sum(squared_error) / num_valid
        else:
            loss = t.sum(squared_error) * 0.0  # Maintains gradient graph

        return loss


def bray_curtis_loss(pred, true, mask=None):
    """Bray-Curtis dissimilarity as training loss for compositional data.

    The ratio is formed per timestep over the FEATURE axis, then averaged over
    evaluated timesteps — matching PyOmniTS loss_fns/BrayCurtisLoss.py, the
    reported BrayCurtis metric (utils/metrics.py), and the original Keras
    BrayCurtis (MC-prediction/bray_curtis.py, which reduces over axis=-1 and
    means over batch and time).

    The version before 2026-08-07 reduced over time and features jointly, giving
    a ratio-of-sums instead. NUMERICALLY THAT MADE ALMOST NO DIFFERENCE here:
    with simplex projection every pred and true row sums to 1, so every
    per-timestep denominator equals 2 and the two forms are exactly equal.
    (Under the since-removed softmax head they differed by ~0.01%.) This rewrite is about
    being correct by construction rather than by coincidence, and about fixing
    the masking bug below — it does not invalidate earlier results.

    Masking: the old form computed abs(pred*mask - true*mask), so a NaN target
    became NaN*0 = NaN and poisoned the whole loss. NaNs are now cleared after
    the mask is derived. That path is dead in the current loaders (Route B picks
    observed rows as targets) but the signature always advertised it.

    The denominator uses |pred| + |true| (as PyOmniTS does) rather than
    pred + true. These are identical while both are non-negative — the case for
    every script here, since predictions always pass through simplex projection
    before the loss. They differ only if predictions can go negative
    (reachable via --use_clr 1, which scores in log-ratio space), where
    pred + true can shrink past zero and flip the loss negative, which is
    unbounded below; |pred| + |true| keeps the ratio in [0, 1].

    Operates in relative-abundance space; use only when --use_clr 0.
    pred, true: [B, T, C]; mask: [B, T, C] binary (1=valid).
    If mask is None, derives it from ~isnan(true).
    """
    if mask is None:
        mask = (~t.isnan(true)).float()
    true = t.nan_to_num(true, nan=0.0)

    numerator = t.abs(pred - true) * mask
    denominator = (t.abs(pred) + t.abs(true)) * mask

    # Per-timestep dissimilarity over the feature axis: [B, T]
    bc = numerator.sum(dim=-1) / denominator.sum(dim=-1).clamp(min=1e-8)

    # Mean over timesteps that have at least one valid feature
    sample_mask = mask.any(dim=-1).float()
    return (bc * sample_mask).sum() / sample_mask.sum().clamp(min=1)
