# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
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
    """Masked MSE: averages over observed (non-NaN) targets only."""
    def forward(self, forecast: t.Tensor, target: t.Tensor) -> t.float:
        """Masked MSE; forecast and target are (batch, time, features)."""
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
    """Bray-Curtis loss: per-timestep ratio over features, averaged over valid timesteps.

    Matches PyOmniTS BrayCurtisLoss and the reported metric. pred, true, mask: [B, T, C];
    mask defaults to ~isnan(true). Use with --use_clr 0.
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
