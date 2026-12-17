# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import torch
import torch.nn as nn


class Normalize(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False, subtract_last=False, non_norm=False):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(Normalize, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self._init_params()

    def forward(self, x, mode: str, mask=None, rezero=True):
        """Normalise or invert.

        :param mask: optional (B, L, 1|C) tensor, 1 = observed. Statistics use observed
            steps only and unobserved steps are set to 0; input must be NaN-free.
        :param rezero: with a mask, False keeps the unobserved steps at their filled value,
            normalized by the observed-step statistics (--mask_revin 2).
        """
        if mode == 'norm':
            self._get_statistics(x, mask)
            x = self._normalize(x, mask if rezero else None)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x, mask=None):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if mask is None:
            # Unmasked path kept verbatim so --mask_revin 0 is bit-identical to upstream.
            if self.subtract_last:
                self.last = x[:, -1, :].unsqueeze(1)
            else:
                self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
            return

        # Population moments over observed steps; clamp(min=1) guards an all-missing window.
        mask = mask.to(dtype=x.dtype)
        count = mask.sum(dim=dim2reduce, keepdim=True).clamp(min=1.0)
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        mean = (x * mask).sum(dim=dim2reduce, keepdim=True) / count
        var = (((x - mean) ** 2) * mask).sum(dim=dim2reduce, keepdim=True) / count
        self.mean = mean.detach()
        self.stdev = torch.sqrt(var + self.eps).detach()

    def _normalize(self, x, mask=None):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        if mask is not None:
            # Re-zero unobserved steps after the affine.
            x = x * mask.to(dtype=x.dtype)
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x
