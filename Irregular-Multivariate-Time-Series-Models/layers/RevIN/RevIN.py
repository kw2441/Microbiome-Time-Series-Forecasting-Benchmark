import torch
import torch.nn as nn
from torch import Tensor


class MaskedDivMean(nn.Module):
    """
    Per-window mean normalization, consistent with MaskedRevIN.
    Computes per-feature means over observed time steps, divides input by them
    (norm), and multiplies back (denorm). Stores statistics from 'norm' call.
    """
    def __init__(self, num_features: int, eps: float = 1e-8):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: Tensor, mode: str, mask: Tensor = None) -> Tensor:
        if mode == 'norm':
            self._get_statistics(x, mask)
            return x / self.mean
        elif mode == 'denorm':
            return x * self.mean
        else:
            raise NotImplementedError

    def _get_statistics(self, x: Tensor, mask: Tensor = None):
        if mask is not None:
            obs = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1, V)
            self.mean = ((x * mask).sum(dim=1, keepdim=True) / obs).detach()
        else:
            self.mean = x.mean(dim=1, keepdim=True).detach()  # (B, 1, V)
        self.mean = torch.where(
            self.mean.abs() < self.eps,
            torch.ones_like(self.mean),
            self.mean,
        )


class MaskedRevIN(nn.Module):
    """
    Reversible instance normalization for IMTS data.
    Computes per-channel statistics only over observed positions (mask==1).
    Falls back to standard mean/std when no mask is provided.
    No learnable affine parameters — pure instance normalization.
    """
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: Tensor, mode: str, mask: Tensor = None) -> Tensor:
        if mode == 'norm':
            self._get_statistics(x, mask)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _get_statistics(self, x: Tensor, mask: Tensor = None):
        # x: (B, T, C); mask: (B, T, C) with 1=observed, 0=missing/padding
        if mask is not None:
            obs = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1, C)
            self.mean = ((x * mask).sum(dim=1, keepdim=True) / obs).detach()
            var = ((x - self.mean) ** 2 * mask).sum(dim=1, keepdim=True) / obs
        else:
            self.mean = x.mean(dim=1, keepdim=True).detach()
            var = x.var(dim=1, keepdim=True, unbiased=False)
        self.stdev = torch.sqrt(var + self.eps).detach()

    def _normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.stdev

    def _denormalize(self, x: Tensor) -> Tensor:
        return x * self.stdev + self.mean


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True, subtract_last=False):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str, **kwargs):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError()
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        if self.subtract_last:
            self.last = x[:,-1,:].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps*self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x