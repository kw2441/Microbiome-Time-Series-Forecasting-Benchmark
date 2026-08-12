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

    def forward(self, x, mode: str, mask=None):
        """Normalise or invert.

        :param mask: optional (B, L, 1) or (B, L, C) tensor, 1 = observed. When given,
            the window statistics are taken over observed steps only and the unobserved
            steps are forced to exactly 0.0 in normalised space -- which is the window
            mean in data space, so whatever value filled the gap never reaches the model.
            When None the behaviour is bit-for-bit the pre-mask implementation.

            The masked path requires dense input: NaN * 0 == NaN in IEEE-754, so a NaN
            sitting in a masked position would poison the whole reduction. Imputation
            stays mandatory even though the imputed *value* stops mattering.
        """
        if mode == 'norm':
            self._get_statistics(x, mask)
            x = self._normalize(x, mask)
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
            # Unmasked path, kept separate rather than folded into the masked one:
            # torch.mean/torch.var reduce in a different order from (x*m).sum()/n, so
            # the two agree only to ~1 ULP. Keeping this branch byte-for-byte is what
            # guarantees --mask_revin 0 (and TimeMixer/TimeFilter) are exactly unchanged.
            if self.subtract_last:
                self.last = x[:, -1, :].unsqueeze(1)
            else:
                self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
            return

        # Same estimator as above -- per-(batch, channel) first moment and *population*
        # second moment over time -- only the sample set changes: the denominator goes
        # from L to the number of observed steps. clamp(min=1) covers an all-missing
        # window; Route B anchors every window on an observed row, so it never binds
        # in practice.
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
            # Re-zero the unobserved steps. Applied after the affine so a missing step
            # maps to 0 rather than to affine_bias.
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
