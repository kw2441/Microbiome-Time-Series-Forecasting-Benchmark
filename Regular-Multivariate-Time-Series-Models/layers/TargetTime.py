"""Target times for the trained MTS models (--target_time 1).

A trained MTS model emits h forecasts matched in order to the next h observed timepoints, whose
distance from the forecast origin varies between windows. With --target_time 1 every model also
receives the time of each target,

    tau_j = d_j / T_in,   d_j = grid steps from the last input step to target j,

following t-PatchGNN's adaptation of MTS models to irregular series (Zhang et al., ICML 2024,
App. A.6.1). The time enters where each model forms its forecasts:

  TargetTimeEmbedding  one forecast per output position (Transformer, Nonstationary_Transformer,
                       Autoformer, FEDformer, TimesNet, MambaSimple; Crossformer through
                       TargetTimeSegmentEmbedding): tau_j * w is added to the hidden state of
                       output position j.
  TargetTimeHead       one linear head for all h forecasts (DLinear, TSMixer, PatchTST,
                       MicroProphet, TimeXer, iTransformer, MC_prediction): forecast j becomes
                       (W_j + tau_j U_j) z + b_j + tau_j v_j.

The new parameters start at zero without drawing random numbers, so training starts from the
unmodified model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def target_time_enabled(configs):
    return bool(int(getattr(configs, 'target_time', 0) or 0))


def require_target_time(model, target_time):
    """Fail loudly when a --target_time 1 model is called without target times."""
    if model.target_time and target_time is None:
        raise ValueError(f'{type(model).__module__}: built with --target_time 1 but '
                         f'called without target times')
    return model.target_time and target_time is not None


class TargetTimeEmbedding(nn.Module):
    """tau (B, H) -> (B, H, d_model) = tau_j * w, with w initialised at zero."""

    def __init__(self, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d_model))

    def forward(self, tau):
        return tau.unsqueeze(-1).to(self.weight.dtype) * self.weight

    def add_to_last(self, h, tau):
        """h (B, L, d_model) with the embedding added to its last H = tau.shape[-1] positions."""
        H = tau.shape[-1]
        e = self(tau).to(h.dtype)
        return torch.cat([h[:, :h.shape[1] - H], h[:, h.shape[1] - H:] + e], dim=1)


class TargetTimeSegmentEmbedding(nn.Module):
    """Crossformer: a decoder query predicts seg_len steps, so it embeds the tau of each.
    tau (B, n_seg * seg_len) -> (B, n_seg, d_model) = sum_k tau_{s,k} W_k, with W at zero."""

    def __init__(self, seg_len, d_model):
        super().__init__()
        self.seg_len = seg_len
        self.weight = nn.Parameter(torch.zeros(seg_len, d_model))

    def forward(self, tau):
        tau = tau.reshape(tau.shape[0], -1, self.seg_len).to(self.weight.dtype)
        return torch.einsum('bsk,kd->bsd', tau, self.weight)


class TargetTimeHead(nn.Module):
    """Target-time term of a linear head, tau_j * (U_j z + v_j), with U and v at zero."""

    def __init__(self, in_features, horizon):
        super().__init__()
        self.U = nn.Parameter(torch.zeros(horizon, in_features))
        self.v = nn.Parameter(torch.zeros(horizon))

    def forward(self, z, out, tau):
        """z (..., in_features) is the head input, out (..., H) the head output on z,
        tau broadcastable to out."""
        return out + tau.to(out.dtype) * F.linear(z, self.U, self.v)


def flatten_head(head, x, tt_head=None, tau=None):
    """FlattenHead forward (flatten -> linear -> dropout) with the target-time term
    added to the linear output, where a concatenated input would enter.
    x (B, C, d_model, n_patch); tau (B, H)."""
    z = head.flatten(x)
    out = head.linear(z)
    if tt_head is not None and tau is not None:
        out = tt_head(z, out, tau.unsqueeze(1))
    return head.dropout(out)
