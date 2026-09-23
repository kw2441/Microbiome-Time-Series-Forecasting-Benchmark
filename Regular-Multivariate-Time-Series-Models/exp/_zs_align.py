"""Target-offset alignment for zero-shot forecasting on the microbiome loaders.

Route B targets are the next ``pred_len`` *observed* grid rows after the input
window, so on a sparse grid the k-th target can sit many grid steps past step k.
A zero-shot model cannot learn that mapping, so instead of scoring its k-th
forecast step against the k-th target, it forecasts out to the furthest target
offset and each target is read at its own offset. This is the rule
``Irregular-Multivariate-Time-Series-Models/compute_arma.py::_forecast_windows``
already applies to ARMA.
"""
import numpy as np
import torch


def required_horizon(args, data_provider, flags):
    """Grid steps a zero-shot model must forecast to reach every target.

    Loads each split in ``flags`` (which also lets loaders that rewrite
    ``args.seq_len`` -- EastSound converts hours to rows -- do so before the model
    is built) and returns ``(horizon, aligned)``. ``aligned`` is False when the
    dataset exposes no ``target_offsets`` (every non-microbiome loader), in which
    case the horizon falls back to ``pred_len`` and nothing changes.
    """
    if not getattr(args, 'zs_align_targets', 0):
        return args.pred_len, False
    horizon = 0
    for flag in flags:
        data_set, _ = data_provider(args, flag)
        offsets = getattr(data_set, 'target_offsets', None)
        if offsets is None:
            return args.pred_len, False
        if len(offsets):
            horizon = max(horizon, int(np.max(offsets)) + 1)
    return max(horizon, args.pred_len), True


def gather_targets(outputs, offsets):
    """(B, H, C) forecast -> (B, pred_len, C) at each sample's target offsets."""
    idx = offsets.to(device=outputs.device, dtype=torch.long)
    if int(idx.max()) >= outputs.shape[1]:
        raise ValueError(f'target offset {int(idx.max())} is beyond the forecast '
                         f'horizon {outputs.shape[1]}')
    return torch.gather(outputs, 1, idx.unsqueeze(-1).expand(-1, -1, outputs.shape[-1]))
