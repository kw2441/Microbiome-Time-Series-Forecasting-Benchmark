"""Zero-shot target alignment: forecast to the furthest target offset and score
each target at its own grid offset, as compute_arma.py does.
"""
import numpy as np
import torch


def required_horizon(args, data_provider, flags):
    """Return (horizon, aligned), the grid steps needed to reach every target.

    aligned is False (horizon = pred_len) when the dataset has no target_offsets.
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
