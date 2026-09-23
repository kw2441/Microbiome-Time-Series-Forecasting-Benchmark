import torch
import torch.nn as nn
from torch import Tensor

from utils.ExpConfigs import ExpConfigs


class Loss(nn.Module):
    def __init__(self, configs: ExpConfigs):
        super(Loss, self).__init__()

    def forward(
        self,
        pred: Tensor,
        true: Tensor,
        mask: Tensor | None = None,
        **kwargs
    ) -> dict[str, Tensor]:
        # BEGIN adaptor
        if mask is None:
            mask = torch.ones_like(true, device=true.device)
        # END adaptor

        # Bray-Curtis dissimilarity per element: |p - t| / (|p| + |t|)
        numerator = torch.abs(pred - true) * mask
        denominator = (torch.abs(pred) + torch.abs(true)) * mask

        # per-sample sum over feature dimension (last dim)
        num_sum = numerator.sum(dim=-1)
        den_sum = denominator.sum(dim=-1)

        bc = num_sum / den_sum.clamp(min=1e-8)  # shape: (..., seq)

        # average over all evaluated positions (where any feature has a valid mask)
        sample_mask = mask.any(dim=-1).float()  # (..., seq)
        n_eval = sample_mask.sum()
        loss = (bc * sample_mask).sum() / n_eval.clamp(min=1)

        return {
            "loss": loss,
            "loss_reduction_none": numerator  # same shape as pred
        }
