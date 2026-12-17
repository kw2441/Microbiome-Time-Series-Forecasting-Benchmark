# Adapted from https://github.com/Ladbaby/PyOmniTS (2309da3) and https://github.com/ranakroychowdhury/PrimeNet
import torch
import torch.nn as nn
from einops import *
from torch import Tensor

from layers.PrimeNet.models import TimeBERTConfig, TimeBERTForInterpolation
from utils.ExpConfigs import ExpConfigs
from utils.globals import logger


class Model(nn.Module):
    '''
    - paper: "PrimeNet: Pre-training for Irregular Multivariate Time Series" (AAAI 2023)
    - paper link: https://ojs.aaai.org/index.php/AAAI/article/view/25876
    - code adapted from: https://github.com/ranakroychowdhury/PrimeNet

    The published procedure: (1) self-supervised pretraining of TimeBERT on the input windows
    (utils/primenet_pretraining.py, called by exp_main before training); (2) fine-tuning of
    TimeBERTForInterpolation, i.e. the pretrained TimeBERT with a new head, on the task loss. A
    forecast is an interpolation query at the target times: the target rows enter the sequence with
    mask 0, next to the observed rows, so that the time attention reads the history.
    '''
    def __init__(
        self,
        configs: ExpConfigs
    ):
        super(Model, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len_max_irr or configs.seq_len
        self.pred_len = configs.pred_len_max_irr or configs.pred_len
        if configs.task_name not in ["long_term_forecast", "short_term_forecast"]:
            raise NotImplementedError()
        assert configs.n_train_stages == 1, "--n_train_stages 1: pretraining runs before the training stage, see utils/primenet_pretraining.py"

        self.config = TimeBERTConfig(
            dataset="P12",  # selects the authors' interpolation head for clinical series (physionet, MIMIC-III)
            input_dim=configs.enc_in,
            pretrain_tasks="full2",
            cls_query=torch.linspace(0, 1., 128),
            hidden_size=configs.d_model,
            embed_time=128,
            num_heads=configs.n_heads,
            learn_emb=True,
            freq=configs.freq,
            pooling=configs.primenet_pooling,
            max_length=max(self.seq_len + self.pred_len + 1, 512),
            dropout=0.3,
            temp=0.05
        )
        self.model = TimeBERTForInterpolation(self.config)

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor | None = None,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        **kwargs
    ):
        # BEGIN adaptor
        BATCH_SIZE, SEQ_LEN, ENC_IN = x.shape
        Y_LEN = self.pred_len
        if x_mark is None:
            x_mark = repeat(torch.arange(end=x.shape[1], dtype=x.dtype, device=x.device) / x.shape[1], "L -> B L 1", B=x.shape[0])
        if x_mask is None:
            x_mask = torch.ones_like(x, dtype=x.dtype, device=x.device)
        if y is None:
            logger.warning(f"y is missing for the model input. This is only reasonable when the model is testing flops!")
            y = torch.ones((BATCH_SIZE, Y_LEN, ENC_IN), dtype=x.dtype, device=x.device)
        if y_mark is None:
            y_mark = repeat(torch.arange(end=y.shape[1], dtype=y.dtype, device=y.device) / y.shape[1], "L -> B L 1", B=y.shape[0])
        if y_mask is None:
            y_mask = torch.ones_like(y, device=y.device, dtype=y.dtype)
        # END adaptor

        # One sequence per window: rows in time order (observed rows, then the
        # target rows with value 0 and mask 0), zeros behind them.
        PRED_LEN = y.shape[1]
        padding = torch.cat([x_mask.sum(dim=-1) == 0, torch.zeros_like(y_mask[:, :, 0], dtype=torch.bool)], dim=1)
        order = torch.argsort(padding.long(), dim=1, stable=True)
        time = torch.cat([x_mark[:, :, 0], y_mark[:, :, 0]], dim=1).masked_fill(padding, 0.0).gather(1, order)
        index = order.unsqueeze(-1).expand(-1, -1, ENC_IN)
        value = torch.cat([x * x_mask, torch.zeros_like(y)], dim=1).gather(1, index)
        mask = torch.cat([x_mask, torch.zeros_like(y_mask)], dim=1).gather(1, index)

        out = self.model(torch.cat([value, mask], dim=-1), time)        # (B, L, V)

        n_observed = (~padding[:, :SEQ_LEN]).sum(dim=1, keepdim=True)
        rows = n_observed + torch.arange(PRED_LEN, device=x.device).unsqueeze(0)
        pred = out.gather(1, rows.unsqueeze(-1).expand(-1, -1, ENC_IN))
        f_dim = -1 if self.configs.features == 'MS' else 0
        return {
            "pred": pred[:, :, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:]
        }
