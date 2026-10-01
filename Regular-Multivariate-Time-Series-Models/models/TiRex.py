# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from tirex import load_model, ForecastModel


class Model(nn.Module):
    """TiRex zero-shot forecaster: one univariate series per channel.

    Under --impute none, NaN is passed through; TiRex masks it natively.
    """

    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = load_model("NX-AI/TiRex")
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Forecast length: furthest target offset under --zs_align_targets, else pred_len.
        self.horizon = getattr(configs, 'zs_horizon', None) or configs.pred_len
        # Let the model see the real missingness pattern when nothing was filled.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, C = x_enc.shape

        # (B, L, C) -> (B*C, L); permute first so each row is one channel.
        series = x_enc.permute(0, 2, 1).reshape(B * C, L)
        if not self.keep_nan:
            series = torch.nan_to_num(series, nan=0.0)

        # Second return is the *median* (quantiles[..., index(0.5)]), not the mean.
        quantiles, median = self.model.forecast(series, prediction_length=self.horizon)
        median = median.to(x_enc.device)

        # Trim to horizon (output comes in multiples of 32), then back to (B, horizon, C).
        dec_out = median.reshape(B, C, -1)[..., :self.horizon].permute(0, 2, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
