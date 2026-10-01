# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
import timesfm


class Model(nn.Module):
    """TimesFM 2.5 (200M) zero-shot forecaster: one univariate series per channel.

    forecast() pads short contexts itself. Under --impute none, NaN is passed
    through and TimesFM interpolates it. Not an nn.Module; it manages its own device.
    """

    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch")

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Forecast length: furthest target offset under --zs_align_targets, else pred_len.
        self.horizon = getattr(configs, 'zs_horizon', None) or configs.pred_len
        # Native handling is linear interpolation; see the class docstring.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'
        self.per_core_batch_size = getattr(configs, 'timesfm_batch_size', 32)
        self._compiled_for = None

    def _ensure_compiled(self, context_len):
        """Compile once per (context_len, horizon); configs.seq_len can be stale."""
        key = (context_len, self.horizon)
        if self._compiled_for == key:
            return
        self.model.compile(timesfm.ForecastConfig(
            max_context=context_len,
            max_horizon=self.horizon,
            normalize_inputs=True,
            per_core_batch_size=self.per_core_batch_size,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,      # abundances are non-negative
            fix_quantile_crossing=True,
        ))
        self._compiled_for = key

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, C = x_enc.shape
        self._ensure_compiled(L)

        # (B, L, C) -> (B*C, L); permute first so each row is one channel.
        series = x_enc.permute(0, 2, 1).reshape(B * C, L)
        if not self.keep_nan:
            series = torch.nan_to_num(series, nan=0.0)

        # inputs is typed list[np.ndarray] -- a list of 1-D contexts.
        point, _quantiles = self.model.forecast(
            horizon=self.horizon,
            inputs=list(series.detach().cpu().numpy()),
        )

        # Trim to horizon (output comes in multiples of 128), then back to (B, horizon, C).
        dec_out = torch.as_tensor(np.asarray(point), dtype=x_enc.dtype,
                                  device=x_enc.device)
        dec_out = dec_out[..., :self.horizon].reshape(B, C, self.horizon)
        return dec_out.permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
