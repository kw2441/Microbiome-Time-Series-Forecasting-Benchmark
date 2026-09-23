import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from tirex import load_model, ForecastModel


class Model(nn.Module):
    """TiRex zero-shot forecaster.

    Univariate by design: ``ForecastModel.forecast`` takes
    ``[batch_dim, forecast_len, quantile_count]`` with no variate or group concept,
    so channels are forecast independently -- one series per row.

    TiRex accepts NaN natively: ``_forward_model_tokenized`` builds
    ``torch.isnan(input_token).logical_not()`` and feeds that mask to the model
    alongside the (zero-filled) values. Under ``--impute none`` we therefore pass
    NaN straight through instead of destroying it with ``nan_to_num``.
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
        # Steps to forecast: out to the furthest target offset under --zs_align_targets
        # (exp/_zs_align.py), else pred_len.
        self.horizon = getattr(configs, 'zs_horizon', None) or configs.pred_len
        # Let the model see the real missingness pattern when nothing was filled.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, C = x_enc.shape

        # (B, L, C) -> (B*C, L), one independent series per row. A bare
        # reshape((B*C, L)) would braid the channels together -- row 0 would come
        # out as [ch0_t0, ch1_t0, ch2_t0, ch0_t1, ...] -- so permute first.
        series = x_enc.permute(0, 2, 1).reshape(B * C, L)
        if not self.keep_nan:
            series = torch.nan_to_num(series, nan=0.0)

        # Second return is the *median* (quantiles[..., index(0.5)]), not the mean.
        quantiles, median = self.model.forecast(series, prediction_length=self.horizon)
        median = median.to(x_enc.device)

        # (B*C, horizon) -> (B, pred_len, C). The returned horizon is a multiple of
        # output_patch_size (32), so slice back down to pred_len.
        dec_out = median.reshape(B, C, -1)[..., :self.horizon].permute(0, 2, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
