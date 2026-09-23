import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from chronos import BaseChronosPipeline


class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device)
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Steps to forecast: out to the furthest target offset under --zs_align_targets
        # (exp/_zs_align.py), else pred_len.
        self.horizon = getattr(configs, 'zs_horizon', None) or configs.pred_len
        # Chronos derives its observation mask from isnan(context), so under
        # --impute none we hand it the unfilled window and let it mask internally.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if not self.keep_nan:
            x_enc = torch.nan_to_num(x_enc, nan=0.0)

        B, L, C = x_enc.shape
        x_enc = x_enc.permute(0, 2, 1)
        quantiles, dec_out = self.model.predict_quantiles(x_enc.cpu().numpy(), prediction_length=self.horizon, quantile_levels=[0.1, 0.5, 0.9])
        dec_out = torch.stack(dec_out, dim=0).to(x_enc.device)
        dec_out= dec_out.permute(0, 2, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
