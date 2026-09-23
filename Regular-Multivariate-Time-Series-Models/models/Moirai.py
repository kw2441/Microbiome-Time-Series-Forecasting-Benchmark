import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from uni2ts.eval_util.plot import plot_single
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = Moirai2Forecast(
            module=Moirai2Module.from_pretrained(
                f"Salesforce/moirai-2.0-R-small",
            ),
            # Out to the furthest target offset under --zs_align_targets (exp/_zs_align.py).
            prediction_length=getattr(configs, 'zs_horizon', None) or configs.pred_len,
            context_length=configs.seq_len,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        ).to('cuda' if torch.cuda.is_available() else 'cpu')

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Moirai2Forecast.predict() sets past_observed_target = ~isnan(past_target) and
        # fills the gaps with CausalMeanImputation, so NaN is its intended input. Under
        # --impute none we stop pre-filling and let it do that itself.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if not self.keep_nan:
            x_enc = torch.nan_to_num(x_enc, nan=0.0)
        outputs = []
        for i in range(x_enc.shape[-1]):
            output = self.model.predict(x_enc[...,i].cpu().numpy())
            output = np.mean(output, axis=1)
            outputs.append(torch.Tensor(output).to(x_enc.device))
        dec_out = torch.stack(outputs, dim=-1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
