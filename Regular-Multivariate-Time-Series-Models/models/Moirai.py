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
from uni2ts.transform.imputation import CausalMeanImputation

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
        # Moirai-2 expects NaN gaps: it fills them with CausalMeanImputation (its
        # pretraining imputation) and reads past_observed_target = ~isnan as an input
        # feature. Under --impute none we stop pre-filling and let _context do that.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'
        self.impute = CausalMeanImputation()

    def _context(self, x):
        """(n, L) numpy windows with NaN gaps -> Moirai2Forecast.forward inputs.

        Mirrors Moirai2Forecast.predict() except for the imputation. predict()
        reshapes each series to (L, 1), but uni2ts's CausalMeanImputation reads a
        2-D array as (dim, L); on (L, 1) it sets every gap to 0 (in place) and never
        computes the causal mean. Imputing each 1-D series takes the intended path.
        """
        observed = ~np.isnan(x)
        values = np.stack([s if o.all() else self.impute(s.copy())
                           for s, o in zip(x, observed)])
        ctx = self.model.hparams.context_length
        n, L = x.shape
        is_pad = np.zeros((n, ctx), dtype=bool)
        if L >= ctx:
            values, observed = values[:, -ctx:], observed[:, -ctx:]
        else:
            # predict() left-pads with each series' first value and flags the pad.
            pad = ctx - L
            values = np.concatenate([np.repeat(values[:, :1], pad, 1), values], 1)
            observed = np.concatenate([np.repeat(observed[:, :1], pad, 1), observed], 1)
            is_pad[:, :pad] = True
        dev = self.model.device
        return (torch.tensor(values[..., None], dtype=torch.float32, device=dev),
                torch.tensor(observed[..., None], device=dev),
                torch.tensor(is_pad, device=dev))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if not self.keep_nan:
            x_enc = torch.nan_to_num(x_enc, nan=0.0)
        outputs = []
        for i in range(x_enc.shape[-1]):
            target, observed, is_pad = self._context(x_enc[..., i].detach().cpu().numpy())
            with torch.no_grad():
                output = self.model(past_target=target, past_observed_target=observed,
                                    past_is_pad=is_pad)
            # (batch, quantile, horizon): the point forecast is the mean of the quantiles.
            outputs.append(output.mean(dim=1).to(x_enc.device))
        dec_out = torch.stack(outputs, dim=-1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
