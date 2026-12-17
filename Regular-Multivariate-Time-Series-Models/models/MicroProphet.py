from torch import nn
from transformers import PatchTSTConfig, PatchTSTForPrediction

from layers.TargetTime import TargetTimeHead, target_time_enabled, require_target_time


class Model(nn.Module):
    """MicroProphet: Hugging Face's PatchTSTForPrediction with the authors' settings.

    patch_length 3, patch_stride 1, d_model 64, 3 layers, ffn_dim 256, 4 heads, no input
    scaling, mean-pooled linear head. PatchTSTForPrediction disables input masking itself.
    Needs an input window longer than one patch.

    Reference: https://github.com/HUST-NingKang-Lab/MicroProphet
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.net = PatchTSTForPrediction(PatchTSTConfig(
            num_input_channels=configs.enc_in,
            context_length=configs.seq_len,
            do_mask_input=True,
            num_hidden_layers=configs.e_layers,
            d_model=configs.d_model,
            patch_length=3,
            patch_stride=1,
            num_attention_heads=configs.n_heads,
            ffn_dim=configs.d_ff,
            scaling=False,
            prediction_length=configs.pred_len,
        ))
        # Same attention without storing the attention maps.
        self.net.config._attn_implementation = "sdpa"
        # --target_time 1 (layers/TargetTime.py): the linear head also takes tau.
        self.target_time = target_time_enabled(configs)
        self._tau = None
        if self.target_time:
            self.tt_head = TargetTimeHead(configs.d_model, configs.pred_len)
            self.net.head.projection.register_forward_hook(self._add_target_time)

    def _add_target_time(self, module, inputs, output):
        """inputs[0]: pooled representation (B, C, d_model); output (B, C, pred_len)."""
        return output if self._tau is None else self.tt_head(inputs[0], output, self._tau.unsqueeze(1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, target_time=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            self._tau = target_time if require_target_time(self, target_time) else None
            return self.net(past_values=x_enc).prediction_outputs     # (B, pred_len, C)
        return None
