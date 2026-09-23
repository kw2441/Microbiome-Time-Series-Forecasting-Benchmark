import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):
    """
    MicroProphet: PatchTST-based transformer tuned for microbiome time-series forecasting.
    Uses microbiome-specific defaults: patch_len=3, stride=1, d_model=64, n_heads=4,
    e_layers=3, d_ff=256 — matching the original MicroProphet HuggingFace configuration
    (microprophet/src/run.py:31-43; its 'nhead': 4 is not a PatchTSTConfig field, but
    num_attention_heads defaults to 4 anyway, so 4 heads is correct).

    NO patch masking. The original sets 'do_mask_input': True, but
    PatchTSTForPrediction.__init__ overrides it — "Setting `do_mask_input` parameter
    to False" (modeling_patchtst.py:1626-1628, transformers>=4.49) — so the original
    never masks, in training or inference.

    Backbone is TSLib's PatchTST, which differs from HuggingFace's in ways this port
    does not reproduce: mean-pooled vs flattened prediction head, post-norm LayerNorm
    vs pre-norm BatchNorm, ReplicationPad1d adding an 11th patch, and unscaled sincos
    positional encoding.

    Output wrapping (softmax over features, RevIN denormalization, simplex projection,
    and hence the original's final F.relu at run.py:86) is handled by
    exp/exp_long_term_forecasting.py, not here.

    Reference: MicroProphet (microprophet/src/run.py)
    """

    def __init__(self, configs, patch_len=3, stride=1):
        """
        patch_len:  int,   patch length for patch_embedding (default=3, per MicroProphet)
        stride:     int,   stride for patch_embedding (default=1, per MicroProphet)
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride

        # Patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(
                Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
        )

        # Prediction head
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.seq_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'classification':
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                self.head_nf * configs.enc_in, configs.num_class)


    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):

        # Patching and embedding: [B, T, C] -> [B, C, T] -> [B*C, patch_num, d_model]
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder: [B*C, patch_num, d_model]
        enc_out, attns = self.encoder(enc_out)

        # Reshape: [B, C, patch_num, d_model] -> [B, C, d_model, patch_num]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Head: [B, C, pred_len] -> [B, pred_len, C]
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        return None
