import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
import timesfm


class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()

        # Load TimesFM model using the correct API
        # According to official docs: https://github.com/google-research/timesfm
        checkpoint = timesfm.TimesFmCheckpoint(
            huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
        )
        hparams = timesfm.TimesFmHparams(
            context_len=configs.seq_len,
            horizon_len=configs.pred_len,
            backend="gpu" if torch.cuda.is_available() else "cpu",
        )
        self.model = timesfm.TimesFm(
            checkpoint=checkpoint,
            hparams=hparams
        )

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = torch.nan_to_num(x_enc, nan=0.0)

        B, L, C = x_enc.shape
        device = x_enc.device
        x_enc = torch.reshape(x_enc, (B*C, L))

        output, _ = self.model.forecast(
            inputs=x_enc.cpu().numpy()
        )
        output = torch.Tensor(output).to(device)

        dec_out = torch.reshape(output, (B, output.shape[-1], C)).to(x_enc.device)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
