# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import torch.nn as nn
import torch.nn.functional as F
from layers.TargetTime import TargetTimeHead, target_time_enabled, require_target_time


class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()

        self.temporal = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.seq_len),
            nn.Dropout(configs.dropout)
        )

        self.channel = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [B, L, D]
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.channel(x)

        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.layer = configs.e_layers
        self.model = nn.ModuleList([ResBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.pred_len = configs.pred_len
        self.projection = nn.Linear(configs.seq_len, configs.pred_len)

        # --target_time 1 (layers/TargetTime.py): the temporal projection also takes tau.
        self.target_time = target_time_enabled(configs)
        if self.target_time:
            self.tt_head = TargetTimeHead(configs.seq_len, configs.pred_len)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, target_time=None):
        # x: [B, L, D]
        for i in range(self.layer):
            x_enc = self.model[i](x_enc)
        z = x_enc.transpose(1, 2)
        enc_out = self.projection(z)
        if require_target_time(self, target_time):
            enc_out = self.tt_head(z, enc_out, target_time.unsqueeze(1))
        enc_out = enc_out.transpose(1, 2)
        return enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, target_time=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, target_time=target_time)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')
