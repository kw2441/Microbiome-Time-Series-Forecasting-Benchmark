import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
import timesfm


class Model(nn.Module):
    """TimesFM 2.5 (200M) zero-shot forecaster.

    Univariate: ``forecast()`` takes a list of 1-D contexts, one per series, so
    channels are forecast independently. TimesFM has no multivariate mode.

    Short contexts need no special handling, unlike TimesFM 1.0:

    * ``compile()`` rounds ``max_context`` up to a multiple of ``input_patch_len``
      (32) and ``max_horizon`` up to ``output_patch_len`` (128) by itself.
    * ``forecast()`` zero-pads any series shorter than ``max_context`` and builds a
      matching padding mask, which the model consumes as a feature
      (``torch.cat([inputs, masks], dim=-1)`` in the tokenizer).

    The previous 1.0 wrapper set ``context_len=configs.seq_len``; with seq_len=12
    that reached ``torch.reshape(inputs, (batch, -1, 32))`` and raised, which is why
    TimesFM has no rows in result_zero_shot_forecast.txt.

    NaN handling is native but **imputation-based, not mask-based**:
    ``forecast()`` applies ``strip_leading_nans`` then ``linear_interpolation``.
    Under ``--impute none`` we pass NaN through and inherit that interpolation as
    the model's own missing-data policy -- comparable in spirit to Moirai's
    CausalMeanImputation, but not to the isnan masks of Chronos2/TiRex.

    TimesFM manages its own device (``load_checkpoint`` calls ``self.to(self.device)``)
    and is not an nn.Module, so the exp-level ``.float()``/``.to(device)`` do not
    touch it -- same as the Chronos and TiRex pipelines.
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
        # Steps to forecast: out to the furthest target offset under --zs_align_targets
        # (exp/_zs_align.py), else pred_len.
        self.horizon = getattr(configs, 'zs_horizon', None) or configs.pred_len
        # Native handling is linear interpolation; see the class docstring.
        self.keep_nan = getattr(configs, 'impute', '') == 'none'
        self.per_core_batch_size = getattr(configs, 'timesfm_batch_size', 32)
        self._compiled_for = None

    def _ensure_compiled(self, context_len):
        """Compile once per window shape.

        Keyed on the *actual* context length rather than configs.seq_len: the
        microbiome loaders rewrite args.seq_len after the model is built
        (EastSound divides by _HOURS_PER_ROW), so configs.seq_len is stale here.
        compile() rounds both bounds up to legal multiples internally.
        """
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

        # (B, L, C) -> (B*C, L), one independent series per row. A bare
        # reshape((B*C, L)) would braid the channels together.
        series = x_enc.permute(0, 2, 1).reshape(B * C, L)
        if not self.keep_nan:
            series = torch.nan_to_num(series, nan=0.0)

        # inputs is typed list[np.ndarray] -- a list of 1-D contexts.
        point, _quantiles = self.model.forecast(
            horizon=self.horizon,
            inputs=list(series.detach().cpu().numpy()),
        )

        # (B*C, horizon) -> (B, pred_len, C). horizon is a multiple of the output
        # patch size (128), so slice back down to pred_len.
        dec_out = torch.as_tensor(np.asarray(point), dtype=x_enc.dtype,
                                  device=x_enc.device)
        dec_out = dec_out[..., :self.horizon].reshape(B, C, self.horizon)
        return dec_out.permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
