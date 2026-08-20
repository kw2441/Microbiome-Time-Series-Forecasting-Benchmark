import torch
import torch.nn.functional as F
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from transformers import AutoModelForCausalLM
import transformers

# Patch DynamicCache for compatibility with newer transformers versions
if hasattr(transformers, 'cache_utils'):
    from transformers.cache_utils import DynamicCache

    # Add get_usable_length method if it doesn't exist
    if not hasattr(DynamicCache, 'get_usable_length'):
        def get_usable_length(self, seq_length=None, layer_idx=None):
            """Fallback to get_seq_length for compatibility"""
            if hasattr(self, 'get_seq_length'):
                # get_seq_length expects layer_idx, but if None use 0
                return self.get_seq_length(layer_idx if layer_idx is not None else 0)
            return seq_length if seq_length is not None else 0

        DynamicCache.get_usable_length = get_usable_length

    if not hasattr(DynamicCache, 'seen_tokens'):
        # Add seen_tokens property for backward compatibility
        original_init = DynamicCache.__init__
        def patched_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self._seen_tokens = 0

        @property
        def seen_tokens_property(self):
            if hasattr(self, 'get_seq_length'):
                return self.get_seq_length()
            return getattr(self, '_seen_tokens', 0)

        @seen_tokens_property.setter
        def seen_tokens_setter(self, value):
            self._seen_tokens = value

        DynamicCache.__init__ = patched_init
        DynamicCache.seen_tokens = seen_tokens_property

class Model(nn.Module):
    """Sundial zero-shot forecaster.

    Sundial is a *continuous* flow-matching forecaster, not a token LM: its
    ``forward`` returns ``flow_loss.sample(hidden_states, num_samples)`` in the
    ``logits`` field. Taking an ``argmax`` over that is meaningless.

    We drive ``forward`` directly rather than ``generate()``. Two reasons:

    1. ``config.output_token_lens == [720]`` means one forward pass emits the whole
       horizon at once, so no autoregressive loop is needed for pred_len <= 720.
    2. Sundial's ``TSGenerationMixin`` overrides ``_greedy_search``, which
       transformers removed (4.57.3 has no such method and dispatches to
       ``_sample`` instead). So ``generate()`` would bypass Sundial's own TS
       decoding loop and run token-sampling semantics against continuous output.

    Passing ``use_cache=False`` also keeps us off every ``DynamicCache`` code path
    in the remote model, so the compatibility shim above is not load-bearing here.

    Sundial cannot consume NaN: ``SundialPatchEmbedding.forward`` builds its mask as
    ``torch.ones_like(x)`` without ever checking ``isnan``, and ``revin`` would take
    ``mean``/``std`` over NaN. Input is therefore always filled, even under
    ``--impute none``.
    """

    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained('thuml/sundial-base-128m', trust_remote_code=True)
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Sundial is probabilistic; upstream's example uses 20 sample paths.
        self.num_samples = getattr(configs, 'zs_num_samples', 20)

        # One forward pass emits at most config.output_token_lens[0] (720) steps.
        # Upstream's loop would roll further by feeding back the sample median; this
        # single-pass wrapper cannot, so refuse rather than silently return a short
        # horizon. Never hit by this benchmark (pred_len is 3/5/10).
        max_single_pass = self.model.config.output_token_lens[0]
        if self.pred_len > max_single_pass:
            raise ValueError(
                f'Sundial wrapper does a single forward pass, which emits at most '
                f'{max_single_pass} steps, but pred_len={self.pred_len}. Longer '
                f'horizons need the autoregressive roll-out in '
                f'TSGenerationMixin._greedy_search, which transformers '
                f'{__import__("transformers").__version__} no longer dispatches to.')

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, C = x_enc.shape

        # (B, L, C) -> (B*C, L), one independent series per row. A bare
        # reshape((B*C, L)) would braid the channels together. forward() requires a
        # 2-D [batch, seq_len] input.
        series = x_enc.permute(0, 2, 1).reshape(B * C, L)
        series = torch.nan_to_num(series, nan=0.0)

        # Instance-normalise here rather than via forward(revin=True): that path
        # de-normalises with (B*C, 1) statistics against (B*C, num_samples, horizon)
        # predictions and raises a broadcast error for num_samples > 1. Upstream's
        # TSGenerationMixin.generate hits the same issue and so does its own revin --
        # this mirrors it exactly, including the `+ 1e-5` rather than forward()'s
        # `where(stdev > 1e-2, stdev, 1.0)`, which would leave compositional
        # abundances (~1e-4) essentially unnormalised.
        means = series.mean(dim=-1, keepdim=True)
        stdev = series.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
        normed = (series - means) / stdev

        with torch.no_grad():
            out = self.model(
                input_ids=normed,
                max_output_length=self.pred_len,
                revin=False,         # handled above, over the sample axis
                num_samples=self.num_samples,
                use_cache=False,     # single pass; keeps us off the DynamicCache paths
                return_dict=True,
            )

        # `logits` holds continuous flow-matching samples, not a vocabulary
        # distribution: (B*C, num_samples, horizon).
        pred = out.logits[..., :self.pred_len]
        pred = pred * stdev.unsqueeze(1) + means.unsqueeze(1)
        pred = pred.mean(dim=1)                              # (B*C, pred_len)

        dec_out = pred.reshape(B, C, self.pred_len).permute(0, 2, 1).to(x_enc.device)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
