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


# Patch the TimeMoE model to add missing _extract_past_from_model_output method
def patch_timemoe_model(model):
    """Add missing methods to TimeMoE model for transformers 4.57+ compatibility"""
    if not hasattr(model, '_extract_past_from_model_output'):
        def _extract_past_from_model_output(outputs, standardize_cache_format=False):
            """Extract past_key_values from model output"""
            if hasattr(outputs, 'past_key_values'):
                past_key_values = outputs.past_key_values
            elif isinstance(outputs, tuple) and len(outputs) > 1:
                past_key_values = outputs[1]
            else:
                past_key_values = None

            if standardize_cache_format and past_key_values is not None:
                # Convert to DynamicCache if needed
                if hasattr(transformers, 'cache_utils'):
                    from transformers.cache_utils import DynamicCache
                    if not isinstance(past_key_values, DynamicCache):
                        cache = DynamicCache()
                        for layer_past in past_key_values:
                            cache.update(layer_past[0], layer_past[1], layer_idx=len(cache.key_cache))
                        past_key_values = cache

            return past_key_values

        model._extract_past_from_model_output = _extract_past_from_model_output

    return model

class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained('Maple728/TimeMoE-50M', trust_remote_code=True)

        # Apply compatibility patches for transformers 4.57+
        self.model = patch_timemoe_model(self.model)

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = torch.nan_to_num(x_enc, nan=0.0)

        B, L, C = x_enc.shape
        x_enc = torch.reshape(x_enc, (B*C, L))

        # Create attention mask: all ones since we have no padding
        attention_mask = torch.ones((B*C, L), dtype=torch.long, device=x_enc.device)

        output = self.model.generate(
            x_enc,
            attention_mask=attention_mask,
            max_new_tokens=self.pred_len,
            pad_token_id=self.model.config.eos_token_id  # Avoid padding issues
        )

        dec_out = torch.reshape(output, (B, output.shape[-1], C))
        dec_out = dec_out[:,-self.pred_len:, :]
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
