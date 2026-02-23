# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""T5 encoder-decoder model."""

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._activations import ACT2FN
from onnx_genai_models.components._common import Embedding, Linear
from onnx_genai_models.components._rms_norm import RMSNorm

# ---------------------------------------------------------------------------
# T5 Components
# ---------------------------------------------------------------------------


class T5Attention(nn.Module):
    """T5 attention with optional relative position bias.

    For the encoder, this is bidirectional. For the decoder self-attention,
    this is causal. Cross-attention has no position bias.
    """

    def __init__(
        self,
        config: ArchitectureConfig,
        has_relative_attention_bias: bool = False,
        is_causal: bool = False,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.is_causal = is_causal

        self.q_proj = Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        if has_relative_attention_bias:
            self.relative_attention_bias = Embedding(
                config.relative_attention_num_buckets, self.num_heads
            )
        else:
            self.relative_attention_bias = None

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        key_value_states=None,
        attention_bias=None,
        past_key_value=None,
    ):
        query_states = self.q_proj(op, hidden_states)

        if key_value_states is not None:
            # Cross-attention: K/V from encoder
            key_states = self.k_proj(op, key_value_states)
            value_states = self.v_proj(op, key_value_states)
        else:
            key_states = self.k_proj(op, hidden_states)
            value_states = self.v_proj(op, hidden_states)

        if past_key_value is not None:
            past_key, past_value = past_key_value
        else:
            past_key = None
            past_value = None

        attn_output, present_key, present_value = op.Attention(
            query_states,
            key_states,
            value_states,
            attention_bias,
            past_key,
            past_value,
            q_num_heads=self.num_heads,
            kv_num_heads=self.num_heads,
            scale=float(self.head_dim**-0.5),
            is_causal=1 if self.is_causal else 0,
            _outputs=3,
        )

        output = self.o_proj(op, attn_output)
        return output, (present_key, present_value)


class T5EncoderBlock(nn.Module):
    """T5 encoder block: pre-norm self-attention + pre-norm FFN."""

    def __init__(
        self,
        config: ArchitectureConfig,
        has_relative_attention_bias: bool = False,
    ):
        super().__init__()
        self.self_attn = T5Attention(
            config, has_relative_attention_bias=has_relative_attention_bias
        )
        self.self_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = _T5FFN(config)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, op: builder.OpBuilder, hidden_states, attention_bias=None):
        residual = hidden_states
        hidden_states = self.self_attn_norm(op, hidden_states)
        hidden_states, _ = self.self_attn(op, hidden_states, attention_bias=attention_bias)
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.ffn_norm(op, hidden_states)
        hidden_states = self.ffn(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states


class T5DecoderBlock(nn.Module):
    """T5 decoder block: self-attn + cross-attn + FFN, all pre-norm."""

    def __init__(
        self,
        config: ArchitectureConfig,
        has_relative_attention_bias: bool = False,
    ):
        super().__init__()
        self.self_attn = T5Attention(
            config, has_relative_attention_bias=has_relative_attention_bias, is_causal=True
        )
        self.self_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cross_attn = T5Attention(config)
        self.cross_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = _T5FFN(config)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        encoder_hidden_states,
        attention_bias=None,
        past_key_value=None,
        cross_past_key_value=None,
    ):
        # Self-attention
        residual = hidden_states
        hidden_states = self.self_attn_norm(op, hidden_states)
        hidden_states, self_kv = self.self_attn(
            op, hidden_states, attention_bias=attention_bias, past_key_value=past_key_value
        )
        hidden_states = op.Add(residual, hidden_states)

        # Cross-attention
        residual = hidden_states
        hidden_states = self.cross_attn_norm(op, hidden_states)
        hidden_states, cross_kv = self.cross_attn(
            op,
            hidden_states,
            key_value_states=encoder_hidden_states,
            past_key_value=cross_past_key_value,
        )
        hidden_states = op.Add(residual, hidden_states)

        # FFN
        residual = hidden_states
        hidden_states = self.ffn_norm(op, hidden_states)
        hidden_states = self.ffn(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, self_kv, cross_kv


class _T5FFN(nn.Module):
    """T5 feed-forward: Linear → act → Linear."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.wi = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.wo = Linear(config.intermediate_size, config.hidden_size, bias=False)
        self._act_fn = ACT2FN[config.hidden_act]

    def forward(self, op: builder.OpBuilder, hidden_states):
        hidden_states = self.wi(op, hidden_states)
        hidden_states = self._act_fn(op, hidden_states)
        return self.wo(op, hidden_states)


# ---------------------------------------------------------------------------
# T5 Encoder and Decoder top-level models
# ---------------------------------------------------------------------------


class T5Encoder(nn.Module):
    """T5 encoder stack."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.block = nn.ModuleList(
            [
                T5EncoderBlock(config, has_relative_attention_bias=(i == 0))
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, op: builder.OpBuilder, input_ids, attention_mask=None):
        hidden_states = self.embed_tokens(op, input_ids)
        for block in self.block:
            hidden_states = block(op, hidden_states, attention_bias=attention_mask)
        hidden_states = self.final_layer_norm(op, hidden_states)
        return hidden_states


class T5Decoder(nn.Module):
    """T5 decoder stack with cross-attention and KV cache."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        num_decoder_layers = getattr(config, "num_decoder_layers", config.num_hidden_layers)
        self.block = nn.ModuleList(
            [
                T5DecoderBlock(config, has_relative_attention_bias=(i == 0))
                for i in range(num_decoder_layers)
            ]
        )
        self.final_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        encoder_hidden_states,
        attention_mask=None,
        past_key_values=None,
        cross_past_key_values=None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)

        past_kvs = past_key_values or [None] * len(self.block)
        cross_past_kvs = cross_past_key_values or [None] * len(self.block)
        present_self_kvs = []
        present_cross_kvs = []

        for block, past_kv, cross_kv in zip(self.block, past_kvs, cross_past_kvs):
            hidden_states, self_kv, cross_kv_out = block(
                op,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_bias=attention_mask,
                past_key_value=past_kv,
                cross_past_key_value=cross_kv,
            )
            present_self_kvs.append(self_kv)
            present_cross_kvs.append(cross_kv_out)

        hidden_states = self.final_layer_norm(op, hidden_states)
        logits = self.lm_head(op, hidden_states)
        return logits, present_self_kvs, present_cross_kvs


# ---------------------------------------------------------------------------
# T5 Model (wraps encoder + decoder)
# ---------------------------------------------------------------------------


class T5ForConditionalGeneration(nn.Module):
    """T5 encoder-decoder model for conditional generation (seq2seq).

    This model produces a ModelPackage with separate encoder and decoder
    components for efficient inference.
    """

    default_task = "seq2seq"
    category = "encoder-decoder"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.encoder = T5Encoder(config)
        self.decoder = T5Decoder(config)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        new_state_dict = {}
        for name, tensor in state_dict.items():
            new_name = _rename_t5_weight(name)
            if new_name is not None:
                new_state_dict[new_name] = tensor
        # Shared embeddings: encoder and decoder use the same embedding
        if "encoder.embed_tokens.weight" not in new_state_dict:
            shared = new_state_dict.get("shared.weight")
            if shared is not None:
                new_state_dict["encoder.embed_tokens.weight"] = shared
                new_state_dict["decoder.embed_tokens.weight"] = shared
        # Tied lm_head
        if "decoder.lm_head.weight" not in new_state_dict:
            embed = new_state_dict.get("encoder.embed_tokens.weight")
            if embed is not None:
                new_state_dict["decoder.lm_head.weight"] = embed
        return new_state_dict


# ---------------------------------------------------------------------------
# Weight name mapping
# ---------------------------------------------------------------------------

_T5_LAYER_RENAMES = {
    # Self-attention
    "layer.0.SelfAttention.q.": "self_attn.q_proj.",
    "layer.0.SelfAttention.k.": "self_attn.k_proj.",
    "layer.0.SelfAttention.v.": "self_attn.v_proj.",
    "layer.0.SelfAttention.o.": "self_attn.o_proj.",
    "layer.0.SelfAttention.relative_attention_bias.": "self_attn.relative_attention_bias.",
    "layer.0.layer_norm.": "self_attn_norm.",
    # Cross-attention (decoder only)
    "layer.1.EncDecAttention.q.": "cross_attn.q_proj.",
    "layer.1.EncDecAttention.k.": "cross_attn.k_proj.",
    "layer.1.EncDecAttention.v.": "cross_attn.v_proj.",
    "layer.1.EncDecAttention.o.": "cross_attn.o_proj.",
    "layer.1.layer_norm.": "cross_attn_norm.",
    # FFN (layer.1 for encoder, layer.2 for decoder)
    "layer.1.DenseReluDense.wi.": "ffn.wi.",
    "layer.1.DenseReluDense.wo.": "ffn.wo.",
    "layer.2.DenseReluDense.wi.": "ffn.wi.",
    "layer.2.DenseReluDense.wo.": "ffn.wo.",
}

# FFN layer norm is layer.2 for encoder, layer.3 for decoder
_T5_FFN_NORM_RENAMES = {
    "layer.2.layer_norm.": "ffn_norm.",
    "layer.3.layer_norm.": "ffn_norm.",
}


def _rename_t5_weight(name: str) -> str | None:
    """Rename a HF T5 weight to our naming convention."""
    # Keep shared embedding as-is for now (handled by preprocess_weights)
    if name == "shared.weight":
        return "shared.weight"
    if name == "lm_head.weight":
        return "decoder.lm_head.weight"

    # encoder.block.{i}.layer.X.{...} or decoder.block.{i}.layer.X.{...}
    for prefix in ("encoder.", "decoder."):
        if not name.startswith(prefix):
            continue

        rest = name[len(prefix) :]

        # Final layer norm
        if rest.startswith("final_layer_norm."):
            return name  # Already correct naming

        # Block weights
        if rest.startswith("block."):
            parts = rest.split(".", 2)  # block, idx, remainder
            if len(parts) < 3:
                return None
            block_idx = parts[1]
            remainder = parts[2]

            # Try layer renames
            for old, new in _T5_LAYER_RENAMES.items():
                if remainder.startswith(old):
                    suffix = remainder[len(old) :]
                    return f"{prefix}block.{block_idx}.{new}{suffix}"

            # Try FFN norm renames
            for old, new in _T5_FFN_NORM_RENAMES.items():
                if remainder.startswith(old):
                    suffix = remainder[len(old) :]
                    return f"{prefix}block.{block_idx}.{new}{suffix}"

    return None
