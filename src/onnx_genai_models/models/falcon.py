# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Falcon and Bloom CausalLM models with ALiBi positional bias.

ALiBi (Attention with Linear Biases) adds a linear distance-based bias to
attention scores instead of using positional embeddings:
    attention_score[i,j] += -slope * |i - j|

Each attention head gets a different slope, geometrically spaced.

HF weight naming:
- Falcon: transformer.h.N.self_attention.{query_key_value,dense}.weight
- Bloom: transformer.h.N.self_attention.{query_key_value,dense}.weight
"""

from __future__ import annotations

import math

import numpy as np
import torch
from onnxscript import nn

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._common import Embedding, LayerNorm, Linear


class _ALiBiAttention(nn.Module):
    """Self-attention with ALiBi positional bias."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bias: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = Linear(hidden_size, num_heads * head_dim, bias=bias)
        self.k_proj = Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.v_proj = Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.o_proj = Linear(hidden_size, hidden_size, bias=bias)

    def forward(self, op, hidden_states, attention_bias, past_key_value=None):
        q = self.q_proj(op, hidden_states)
        k = self.k_proj(op, hidden_states)
        v = self.v_proj(op, hidden_states)

        outputs = [None]
        if past_key_value is not None:
            past_key, past_value = past_key_value
            outputs = op.Attention(
                q,
                k,
                v,
                attention_bias,
                past_key,
                past_value,
                q_num_heads=self.num_heads,
                kv_num_heads=self.num_kv_heads,
                scale=float(self.head_dim**-0.5),
                is_causal=0,  # ALiBi provides its own causal bias
                _outputs=3,
            )
        else:
            outputs = op.Attention(
                q,
                k,
                v,
                attention_bias,
                q_num_heads=self.num_heads,
                kv_num_heads=self.num_kv_heads,
                scale=float(self.head_dim**-0.5),
                is_causal=0,
                _outputs=3,
            )

        attn_out, present_key, present_value = outputs[0], outputs[1], outputs[2]
        attn_out = self.o_proj(op, attn_out)
        return attn_out, present_key, present_value


class _ALiBiDecoderLayer(nn.Module):
    """Decoder layer with ALiBi attention."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.input_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _ALiBiAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            bias=config.attn_qkv_bias,
        )
        self.post_attention_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _MLP(config)

    def forward(self, op, hidden_states, attention_bias, past_key_value=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)
        attn_out, present_key, present_value = self.self_attn(
            op,
            hidden_states,
            attention_bias,
            past_key_value,
        )
        hidden_states = op.Add(residual, attn_out)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_key, present_value


class _MLP(nn.Module):
    """Feed-forward network for Falcon/Bloom."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.gate_proj = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, op, hidden_states):
        gate = op.Sigmoid(self.gate_proj(op, hidden_states))
        up = self.up_proj(op, hidden_states)
        hidden_states = op.Mul(gate, up)
        return self.down_proj(op, hidden_states)


def _create_alibi_bias(op, num_heads: int, seq_len, total_len):
    """Create ALiBi attention bias tensor.

    Returns attention bias of shape [1, num_heads, seq_len, total_len]
    where bias[0, h, i, j] = -slope_h * |position_i - position_j|.
    Slopes are geometrically spaced: 2^(-8/num_heads * (h+1)).
    """
    # Compute slopes
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    base = 2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3)))
    slopes = []
    for i in range(1, closest_power_of_2 + 1):
        slopes.append(base**i)
    if closest_power_of_2 != num_heads:
        extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3)))
        num_remaining = min(closest_power_of_2, num_heads - closest_power_of_2)
        for i in range(1, 2 * num_remaining + 1, 2):
            slopes.append(extra_base**i)

    slopes_np = np.array(slopes[:num_heads], dtype=np.float32)
    slopes_const = op.Constant(value_floats=slopes_np.tolist())  # [num_heads]

    # Position indices: query positions [0..seq_len-1], kv positions [0..total_len-1]
    # Distance: q_pos - kv_pos (negative for past positions = causal)
    # For causal: use q_pos - kv_pos, mask future with -inf

    # Create bias as: -slope * abs(q_idx - kv_idx), then mask future
    q_indices = op.Cast(
        op.Range(
            op.Constant(value_int=0),
            op.Squeeze(seq_len, [0]),
            op.Constant(value_int=1),
        ),
        to=1,
    )  # [seq_len]

    kv_indices = op.Cast(
        op.Range(
            op.Constant(value_int=0),
            op.Squeeze(total_len, [0]),
            op.Constant(value_int=1),
        ),
        to=1,
    )  # [total_len]

    # Distance: [seq_len, 1] - [1, total_len] → [seq_len, total_len]
    q_expanded = op.Unsqueeze(q_indices, [1])
    kv_expanded = op.Unsqueeze(kv_indices, [0])

    # For autoregressive: offset q_indices by (total_len - seq_len)
    offset = op.Sub(op.Squeeze(total_len, [0]), op.Squeeze(seq_len, [0]))
    offset_f = op.Cast(offset, to=1)
    q_with_offset = op.Add(q_expanded, op.Unsqueeze(offset_f, [0, 1]))
    distance = op.Sub(q_with_offset, kv_expanded)  # [seq_len, total_len]

    # ALiBi: -slope * distance (positive distance = past = negative bias)
    neg_distance = op.Neg(op.Abs(distance))  # [seq_len, total_len]

    # Broadcast: slopes [num_heads] → [1, num_heads, 1, 1]
    slopes_4d = op.Unsqueeze(slopes_const, [0, 2, 3])
    bias_2d = op.Unsqueeze(neg_distance, [0, 1])  # [1, 1, seq_len, total_len]
    alibi = op.Mul(slopes_4d, bias_2d)  # [1, num_heads, seq_len, total_len]

    # Causal mask: mask future positions with large negative value
    causal_mask = op.Where(
        op.GreaterOrEqual(q_with_offset, kv_expanded),
        op.Constant(value_float=0.0),
        op.Constant(value_float=-10000.0),
    )  # [seq_len, total_len]
    causal_4d = op.Unsqueeze(causal_mask, [0, 1])  # [1, 1, seq_len, total_len]
    return op.Add(alibi, causal_4d)


class FalconCausalLMModel(nn.Module):
    """Falcon/Bloom CausalLM with ALiBi positional bias.

    Uses ALiBi attention bias instead of RoPE/absolute positional embeddings.
    """

    default_task: str = "text-generation"
    category: str = "Text Generation"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = _ALiBiTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids,
            attention_mask,
            position_ids,
            past_key_values,
        )
        logits = self.lm_head(op, hidden_states)
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map HF Falcon/Bloom weight names to our names.

        Falcon uses: transformer.h.N.self_attention.query_key_value.weight (fused QKV)
        We need to split into q_proj, k_proj, v_proj.
        """
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key
            # Strip transformer. prefix
            if new_key.startswith("transformer."):
                new_key = new_key[len("transformer.") :]
            # Map word_embeddings → model.embed_tokens
            new_key = new_key.replace("word_embeddings.", "model.embed_tokens.")
            # Map h. → model.layers.
            new_key = new_key.replace("h.", "model.layers.")
            # Map self_attention.dense → self_attn.o_proj
            new_key = new_key.replace("self_attention.dense.", "self_attn.o_proj.")
            # Map ln_attn → input_layernorm, ln_mlp → post_attention_layernorm
            new_key = new_key.replace(".ln_attn.", ".input_layernorm.")
            new_key = new_key.replace(".ln_mlp.", ".post_attention_layernorm.")
            new_key = new_key.replace(".input_layernorm.", ".input_layernorm.")
            # Map dense_h_to_4h → gate_proj/up_proj, dense_4h_to_h → down_proj
            new_key = new_key.replace("mlp.dense_h_to_4h.", "mlp.gate_proj.")
            new_key = new_key.replace("mlp.dense_4h_to_h.", "mlp.down_proj.")
            # Map ln_f → model.norm
            new_key = new_key.replace("ln_f.", "model.norm.")
            # Handle fused QKV
            if "query_key_value" in key:
                q, k, v = self._split_qkv(value, self.config)
                base = new_key.replace("self_attention.query_key_value.", "self_attn.")
                new_state_dict[base.replace("self_attn.", "self_attn.q_proj.")] = q
                new_state_dict[base.replace("self_attn.", "self_attn.k_proj.")] = k
                new_state_dict[base.replace("self_attn.", "self_attn.v_proj.")] = v
                continue
            new_state_dict[new_key] = value

        # Handle weight tying
        if self.config.tie_word_embeddings:
            embed_key = "model.embed_tokens.weight"
            head_key = "lm_head.weight"
            if head_key not in new_state_dict and embed_key in new_state_dict:
                new_state_dict[head_key] = new_state_dict[embed_key]

        return new_state_dict

    @staticmethod
    def _split_qkv(qkv_weight: torch.Tensor, config: ArchitectureConfig):
        """Split fused QKV weight into separate Q, K, V."""
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        q_size = num_heads * head_dim
        k_size = num_kv_heads * head_dim
        v_size = num_kv_heads * head_dim

        if qkv_weight.dim() == 2:
            q, k, v = qkv_weight.split([q_size, k_size, v_size], dim=0)
        else:
            q, k, v = qkv_weight.split([q_size, k_size, v_size], dim=0)
        return q, k, v


class _ALiBiTextModel(nn.Module):
    """Text model with ALiBi layers."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList()
        for _ in range(config.num_hidden_layers):
            self.layers.append(_ALiBiDecoderLayer(config))
        self.norm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._num_heads = config.num_attention_heads

    def forward(self, op, input_ids, attention_mask, position_ids, past_key_values=None):
        hidden_states = self.embed_tokens(op, input_ids)

        seq_len = op.Shape(input_ids, start=1, end=2)
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = op.Shape(past_key_values[0][0], start=2, end=3)
            total_len = op.Add(seq_len, past_len)
        else:
            total_len = seq_len

        alibi_bias = _create_alibi_bias(op, self._num_heads, seq_len, total_len)

        present_key_values = []
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values else None
            hidden_states, present_key, present_value = layer(
                op,
                hidden_states,
                alibi_bias,
                past_kv,
            )
            present_key_values.append((present_key, present_value))

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values
