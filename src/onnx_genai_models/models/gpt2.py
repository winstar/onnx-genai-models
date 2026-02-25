# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""GPT-2 model with absolute positional embeddings and pre-norm LayerNorm."""

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Embedding,
    LayerNorm,
    Linear,
    create_attention_bias,
)
from onnx_genai_models.components._activations import ACT2FN
from onnx_genai_models.models.base import CausalLMModel


class GPT2CausalLMModel(CausalLMModel):
    """GPT-2 causal language model.

    Differences from Llama-style:
    - Pre-norm with LayerNorm (not RMSNorm)
    - Absolute positional embeddings (not RoPE)
    - Combined QKV projection in HF weights (split during preprocess)
    - Conv1D weights are transposed vs Linear
    - Tied word embeddings (lm_head = wte)
    """

    default_task = "text-generation"
    category = "causal-lm"

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = _GPT2TextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        new_state_dict = {}
        for name, tensor in state_dict.items():
            entries = _rename_gpt2_weight(name, tensor, self.config)
            if entries is not None:
                new_state_dict.update(entries)
        # Tied embeddings: lm_head uses the same weights as wte
        if (
            "lm_head.weight" not in new_state_dict
            and "model.embed_tokens.weight" in new_state_dict
        ):
            new_state_dict["lm_head.weight"] = new_state_dict["model.embed_tokens.weight"]
        return new_state_dict


class _GPT2TextModel(nn.Module):
    """GPT-2 text backbone with absolute positional embeddings."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self._dtype = config.dtype
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.embed_positions = Embedding(config.max_position_embeddings, config.hidden_size)
        self.layers = nn.ModuleList(
            [_GPT2DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
        inputs_embeds=None,
    ):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(op, input_ids)

        position_embeds = self.embed_positions(op, position_ids)
        hidden_states = op.Add(hidden_states, position_embeds)

        attention_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            dtype=self._dtype,
        )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class _GPT2DecoderLayer(nn.Module):
    """GPT-2 pre-norm decoder layer with LayerNorm.

    Structure: norm → attn → residual → norm → mlp → residual
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.input_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _GPT2Attention(config)
        self.post_attention_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _GPT2MLP(config)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        attention_bias,
        past_key_value=None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)
        hidden_states, present_kv = self.self_attn(
            op, hidden_states, attention_bias, past_key_value
        )
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_kv


class _GPT2Attention(nn.Module):
    """GPT-2 multi-head attention with KV cache (no RoPE)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        self.q_proj = Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = Linear(self.hidden_size, self.hidden_size, bias=True)
        self.o_proj = Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(
        self, op: builder.OpBuilder, hidden_states, attention_bias, past_key_value=None
    ):
        query_states = self.q_proj(op, hidden_states)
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
            q_num_heads=self.num_attention_heads,
            kv_num_heads=self.num_attention_heads,
            scale=float(self.head_dim**-0.5),
            is_causal=1,
            _outputs=3,
        )

        output = self.o_proj(op, attn_output)
        return output, (present_key, present_value)


class _GPT2MLP(nn.Module):
    """GPT-2 MLP: Linear → act → Linear (not SwiGLU)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        intermediate_size = config.intermediate_size
        self.up_proj = Linear(config.hidden_size, intermediate_size, bias=True)
        self.down_proj = Linear(intermediate_size, config.hidden_size, bias=True)
        self._act_fn = ACT2FN[config.hidden_act]

    def forward(self, op: builder.OpBuilder, hidden_states):
        hidden_states = self.up_proj(op, hidden_states)
        hidden_states = self._act_fn(op, hidden_states)
        return self.down_proj(op, hidden_states)


def _rename_gpt2_weight(
    name: str,
    tensor: torch.Tensor,
    config: ArchitectureConfig,
) -> dict[str, torch.Tensor] | None:
    """Rename and transform a single GPT-2 weight.

    Handles:
    - transformer. prefix stripping
    - Conv1D weight transposition
    - Combined QKV (c_attn) splitting into separate Q/K/V
    - Name mapping to our conventions

    Returns a dict of {new_name: tensor} or None if not needed.
    """
    # Strip transformer. prefix
    if name.startswith("transformer."):
        name = name[len("transformer.") :]

    # Embedding: wte -> model.embed_tokens
    if name == "wte.weight":
        return {"model.embed_tokens.weight": tensor}

    # Position embedding: wpe -> model.embed_positions
    if name == "wpe.weight":
        return {"model.embed_positions.weight": tensor}

    # Final LayerNorm: ln_f -> model.norm
    if name == "ln_f.weight":
        return {"model.norm.weight": tensor}
    if name == "ln_f.bias":
        return {"model.norm.bias": tensor}

    # LM head (tied)
    if name == "lm_head.weight":
        return {"lm_head.weight": tensor}

    # Layer weights: h.{i}.{...}
    if not name.startswith("h."):
        return None

    parts = name.split(".", 2)  # h, layer_idx, rest
    if len(parts) < 3:
        return None
    layer_idx = parts[1]
    rest = parts[2]
    prefix = f"model.layers.{layer_idx}"

    # LayerNorm
    if rest == "ln_1.weight":
        return {f"{prefix}.input_layernorm.weight": tensor}
    if rest == "ln_1.bias":
        return {f"{prefix}.input_layernorm.bias": tensor}
    if rest == "ln_2.weight":
        return {f"{prefix}.post_attention_layernorm.weight": tensor}
    if rest == "ln_2.bias":
        return {f"{prefix}.post_attention_layernorm.bias": tensor}

    # Combined QKV: c_attn.weight [in, 3*out] -> transpose and split
    hidden = config.hidden_size
    if rest == "attn.c_attn.weight":
        # Conv1D: [in_features, out_features] -> transpose to [out, in]
        tensor = tensor.t()  # [3*hidden, hidden]
        q, k, v = tensor.split(hidden, dim=0)
        return {
            f"{prefix}.self_attn.q_proj.weight": q,
            f"{prefix}.self_attn.k_proj.weight": k,
            f"{prefix}.self_attn.v_proj.weight": v,
        }
    if rest == "attn.c_attn.bias":
        q, k, v = tensor.split(hidden, dim=0)
        return {
            f"{prefix}.self_attn.q_proj.bias": q,
            f"{prefix}.self_attn.k_proj.bias": k,
            f"{prefix}.self_attn.v_proj.bias": v,
        }

    # Output projection: c_proj -> o_proj (transpose Conv1D weight)
    if rest == "attn.c_proj.weight":
        return {f"{prefix}.self_attn.o_proj.weight": tensor.t()}
    if rest == "attn.c_proj.bias":
        return {f"{prefix}.self_attn.o_proj.bias": tensor}

    # MLP: c_fc -> up_proj, c_proj -> down_proj (transpose Conv1D weights)
    if rest == "mlp.c_fc.weight":
        return {f"{prefix}.mlp.up_proj.weight": tensor.t()}
    if rest == "mlp.c_fc.bias":
        return {f"{prefix}.mlp.up_proj.bias": tensor}
    if rest == "mlp.c_proj.weight":
        return {f"{prefix}.mlp.down_proj.weight": tensor.t()}
    if rest == "mlp.c_proj.bias":
        return {f"{prefix}.mlp.down_proj.bias": tensor}

    return None
