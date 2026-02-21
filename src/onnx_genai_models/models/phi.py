# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import torch
from onnxscript import nn

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Embedding,
    Linear,
    RMSNorm,
    initialize_rope,
)
from onnx_genai_models.components._activations import get_activation
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._decoder import DecoderLayer
from onnx_genai_models.components._lora import LoRALinear
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.models.base import TextModel
from onnx_genai_models.models.phi3 import Phi3CausalLMModel


class PhiCausalLMModel(Phi3CausalLMModel):
    """Phi model (original) with FC-style MLP.

    Uses fully-connected MLP style (up + activation + down, no gating)
    instead of the gated projection style. Also uses full LayerNorm
    instead of simplified RMS.
    """


class Phi3VCausalLMModel(Phi3CausalLMModel):
    """Phi3-V vision-language model.

    The text decoder is identical to Phi3 with LongRoPE.
    Vision encoder and projector would be separate components.
    """


def _parse_lora_adapters(
    config: ArchitectureConfig,
) -> list[tuple[str, int, float]]:
    """Extract LoRA adapter specs from the config."""
    adapters = []
    for attr in ("vision_lora", "speech_lora"):
        lora_cfg = getattr(config, attr, None)
        if lora_cfg is None:
            continue
        name = attr.replace("_lora", "")
        rank = lora_cfg["r"]
        alpha = lora_cfg["lora_alpha"]
        scale = alpha / rank
        adapters.append((name, rank, scale))
    return adapters


class _LoRAAttention(Attention):
    """Attention with LoRA adapters on all projections."""

    def __init__(self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.rotary_embedding_dim = (
            0
            if math.isclose(config.partial_rotary_factor, 1.0)
            else int(self.head_dim * config.partial_rotary_factor)
        )

        q_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim

        self.q_proj = LoRALinear(self.hidden_size, q_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters)
        self.k_proj = LoRALinear(self.hidden_size, kv_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters)
        self.v_proj = LoRALinear(self.hidden_size, kv_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters)
        self.o_proj = LoRALinear(q_size, self.hidden_size, bias=config.attn_o_bias, lora_adapters=lora_adapters)

        self.q_norm = None
        self.k_norm = None


class _LoRAMLP(MLP):
    """MLP with LoRA adapters on all projections."""

    def __init__(self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]):
        nn.Module.__init__(self)
        self.gate_proj = LoRALinear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias, lora_adapters=lora_adapters)
        self.up_proj = LoRALinear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias, lora_adapters=lora_adapters)
        self.down_proj = LoRALinear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias, lora_adapters=lora_adapters)
        self.act_fn = get_activation(config.hidden_act)


class _LoRADecoderLayer(DecoderLayer):
    """Decoder layer with LoRA adapters."""

    def __init__(self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]):
        nn.Module.__init__(self)
        self.self_attn = _LoRAAttention(config, lora_adapters)
        self.mlp = _LoRAMLP(config, lora_adapters)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class _LoRATextModel(TextModel):
    """Text model with LoRA-aware decoder layers."""

    def __init__(self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]):
        nn.Module.__init__(self)
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = [
            _LoRADecoderLayer(config, lora_adapters)
            for _ in range(config.num_hidden_layers)
        ]
        for i, layer in enumerate(self.layers):
            setattr(self, f"layers.{i}", layer)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)


class Phi4MMCausalLMModel(Phi3CausalLMModel):
    """Phi4-MM multi-modal model with LoRA adapters.

    LoRA weights are kept as separate parameters in the ONNX model.
    The forward pass computes the LoRA contribution alongside the base linear.
    """

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        lora_adapters = _parse_lora_adapters(config)

        self.model = _LoRATextModel(config, lora_adapters)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Split qkv/gate_up weights including LoRA, then apply parent preprocessing."""
        q_size = self.config.num_attention_heads * self.config.head_dim
        kv_size = self.config.num_key_value_heads * self.config.head_dim
        intermediate_size = self.config.intermediate_size

        # Strip "base_layer." from LoRA-wrapped weight names
        # HF stores e.g. "qkv_proj.base_layer.weight" → we need "qkv_proj.weight"
        for key in list(state_dict.keys()):
            if ".base_layer." in key:
                new_key = key.replace(".base_layer.", ".")
                state_dict[new_key] = state_dict.pop(key)

        for key in list(state_dict.keys()):
            # Split qkv_proj base weight/bias
            if ("qkv_proj.weight" in key or "qkv_proj.bias" in key) and "lora" not in key:
                w = state_dict.pop(key)
                base = key.split("qkv_proj.")[0]
                suffix = key.split("qkv_proj.")[1]
                state_dict[f"{base}q_proj.{suffix}"] = w[:q_size]
                state_dict[f"{base}k_proj.{suffix}"] = w[q_size : q_size + kv_size]
                state_dict[f"{base}v_proj.{suffix}"] = w[q_size + kv_size :]

            # Split qkv_proj LoRA B weights (output dim split)
            elif "qkv_proj.lora_B." in key:
                w = state_dict.pop(key)
                base = key.split("qkv_proj.")[0]
                suffix = key.split("qkv_proj.")[1]
                state_dict[f"{base}q_proj.{suffix}"] = w[:q_size]
                state_dict[f"{base}k_proj.{suffix}"] = w[q_size : q_size + kv_size]
                state_dict[f"{base}v_proj.{suffix}"] = w[q_size + kv_size :]

            # Split qkv_proj LoRA A weights (same A for q/k/v)
            elif "qkv_proj.lora_A." in key:
                w = state_dict.pop(key)
                base = key.split("qkv_proj.")[0]
                suffix = key.split("qkv_proj.")[1]
                state_dict[f"{base}q_proj.{suffix}"] = w
                state_dict[f"{base}k_proj.{suffix}"] = w.clone()
                state_dict[f"{base}v_proj.{suffix}"] = w.clone()

            # Split gate_up_proj base weight/bias
            elif ("gate_up_proj.weight" in key or "gate_up_proj.bias" in key) and "lora" not in key:
                w = state_dict.pop(key)
                base = key.split("gate_up_proj.")[0]
                suffix = key.split("gate_up_proj.")[1]
                state_dict[f"{base}gate_proj.{suffix}"] = w[:intermediate_size]
                state_dict[f"{base}up_proj.{suffix}"] = w[intermediate_size:]

            # Split gate_up_proj LoRA B weights (output dim split)
            elif "gate_up_proj.lora_B." in key:
                w = state_dict.pop(key)
                base = key.split("gate_up_proj.")[0]
                suffix = key.split("gate_up_proj.")[1]
                state_dict[f"{base}gate_proj.{suffix}"] = w[:intermediate_size]
                state_dict[f"{base}up_proj.{suffix}"] = w[intermediate_size:]

            # Split gate_up_proj LoRA A weights (same A for gate/up)
            elif "gate_up_proj.lora_A." in key:
                w = state_dict.pop(key)
                base = key.split("gate_up_proj.")[0]
                suffix = key.split("gate_up_proj.")[1]
                state_dict[f"{base}gate_proj.{suffix}"] = w
                state_dict[f"{base}up_proj.{suffix}"] = w.clone()

        # Weight tying
        if self.config.tie_word_embeddings:
            embed_key = "model.embed_tokens.weight"
            lm_head_key = "lm_head.weight"
            if lm_head_key not in state_dict and embed_key in state_dict:
                state_dict[lm_head_key] = state_dict[embed_key]

        return state_dict


class Phi3SmallCausalLMModel(Phi3CausalLMModel):
    """Phi3-Small model with block-sparse attention.

    Uses block-sparse attention with alternating dense/sparse layers,
    MuP (maximal update parameterization) scaling, and GeGELU activation
    with clamping.
    """

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = super().preprocess_weights(state_dict)
        q_size = self.config.num_attention_heads * self.config.head_dim
        kv_size = self.config.num_key_value_heads * self.config.head_dim
        num_kv_groups = self.config.num_attention_heads // self.config.num_key_value_heads
        group_size = num_kv_groups + 2

        for key in list(state_dict.keys()):
            # Handle combined query_key_value projection
            if "query_key_value.weight" in key:
                weight = state_dict.pop(key)
                wqkv = weight.t().reshape(
                    self.config.hidden_size,
                    self.config.num_key_value_heads,
                    group_size,
                    self.config.head_dim,
                )
                q_weight = (
                    wqkv[:, :, :num_kv_groups, :].reshape(self.config.hidden_size, q_size).t()
                )
                k_weight = wqkv[:, :, [-2], :].reshape(self.config.hidden_size, kv_size).t()
                v_weight = wqkv[:, :, [-1], :].reshape(self.config.hidden_size, kv_size).t()

                prefix = key.replace("query_key_value.weight", "")
                state_dict[f"{prefix}q_proj.weight"] = q_weight
                state_dict[f"{prefix}k_proj.weight"] = k_weight
                state_dict[f"{prefix}v_proj.weight"] = v_weight

            elif "query_key_value.bias" in key:
                bias = state_dict.pop(key)
                bias_grouped = bias.reshape(
                    self.config.num_key_value_heads,
                    group_size,
                    self.config.head_dim,
                )
                q_bias = bias_grouped[:, :num_kv_groups, :].reshape(q_size)
                k_bias = bias_grouped[:, [-2], :].reshape(kv_size)
                v_bias = bias_grouped[:, [-1], :].reshape(kv_size)

                prefix = key.replace("query_key_value.bias", "")
                state_dict[f"{prefix}q_proj.bias"] = q_bias
                state_dict[f"{prefix}k_proj.bias"] = k_bias
                state_dict[f"{prefix}v_proj.bias"] = v_bias

        return state_dict
