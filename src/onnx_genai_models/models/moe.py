# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Attention,
    Embedding,
    LayerNorm,
    Linear,
    MoELayer,
    SparseMixerGate,
    create_attention_bias,
    initialize_rope,
)
from onnx_genai_models.models.base import CausalLMModel


class MoEDecoderLayer(nn.Module):
    """Decoder layer with MoE replacing the standard MLP."""

    def __init__(self, config: ArchitectureConfig, gate: nn.Module | None = None):
        super().__init__()
        self.self_attn = Attention(config)
        self.block_sparse_moe = MoELayer(config, gate=gate)
        self.input_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        attention_bias,
        position_embeddings: tuple,
        past_key_value: tuple | None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)

        attn_output, present_key_value = self.self_attn(
            op,
            hidden_states=hidden_states,
            attention_bias=attention_bias,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
        )
        hidden_states = op.Add(residual, attn_output)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.block_sparse_moe(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_key_value


class MoETextModel(nn.Module):
    """Text model using MoE decoder layers instead of standard MLP layers."""

    def __init__(
        self,
        config: ArchitectureConfig,
        gate_factory: type[nn.Module] | None = None,
    ):
        super().__init__()
        self._dtype = config.dtype
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )

        def _make_gate():
            if gate_factory is None:
                return None
            return gate_factory(
                config.hidden_size, config.num_local_experts, config.num_experts_per_tok
            )

        self.layers = nn.ModuleList(
            [
                MoEDecoderLayer(config, gate=_make_gate())
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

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
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class Phi3MoECausalLMModel(CausalLMModel):
    """Phi-3 Mixture of Experts model.

    Uses MoE decoder layers with sparse expert routing. Each layer replaces
    the standard MLP with a MoELayer containing num_local_experts expert MLPs.
    """

    category: str = "Mixture of Experts"

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = MoETextModel(config, gate_factory=SparseMixerGate)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=True)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = _rename_moe_expert_weights(state_dict)
        return super().preprocess_weights(state_dict)


class GPTOSSCausalLMModel(CausalLMModel):
    """GPTOSS Mixture of Experts model with sink attention and local attention patterns.

    Features sink attention, local attention patterns, and MoE with
    mscale-applied RoPE.
    """

    category: str = "Mixture of Experts"

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = MoETextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = _rename_moe_expert_weights(state_dict)
        return super().preprocess_weights(state_dict)


class MoECausalLMModel(CausalLMModel):
    """Generic Mixture of Experts causal language model.

    Compatible with Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, GraniteMoE, and
    other standard MoE architectures using top-k sparse routing.
    """

    category: str = "Mixture of Experts"

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = MoETextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = _rename_moe_expert_weights(state_dict)
        return super().preprocess_weights(state_dict)


def _rename_moe_expert_weights(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rename HuggingFace MoE expert weights to match our naming convention.

    HF uses ``w1/w2/w3`` for expert MLPs while our model uses
    ``gate_proj/down_proj/up_proj``.

    Mapping:
        - ``w1`` → ``gate_proj`` (gated projection with activation)
        - ``w2`` → ``down_proj`` (output projection)
        - ``w3`` → ``up_proj`` (second input projection)
    """
    rename_map = {".w1.": ".gate_proj.", ".w2.": ".down_proj.", ".w3.": ".up_proj."}
    renamed: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        new_name = name
        for old, new in rename_map.items():
            if old in name:
                new_name = name.replace(old, new)
                break
        renamed[new_name] = tensor
    return renamed
