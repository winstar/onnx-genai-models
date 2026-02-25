# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    MLP,
    Attention,
    Embedding,
    Linear,
    RMSNorm,
    create_attention_bias,
    initialize_rope,
)


class GraniteDecoderLayer(nn.Module):
    """Granite decoder layer with residual scaling multipliers.

    Granite applies residual_multiplier to the *output* of self-attention and MLP
    before adding to the residual: hidden = residual + output * residual_multiplier
    """

    def __init__(
        self,
        config: ArchitectureConfig,
        residual_multiplier: float,
        attention_multiplier: float | None,
    ):
        super().__init__()
        self.self_attn = Attention(config, scale=attention_multiplier)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_multiplier = residual_multiplier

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
        # residual + attn_output * residual_multiplier
        scaled_attn = op.Mul(attn_output, self.residual_multiplier)
        hidden_states = op.Add(residual, scaled_attn)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        # residual + mlp_output * residual_multiplier
        scaled_mlp = op.Mul(hidden_states, self.residual_multiplier)
        hidden_states = op.Add(residual, scaled_mlp)

        return hidden_states, present_key_value


class GraniteTextModel(nn.Module):
    """Granite text model with embedding multiplier."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self._dtype = config.dtype
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                GraniteDecoderLayer(
                    config,
                    residual_multiplier=config.residual_multiplier,
                    attention_multiplier=config.attention_multiplier,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)
        self.embedding_multiplier = config.embedding_multiplier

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
        # Apply embedding multiplier
        hidden_states = op.Mul(hidden_states, self.embedding_multiplier)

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


class GraniteCausalLMModel(nn.Module):
    """Granite model with embedding/attention/logits/residual scaling multipliers.

    Granite uses scaling factors on embeddings, attention, logits, and residual
    connections. These are configured via the HF config:
    - embedding_multiplier: scales embeddings after lookup
    - attention_multiplier: replaces 1/sqrt(head_dim) as attention scale
    - logits_scaling: divides final logits
    - residual_multiplier: scales attention/MLP outputs before residual add
    """

    default_task: str = "text-generation"
    category: str = "Text Generation"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = GraniteTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_scaling = config.logits_scaling

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        logits = self.lm_head(op, hidden_states)
        # Apply logits scaling
        logits = op.Div(logits, self.logits_scaling)
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if self.config.tie_word_embeddings:
            if "lm_head.weight" in state_dict:
                state_dict["model.embed_tokens.weight"] = state_dict["lm_head.weight"]
            elif "model.embed_tokens.weight" in state_dict:
                state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
        return state_dict
