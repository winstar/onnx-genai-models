# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Embedding,
    Linear,
    PostNormDecoderLayer,
    RMSNorm,
    create_attention_bias,
    initialize_rope,
)
from onnx_genai_models.models.base import CausalLMModel


class OLMoCausalLMModel(CausalLMModel):
    """OLMo model with weight initialization preprocessing.

    OLMo models may have missing LayerNorm weights/biases that need to
    be initialized to ones/zeros respectively.
    """

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = super().preprocess_weights(state_dict)

        # Initialize missing layernorm weights to ones and biases to zeros
        for name, param in self.named_parameters():
            if name not in state_dict:
                if "layernorm" in name or "norm" in name:
                    if "weight" in name:
                        state_dict[name] = torch.ones(list(param.shape), dtype=torch.float32)
                    elif "bias" in name:
                        state_dict[name] = torch.zeros(list(param.shape), dtype=torch.float32)
        return state_dict


class _PostNormTextModel(nn.Module):
    """Text model with post-norm decoder layers (OLMo-2/OLMo-3 style)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [PostNormDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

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
        position_embeddings = self.rotary_emb(op, position_ids)

        attention_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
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


class OLMo2CausalLMModel(CausalLMModel):
    """OLMo-2/OLMo-3 model with post-norm decoder layers and QK normalization."""

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = _PostNormTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)
