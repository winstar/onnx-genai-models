# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""BERT encoder-only model."""

from __future__ import annotations

import re

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    BertEmbeddings,
    EncoderLayer,
    Linear,
)


class BertModel(nn.Module):
    """BERT encoder-only model for feature extraction.

    Supports BERT, RoBERTa, and similar encoder architectures.
    Output is the last hidden state (no pooler head).
    """

    default_task = "feature-extraction"
    category = "encoder"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.embeddings = BertEmbeddings(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=getattr(config, "type_vocab_size", 2),
            layer_norm_eps=config.rms_norm_eps,
            pad_token_id=config.pad_token_id or 0,
        )
        self.encoder = _BertEncoder(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        token_type_ids,
    ):
        hidden_states = self.embeddings(op, input_ids, token_type_ids)
        hidden_states = self.encoder(op, hidden_states, attention_mask)
        return hidden_states

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Rename HF BERT weight names to match our parameter names."""
        new_state_dict = {}
        for name, tensor in state_dict.items():
            new_name = _rename_bert_weight(name)
            if new_name is not None:
                new_state_dict[new_name] = tensor
        return new_state_dict


class _BertEncoder(nn.Module):
    """BERT encoder: stack of post-norm encoder layers."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.layer = nn.ModuleList(
            [
                EncoderLayer(
                    hidden_size=config.hidden_size,
                    num_attention_heads=config.num_attention_heads,
                    intermediate_size=config.intermediate_size,
                    hidden_act=config.hidden_act,
                    layer_norm_eps=config.rms_norm_eps,
                    bias=True,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )

    def forward(self, op: builder.OpBuilder, hidden_states, attention_mask):
        for layer in self.layer:
            hidden_states = layer(op, hidden_states, attention_mask)
        return hidden_states


# Weight name mapping: HF BERT → our naming convention
_BERT_WEIGHT_RENAMES = {
    "embeddings.LayerNorm": "embeddings.layernorm",
    "attention.self.query": "self_attn.q_proj",
    "attention.self.key": "self_attn.k_proj",
    "attention.self.value": "self_attn.v_proj",
    "attention.output.dense": "self_attn.o_proj",
    "attention.output.LayerNorm": "post_attention_layernorm",
    "intermediate.dense": "mlp.up_proj",
    "output.dense": "mlp.down_proj",
    "output.LayerNorm": "post_mlp_layernorm",
}

# Pattern to match encoder layer weights
_LAYER_PATTERN = re.compile(r"^encoder\.layer\.(\d+)\.(.+)$")

# Old BERT checkpoints use gamma/beta instead of weight/bias
_PARAM_RENAMES = {"gamma": "weight", "beta": "bias"}


def _rename_bert_weight(name: str) -> str | None:
    """Rename a single HF BERT weight to our convention.

    Returns None for weights we don't need (pooler, cls heads, etc.).
    """
    # Strip "bert." or "roberta." prefix if present
    if name.startswith("bert."):
        name = name[5:]
    elif name.startswith("roberta."):
        name = name[8:]

    # Skip pooler and classification heads
    if name.startswith(("pooler.", "cls.")):
        return None

    # Rename gamma/beta to weight/bias
    parts = name.rsplit(".", 1)
    if len(parts) == 2 and parts[1] in _PARAM_RENAMES:
        name = f"{parts[0]}.{_PARAM_RENAMES[parts[1]]}"

    # Handle encoder layer weights
    m = _LAYER_PATTERN.match(name)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        for old, new in _BERT_WEIGHT_RENAMES.items():
            if suffix.startswith(old):
                remainder = suffix[len(old) :]
                return f"encoder.layer.{layer_idx}.{new}{remainder}"
        return None

    # Handle embedding weights
    for old, new in _BERT_WEIGHT_RENAMES.items():
        if name.startswith(old):
            remainder = name[len(old) :]
            return f"{new}{remainder}"

    # Pass through unchanged (embeddings.word_embeddings, etc.)
    return name
