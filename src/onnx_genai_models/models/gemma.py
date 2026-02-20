from __future__ import annotations

import copy

import numpy as np

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._common import (
    Embedding,
    Linear,
    create_attention_bias,
)
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.components._rms_norm import RMSNorm, apply_rms_norm
from onnx_genai_models.components._rotary_embedding import initialize_rope
from onnx_genai_models.models.base import CausalLMModel


class GemmaRMSNorm(RMSNorm):
    """Gemma RMS normalization with +1 offset on weights."""

    def forward(self, op: OpBuilder, hidden_states):
        weight_plus_one = op.Add(self.weight, 1.0)
        return apply_rms_norm(
            op, hidden_states, weight_plus_one, self.eps_param
        )


class GemmaScaledWordEmbedding(Embedding):
    """Embedding with scaling by sqrt(hidden_size)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int,
        embed_scale: float = 1.0,
    ):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.embed_scale = embed_scale

    def forward(self, op: OpBuilder, input_ids):
        embeddings = super().forward(op, input_ids)
        return op.Mul(embeddings, self.embed_scale)


class GemmaDecoderLayer(Module):
    """Standard Gemma decoder layer (same as base but with GemmaRMSNorm)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.self_attn = Attention(config, rms_norm_class=GemmaRMSNorm)
        self.mlp = MLP(config)
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        op: OpBuilder,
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
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_key_value


class GemmaTextModel(Module):
    """Gemma text model with embedding scaling and +1 norm offset."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        embed_scale = float(np.round(np.sqrt(config.hidden_size), decimals=2))
        self.embed_tokens = GemmaScaledWordEmbedding(
            config.vocab_size,
            config.hidden_size,
            config.pad_token_id,
            embed_scale=embed_scale,
        )
        self.layers = [
            GemmaDecoderLayer(config)
            for _ in range(config.num_hidden_layers)
        ]
        for i, layer in enumerate(self.layers):
            setattr(self, f"layers.{i}", layer)
        self.norm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.rotary_emb = initialize_rope(config)

    def forward(
        self,
        op: OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)
        attention_bias = create_attention_bias(
            op, input_ids=input_ids, attention_mask=attention_mask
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


class GemmaCausalLMModel(CausalLMModel):
    """Gemma causal language model."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        self.model = GemmaTextModel(config)


class Gemma2DecoderLayer(Module):
    """Gemma2 decoder layer with extra pre/post feedforward layer norms."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.self_attn = Attention(config, rms_norm_class=GemmaRMSNorm)
        self.mlp = MLP(config)
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        op: OpBuilder,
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
        hidden_states = self.post_attention_layernorm(op, attn_output)
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = self.post_feedforward_layernorm(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_key_value


class Gemma2TextModel(Module):
    """Gemma2 text model with alternating local/global attention."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        embed_scale = float(np.round(np.sqrt(config.hidden_size), decimals=2))
        self.embed_tokens = GemmaScaledWordEmbedding(
            config.vocab_size,
            config.hidden_size,
            config.pad_token_id,
            embed_scale=embed_scale,
        )
        self.layers = [
            Gemma2DecoderLayer(config)
            for _ in range(config.num_hidden_layers)
        ]
        for i, layer in enumerate(self.layers):
            setattr(self, f"layers.{i}", layer)
        self.sliding_window = config.sliding_window
        self.norm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.rotary_emb = initialize_rope(config)

    def _is_local(self, layer_id: int) -> bool:
        """Gemma2 uses alternating attention: even=global, odd=local."""
        return layer_id % 2 == 1

    def forward(
        self,
        op: OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

        full_attn_bias = create_attention_bias(
            op, input_ids=input_ids, attention_mask=attention_mask
        )
        sliding_attn_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            sliding_window=self.sliding_window,
        )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for i, (layer, past_kv) in enumerate(zip(self.layers, past_kvs)):
            attn_bias = (
                sliding_attn_bias if self._is_local(i) else full_attn_bias
            )
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attn_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class Gemma2CausalLMModel(CausalLMModel):
    """Gemma2 causal language model with alternating local/global attention."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        self.model = Gemma2TextModel(config)
