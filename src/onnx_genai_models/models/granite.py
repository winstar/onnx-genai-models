from __future__ import annotations

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.components._rms_norm import RMSNorm
from onnx_genai_models.models.base import CausalLMModel


class GraniteDecoderLayer(Module):
    """Granite decoder layer with residual scaling multipliers."""

    def __init__(self, config: ArchitectureConfig, residual_scale: float):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.residual_scale = residual_scale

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
        # Apply residual scaling
        scaled_residual = op.Mul(residual, self.residual_scale)
        hidden_states = op.Add(scaled_residual, attn_output)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        scaled_residual = op.Mul(residual, self.residual_scale)
        hidden_states = op.Add(scaled_residual, hidden_states)

        return hidden_states, present_key_value


class GraniteCausalLMModel(CausalLMModel):
    """Granite model with embedding/attention/logits/residual scaling multipliers.

    Granite uses scaling factors on embeddings, attention, logits, and residual
    connections. These are configured via the HF config:
    - embedding_multiplier
    - attention_multiplier
    - logits_scaling
    - residual_multiplier
    """

    def preprocess_weights(
        self, state_dict: dict[str, object]
    ) -> dict[str, object]:
        return super().preprocess_weights(state_dict)
