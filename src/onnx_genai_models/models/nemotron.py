from __future__ import annotations

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.components._rms_norm import RMSNorm
from onnx_genai_models.models.base import CausalLMModel


class NemotronMLP(Module):
    """Nemotron MLP: up_proj → activation → down_proj (no gating)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        from onnx_genai_models.components._activations import get_activation

        self.up_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=config.mlp_bias
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=config.mlp_bias
        )
        self.act_fn = get_activation(config.hidden_act)

    def forward(self, op: OpBuilder, x):
        x = self.up_proj(op, x)
        x = self.act_fn(op, x)
        return self.down_proj(op, x)


class NemotronCausalLMModel(CausalLMModel):
    """Nemotron model with non-simple LayerNorm and custom MLP order.

    Nemotron uses full LayerNorm (not simplified RMS) with +1 offset,
    and a simpler MLP path: up → activation → down (no gating).
    """
