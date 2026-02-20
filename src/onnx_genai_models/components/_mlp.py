from __future__ import annotations

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._activations import get_activation
from onnx_genai_models.components._common import Linear


class MLP(Module):
    """Feed-forward network with gated linear units (GLU-style)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.gate_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=config.mlp_bias
        )
        self.up_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=config.mlp_bias
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=config.mlp_bias
        )
        self.act_fn = get_activation(config.hidden_act)

    def forward(self, op: OpBuilder, x):
        gate = self.act_fn(op, self.gate_proj(op, x))
        up = self.up_proj(op, x)
        return self.down_proj(op, op.Mul(gate, up))
