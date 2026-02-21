# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import Linear, get_activation
from onnx_genai_models.models.base import CausalLMModel


class NemotronMLP(nn.Module):
    """Nemotron MLP: up_proj → activation → down_proj (no gating)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()

        self.up_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=config.mlp_bias
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=config.mlp_bias
        )
        self.act_fn = get_activation(config.hidden_act)

    def forward(self, op: builder.OpBuilder, x):
        x = self.up_proj(op, x)
        x = self.act_fn(op, x)
        return self.down_proj(op, x)


class NemotronCausalLMModel(CausalLMModel):
    """Nemotron model with non-simple LayerNorm and custom MLP order.

    Nemotron uses full LayerNorm (not simplified RMS) with +1 offset,
    and a simpler MLP path: up → activation → down (no gating).
    """
