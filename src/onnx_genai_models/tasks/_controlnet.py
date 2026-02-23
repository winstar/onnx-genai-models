# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""ControlNet task: produces residuals for UNet conditioning."""

from __future__ import annotations

from onnxscript import ir
from onnxscript._internal.builder import GraphBuilder

from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.models.controlnet import ControlNetConfig


class ControlNetTask:
    """Build ONNX graph for ControlNet residual generation."""

    name = "controlnet"

    def build(
        self,
        module,
        config: ControlNetConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        sample = ir.Value(
            name="sample",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(("batch", config.in_channels, "height", "width")),
        )
        timestep = ir.Value(
            name="timestep",
            type=ir.TensorType(ir.DataType.INT64),
            shape=ir.Shape(("batch",)),
        )
        encoder_hidden_states = ir.Value(
            name="encoder_hidden_states",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(("batch", "sequence_length", config.cross_attention_dim)),
        )
        controlnet_cond = ir.Value(
            name="controlnet_cond",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(
                ("batch", config.conditioning_channels, "cond_height", "cond_width")
            ),
        )

        graph = ir.Graph(
            [sample, timestep, encoder_hidden_states, controlnet_cond],
            [],
            nodes=[],
            name="main_graph",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        down_outputs, mid_output = module(
            op,
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=controlnet_cond,
        )

        # Register outputs
        for i, out in enumerate(down_outputs):
            out.name = f"down_block_res_{i}"
            graph.outputs.append(out)
        mid_output.name = "mid_block_res"
        graph.outputs.append(mid_output)

        model = ir.Model(graph, ir_version=9)
        return ModelPackage({"model": model})
