# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Adapter task for T2I-Adapter and IP-Adapter models."""

from __future__ import annotations

from onnxscript import ir
from onnxscript._internal.builder import GraphBuilder

from onnx_genai_models._model_package import ModelPackage


class AdapterTask:
    """Build ONNX graph for conditioning adapters (T2I, IP-Adapter)."""

    name = "adapter"

    def build(
        self,
        module,
        config,
        opset_version: int = 23,
    ) -> ModelPackage:
        # Determine input shape based on adapter type
        if hasattr(config, "in_channels"):
            # T2I-Adapter: conditioning image input
            condition = ir.Value(
                name="condition",
                type=ir.TensorType(ir.DataType.FLOAT),
                shape=ir.Shape(("batch", config.in_channels, "height", "width")),
            )
            graph_inputs = [condition]
        else:
            # IP-Adapter: image embedding input
            condition = ir.Value(
                name="image_embeds",
                type=ir.TensorType(ir.DataType.FLOAT),
                shape=ir.Shape(("batch", config.image_embed_dim)),
            )
            graph_inputs = [condition]

        graph = ir.Graph(
            graph_inputs,
            [],
            nodes=[],
            name="main_graph",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        outputs = module(op, condition)

        if isinstance(outputs, list):
            for i, out in enumerate(outputs):
                out.name = f"feature_{i}"
                graph.outputs.append(out)
        else:
            outputs.name = "adapter_output"
            graph.outputs.append(outputs)

        model = ir.Model(graph, ir_version=9)
        return ModelPackage({"model": model})
