# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Image classification task for ViT-like models."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

import onnx_genai_models
from onnx_genai_models._configs import BaseModelConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import ModelTask


class ImageClassificationTask(ModelTask):
    """Image classification with pixel_values input.

    Inputs:
        - pixel_values: [batch, channels, height, width] FLOAT

    Outputs:
        - last_hidden_state: [batch, sequence_len, hidden_size] FLOAT
    """

    def build(
        self,
        module: nn.Module,
        config: BaseModelConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        batch = ir.SymbolicDim("batch")

        image_size = getattr(config, "image_size", 224)
        num_channels = getattr(config, "num_channels", 3)

        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([batch, num_channels, image_size, image_size]),
            type=ir.TensorType(ir.DataType.FLOAT),
        )

        graph = ir.Graph(
            [pixel_values],
            [],
            nodes=[],
            name="main_graph",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        last_hidden_state = module(op, pixel_values=pixel_values)

        last_hidden_state.name = "last_hidden_state"
        graph.outputs.append(last_hidden_state)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = onnx_genai_models.__version__
        return ModelPackage({"model": model}, config=config)
