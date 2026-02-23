# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Feature extraction task for encoder-only models (BERT, RoBERTa, etc.)."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

import onnx_genai_models
from onnx_genai_models._configs import BaseModelConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import ModelTask


class FeatureExtractionTask(ModelTask):
    """Encoder-only feature extraction (no KV cache, no causal mask).

    Inputs:
        - input_ids: [batch, sequence_len] INT64
        - attention_mask: [batch, sequence_len] INT64
        - token_type_ids: [batch, sequence_len] INT64 (optional, for BERT)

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
        seq_len = ir.SymbolicDim("sequence_len")

        input_ids = ir.Value(
            name="input_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        attention_mask = ir.Value(
            name="attention_mask",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        token_type_ids = ir.Value(
            name="token_type_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [input_ids, attention_mask, token_type_ids]

        graph = ir.Graph(
            graph_inputs,
            [],
            nodes=[],
            name="main_graph",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        last_hidden_state = module(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        last_hidden_state.name = "last_hidden_state"
        graph.outputs.append(last_hidden_state)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = onnx_genai_models.__version__
        return ModelPackage({"model": model}, config=config)
