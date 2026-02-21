# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Multimodal model task (vision + audio + text)."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

from onnx_genai_models import __version__
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import ModelTask


class MultiModalTask(ModelTask):
    """Multimodal model that processes images, audio, and text.

    Inputs:
        - input_ids: [batch, sequence_len] INT64
        - attention_mask: [batch, total_seq_len] INT64
        - position_ids: [batch, sequence_len] INT64
        - pixel_values: [batch, channels, height, width] FLOAT
        - audio_features: [batch, audio_seq_len, num_mel_bins] FLOAT
        - past_key_values.{i}.key: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT
        - past_key_values.{i}.value: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT

    Outputs:
        - logits: FLOAT
        - present.{i}.key: FLOAT
        - present.{i}.value: FLOAT

    The module's ``forward()`` must accept
    ``(op, input_ids, attention_mask, position_ids, pixel_values, audio_features, past_key_values)``
    and return ``(logits, list_of_(key, value)_tuples)``.
    """

    def build_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ir.Model:
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")

        input_ids = ir.Value(
            name="input_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        attention_mask = ir.Value(
            name="attention_mask",
            shape=ir.Shape([batch, "past_seq_len + seq_len"]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        position_ids = ir.Value(
            name="position_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        image_size = config.vision_image_size or 224
        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([batch, 3, image_size, image_size]),
            type=ir.TensorType(config.dtype),
        )

        audio_input_size = config.audio_input_size or 80
        audio_features = ir.Value(
            name="audio_features",
            shape=ir.Shape([batch, "audio_seq_len", audio_input_size]),
            type=ir.TensorType(config.dtype),
        )

        graph_inputs = [input_ids, attention_mask, position_ids, pixel_values, audio_features]

        num_hidden_layers = config.num_hidden_layers
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim

        past_key_values = []
        for i in range(num_hidden_layers):
            past_key = ir.Value(
                name=f"past_key_values.{i}.key",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            past_value = ir.Value(
                name=f"past_key_values.{i}.value",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            graph_inputs.extend([past_key, past_value])
            past_key_values.append((past_key, past_value))

        graph = ir.Graph(
            graph_inputs,
            [],
            nodes=[],
            name="main_graph",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        logits, present_key_values = module(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            audio_features=audio_features,
            past_key_values=past_key_values,
        )

        logits.name = "logits"
        graph.outputs.append(logits)
        for i, (present_key, present_value) in enumerate(present_key_values):
            present_key.name = f"present.{i}.key"
            present_value.name = f"present.{i}.value"
            graph.outputs.append(present_key)
            graph.outputs.append(present_value)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = __version__
        return model

    def build_package(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        model = self.build_graph(module, config, opset_version)
        return ModelPackage({"model": model}, config=config)
