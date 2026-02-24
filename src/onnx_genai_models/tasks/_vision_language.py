# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Vision-language model task."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import (
    ModelTask,
    _make_graph,
    _make_kv_cache_inputs,
    _make_model,
    _register_kv_cache_outputs,
)


class _LegacyVisionLanguageTask(ModelTask):
    """Vision-language model that processes images and text.

    Inputs:
        - input_ids: [batch, sequence_len] INT64
        - attention_mask: [batch, total_seq_len] INT64
        - position_ids: [batch, sequence_len] INT64
        - pixel_values: [batch, channels, height, width] FLOAT
        - past_key_values.{i}.key: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT
        - past_key_values.{i}.value: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT

    Outputs:
        - logits: FLOAT
        - present.{i}.key: FLOAT
        - present.{i}.value: FLOAT

    The module's ``forward()`` must accept
    ``(op, input_ids, attention_mask, position_ids, pixel_values, past_key_values)``
    and return ``(logits, list_of_(key, value)_tuples)``.
    """

    def build(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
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

        graph_inputs = [input_ids, attention_mask, position_ids, pixel_values]

        kv_inputs, past_key_values = _make_kv_cache_inputs(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.dtype,
            batch,
            past_seq_len,
        )
        graph_inputs.extend(kv_inputs)

        graph, builder = _make_graph(graph_inputs, opset_version)
        op = builder.op

        logits, present_key_values = module(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            past_key_values=past_key_values,
        )

        logits.name = "logits"
        graph.outputs.append(logits)
        _register_kv_cache_outputs(graph, present_key_values)

        return ModelPackage({"model": _make_model(graph)}, config=config)


class Qwen3VLVisionLanguageTask(ModelTask):
    """Qwen3-VL vision-language task with packed vision inputs and MRoPE.

    Inputs:
        - input_ids: [batch, sequence_len] INT64
        - attention_mask: [batch, total_seq_len] INT64
        - position_ids: [3, batch, sequence_len] INT64 (MRoPE: T, H, W)
        - pixel_values: [total_patches, pixel_dim] FLOAT
        - cu_seqlens: [num_sub_seqs + 1] INT64
        - rotary_pos_ids: [total_patches, 2] INT64 (h_pos, w_pos)
        - grid_thw: [num_images, 3] INT64 (T, H, W per image)
        - past_key_values.{i}.key/value

    Outputs:
        - logits: FLOAT
        - present.{i}.key/value: FLOAT
    """

    def build(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")
        total_patches = ir.SymbolicDim("total_patches")
        num_sub_seqs_plus_1 = ir.SymbolicDim("num_sub_seqs_plus_1")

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
        # MRoPE: 3D position IDs (temporal, height, width)
        position_ids = ir.Value(
            name="position_ids",
            shape=ir.Shape([3, batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        # Flattened image patches
        patch_size = config.vision_patch_size or 16
        temporal_patch_size = config.temporal_patch_size
        in_channels = config.vision_in_channels
        pixel_dim = in_channels * temporal_patch_size * patch_size * patch_size
        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([total_patches, pixel_dim]),
            type=ir.TensorType(config.dtype),
        )
        # Packed attention boundaries
        cu_seqlens = ir.Value(
            name="cu_seqlens",
            shape=ir.Shape([num_sub_seqs_plus_1]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        # 2D rotary position IDs for vision encoder
        rotary_pos_ids = ir.Value(
            name="rotary_pos_ids",
            shape=ir.Shape([total_patches, 2]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        # Image grid dimensions for position embedding interpolation
        num_images = ir.SymbolicDim("num_images")
        grid_thw = ir.Value(
            name="grid_thw",
            shape=ir.Shape([num_images, 3]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [
            input_ids,
            attention_mask,
            position_ids,
            pixel_values,
            cu_seqlens,
            rotary_pos_ids,
            grid_thw,
        ]

        kv_inputs, past_key_values = _make_kv_cache_inputs(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.dtype,
            batch,
            past_seq_len,
        )
        graph_inputs.extend(kv_inputs)

        graph, builder = _make_graph(graph_inputs, opset_version)
        op = builder.op

        logits, present_key_values = module(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            cu_seqlens=cu_seqlens,
            rotary_pos_ids=rotary_pos_ids,
            grid_thw=grid_thw,
            past_key_values=past_key_values,
        )

        logits.name = "logits"
        graph.outputs.append(logits)
        _register_kv_cache_outputs(graph, present_key_values)

        return ModelPackage({"model": _make_model(graph)}, config=config)
