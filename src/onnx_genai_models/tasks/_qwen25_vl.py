# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Vision-language 3-model split tasks.

Builds three separate ONNX models:
1. **model** (text decoder): inputs_embeds → logits + KV cache
2. **vision** (vision encoder): pixel_values → image_features
3. **embedding**: input_ids + image_features → inputs_embeds
"""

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


class VisionLanguageTask(ModelTask):
    """3-model split vision-language task.

    The module must provide three sub-modules as attributes:

    - ``decoder``: text decoder taking ``inputs_embeds``
    - ``vision_encoder``: vision encoder taking ``pixel_values``
    - ``embedding``: embedding model fusing text + image features

    Each sub-module is wired into its own ONNX graph.

    Subclass and override ``_build_vision`` or ``_build_decoder`` for
    non-standard I/O (e.g. Qwen2.5-VL packed attention with cu_seqlens).
    """

    def build(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        models: dict[str, ir.Model] = {}

        models["model"] = self._build_decoder(module.decoder, config, opset_version)
        models["vision"] = self._build_vision(module.vision_encoder, config, opset_version)
        models["embedding"] = self._build_embedding(module.embedding, config, opset_version)

        return ModelPackage(models, config=config)

    def _build_decoder(
        self,
        decoder: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build text decoder: inputs_embeds -> logits + KV cache."""
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")

        inputs_embeds = ir.Value(
            name="inputs_embeds",
            shape=ir.Shape([batch, seq_len, config.hidden_size]),
            type=ir.TensorType(config.dtype),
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

        graph_inputs = [inputs_embeds, attention_mask, position_ids]

        kv_inputs, past_key_values = _make_kv_cache_inputs(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.dtype,
            batch,
            past_seq_len,
        )
        graph_inputs.extend(kv_inputs)

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="decoder")
        op = graph_builder.op

        logits, present_key_values = decoder(
            op,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

        logits.name = "logits"
        graph.outputs.append(logits)
        _register_kv_cache_outputs(graph, present_key_values)

        return _make_model(graph)

    def _build_vision(
        self,
        vision: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build vision encoder: pixel_values [batch, C, H, W] -> image_features."""
        batch = ir.SymbolicDim("batch")
        image_size = config.vision_image_size or 224

        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([batch, 3, image_size, image_size]),
            type=ir.TensorType(config.dtype),
        )

        graph_inputs = [pixel_values]

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="vision")
        op = graph_builder.op

        image_features = vision(
            op,
            pixel_values=pixel_values,
        )

        image_features.name = "image_features"
        graph.outputs.append(image_features)

        return _make_model(graph)

    def _build_embedding(
        self,
        embedding: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build embedding model: input_ids + image_features -> inputs_embeds."""
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        num_image_tokens = ir.SymbolicDim("num_image_tokens")

        input_ids = ir.Value(
            name="input_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        image_features = ir.Value(
            name="image_features",
            shape=ir.Shape([num_image_tokens, config.hidden_size]),
            type=ir.TensorType(config.dtype),
        )

        graph_inputs = [input_ids, image_features]

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="embedding")
        op = graph_builder.op

        inputs_embeds = embedding(
            op,
            input_ids=input_ids,
            image_features=image_features,
        )

        inputs_embeds.name = "inputs_embeds"
        graph.outputs.append(inputs_embeds)

        return _make_model(graph)


class Qwen25VLVisionLanguageTask(VisionLanguageTask):
    """Qwen2.5-VL 3-model split with packed-attention vision and MRoPE decoder.

    Overrides ``_build_vision`` for the packed-attention I/O contract
    and ``_build_decoder`` for MRoPE 3D position_ids.
    """

    def _build_decoder(
        self,
        decoder: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build text decoder with MRoPE 3D position_ids."""
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")

        inputs_embeds = ir.Value(
            name="inputs_embeds",
            shape=ir.Shape([batch, seq_len, config.hidden_size]),
            type=ir.TensorType(config.dtype),
        )
        attention_mask = ir.Value(
            name="attention_mask",
            shape=ir.Shape([batch, "past_seq_len + seq_len"]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        position_ids = ir.Value(
            name="position_ids",
            shape=ir.Shape([3, batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [inputs_embeds, attention_mask, position_ids]

        kv_inputs, past_key_values = _make_kv_cache_inputs(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.dtype,
            batch,
            past_seq_len,
        )
        graph_inputs.extend(kv_inputs)

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="decoder")
        op = graph_builder.op

        logits, present_key_values = decoder(
            op,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

        logits.name = "logits"
        graph.outputs.append(logits)
        _register_kv_cache_outputs(graph, present_key_values)

        return _make_model(graph)

    def _build_vision(
        self,
        vision: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build Qwen2.5-VL vision encoder with packed-attention inputs."""
        total_patches = ir.SymbolicDim("total_patches")
        num_sub_seqs_plus_1 = ir.SymbolicDim("num_sub_seqs_plus_1")
        num_windows_plus_1 = ir.SymbolicDim("num_windows_plus_1")

        patch_size = config.vision_patch_size or 14
        temporal_patch_size = config.temporal_patch_size
        in_channels = config.vision_in_channels
        pixel_dim = in_channels * temporal_patch_size * patch_size * patch_size

        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([total_patches, pixel_dim]),
            type=ir.TensorType(config.dtype),
        )
        cu_seqlens = ir.Value(
            name="cu_seqlens",
            shape=ir.Shape([num_sub_seqs_plus_1]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        cu_window_seqlens = ir.Value(
            name="cu_window_seqlens",
            shape=ir.Shape([num_windows_plus_1]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        rotary_pos_ids = ir.Value(
            name="rotary_pos_ids",
            shape=ir.Shape([total_patches, 2]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [pixel_values, cu_seqlens, cu_window_seqlens, rotary_pos_ids]

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="vision")
        op = graph_builder.op

        image_features = vision(
            op,
            pixel_values=pixel_values,
            cu_seqlens=cu_seqlens,
            cu_window_seqlens=cu_window_seqlens,
            rotary_pos_ids=rotary_pos_ids,
        )

        image_features.name = "image_features"
        graph.outputs.append(image_features)

        return _make_model(graph)


class Qwen3VLVisionLanguage3ModelTask(Qwen25VLVisionLanguageTask):
    """Qwen3-VL 3-model split with packed-attention vision and interleaved MRoPE.

    Inherits the MRoPE decoder and embedding builders from
    :class:`Qwen25VLVisionLanguageTask`.  Overrides ``_build_vision``
    because Qwen3-VL vision uses packed attention with ``grid_thw``
    (for position embedding interpolation) instead of windowed attention
    with ``cu_window_seqlens``.
    """

    def _build_vision(
        self,
        vision: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        """Build Qwen3-VL vision encoder with packed-attention inputs."""
        total_patches = ir.SymbolicDim("total_patches")
        num_sub_seqs_plus_1 = ir.SymbolicDim("num_sub_seqs_plus_1")
        num_images = ir.SymbolicDim("num_images")

        patch_size = config.vision_patch_size or 16
        temporal_patch_size = config.temporal_patch_size
        in_channels = config.vision_in_channels
        pixel_dim = in_channels * temporal_patch_size * patch_size * patch_size

        pixel_values = ir.Value(
            name="pixel_values",
            shape=ir.Shape([total_patches, pixel_dim]),
            type=ir.TensorType(config.dtype),
        )
        cu_seqlens = ir.Value(
            name="cu_seqlens",
            shape=ir.Shape([num_sub_seqs_plus_1]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        rotary_pos_ids = ir.Value(
            name="rotary_pos_ids",
            shape=ir.Shape([total_patches, 2]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        grid_thw = ir.Value(
            name="grid_thw",
            shape=ir.Shape([num_images, 3]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [pixel_values, cu_seqlens, rotary_pos_ids, grid_thw]

        graph, graph_builder = _make_graph(graph_inputs, opset_version, name="vision")
        op = graph_builder.op

        image_features = vision(
            op,
            pixel_values=pixel_values,
            cu_seqlens=cu_seqlens,
            rotary_pos_ids=rotary_pos_ids,
            grid_thw=grid_thw,
        )

        image_features.name = "image_features"
        graph.outputs.append(image_features)

        return _make_model(graph)
