# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Speech-to-text task for encoder-decoder models (e.g. Whisper)."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

import onnx_genai_models
from onnx_genai_models._configs import BaseModelConfig, WhisperConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import ModelTask


class SpeechToTextTask(ModelTask):
    """Encoder-decoder speech-to-text task (e.g. Whisper).

    This task builds **two** separate ONNX models via :meth:`build_package`:

    - **encoder**: ``input_features`` → ``encoder_hidden_states``
    - **decoder**: ``decoder_input_ids``, ``encoder_hidden_states``,
      ``attention_mask``, ``position_ids``, ``past_key_values``
      → ``logits``, ``present_key_values``

    :meth:`build_graph` raises :class:`NotImplementedError` because a single
    combined model would redundantly re-run the encoder at every decoder step.

    The module must expose ``model.encoder`` and ``model.decoder`` sub-modules
    (matching the :class:`WhisperForConditionalGeneration` layout).
    """

    def build_graph(
        self,
        module: nn.Module,
        config: BaseModelConfig,
        opset_version: int = 23,
    ) -> ir.Model:
        raise NotImplementedError(
            "SpeechToTextTask does not support a single combined model. "
            "Use build_package() to get separate encoder and decoder models."
        )

    def build_package(
        self,
        module: nn.Module,
        config: BaseModelConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        if not isinstance(config, WhisperConfig):
            raise TypeError(
                f"SpeechToTextTask requires WhisperConfig, got {type(config).__name__}"
            )

        encoder_model = self._build_encoder(module.model.encoder, config, opset_version)
        decoder_model = self._build_decoder(module.model.decoder, config, opset_version)
        return ModelPackage(
            {"encoder": encoder_model, "decoder": decoder_model},
            config=config,
        )

    def _build_encoder(
        self,
        encoder: nn.Module,
        config: WhisperConfig,
        opset_version: int,
    ) -> ir.Model:
        batch = ir.SymbolicDim("batch")
        audio_seq_len = ir.SymbolicDim("audio_seq_len")

        input_features = ir.Value(
            name="input_features",
            shape=ir.Shape([batch, config.num_mel_bins, audio_seq_len]),
            type=ir.TensorType(ir.DataType.FLOAT),
        )

        graph = ir.Graph(
            [input_features],
            [],
            nodes=[],
            name="encoder",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        encoder_hidden_states = encoder(op, input_features=input_features)

        encoder_hidden_states.name = "encoder_hidden_states"
        graph.outputs.append(encoder_hidden_states)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = onnx_genai_models.__version__
        return model

    def _build_decoder(
        self,
        decoder: nn.Module,
        config: WhisperConfig,
        opset_version: int,
    ) -> ir.Model:
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")
        encoder_seq_len = ir.SymbolicDim("encoder_sequence_len")

        decoder_input_ids = ir.Value(
            name="decoder_input_ids",
            shape=ir.Shape([batch, seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        encoder_hidden_states = ir.Value(
            name="encoder_hidden_states",
            shape=ir.Shape([batch, encoder_seq_len, config.hidden_size]),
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

        graph_inputs = [decoder_input_ids, encoder_hidden_states, attention_mask, position_ids]

        num_decoder_layers = config.num_hidden_layers
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim

        past_key_values = []
        for i in range(num_decoder_layers):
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
            name="decoder",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        logits, present_key_values = decoder(
            op,
            decoder_input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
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
        model.producer_version = onnx_genai_models.__version__
        return model
