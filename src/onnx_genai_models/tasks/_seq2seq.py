# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Seq2Seq task for encoder-decoder models (T5, BART, etc.)."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

import onnx_genai_models
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import ModelTask


class Seq2SeqTask(ModelTask):
    """Encoder-decoder model for seq2seq generation.

    Produces a ModelPackage with two components:
    - "encoder": input_ids, attention_mask → last_hidden_state
    - "decoder": input_ids, encoder_hidden_states, attention_mask,
                 past_key_values → logits, present_key_values

    The module must have ``encoder`` and ``decoder`` attributes.
    """

    def build_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ir.Model:
        """Build the encoder graph (single component fallback)."""
        return self._build_encoder_graph(module, config, opset_version)

    def build_package(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        encoder_model = self._build_encoder_graph(module, config, opset_version)
        decoder_model = self._build_decoder_graph(module, config, opset_version)
        return ModelPackage(
            {"encoder": encoder_model, "decoder": decoder_model},
            config=config,
        )

    def _build_encoder_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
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

        graph = ir.Graph(
            [input_ids, attention_mask],
            [],
            nodes=[],
            name="encoder",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        encoder_hidden_states = module.encoder(
            op, input_ids=input_ids, attention_mask=attention_mask
        )

        encoder_hidden_states.name = "last_hidden_state"
        graph.outputs.append(encoder_hidden_states)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = onnx_genai_models.__version__
        return model

    def _build_decoder_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int,
    ) -> ir.Model:
        batch = ir.SymbolicDim("batch")
        dec_seq_len = ir.SymbolicDim("decoder_sequence_len")
        enc_seq_len = ir.SymbolicDim("encoder_sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")

        input_ids = ir.Value(
            name="input_ids",
            shape=ir.Shape([batch, dec_seq_len]),
            type=ir.TensorType(ir.DataType.INT64),
        )
        encoder_hidden_states = ir.Value(
            name="encoder_hidden_states",
            shape=ir.Shape([batch, enc_seq_len, config.hidden_size]),
            type=ir.TensorType(config.dtype),
        )
        attention_mask = ir.Value(
            name="attention_mask",
            shape=ir.Shape([batch, "past_seq_len + dec_seq_len"]),
            type=ir.TensorType(ir.DataType.INT64),
        )

        graph_inputs = [input_ids, encoder_hidden_states, attention_mask]

        num_heads = config.num_attention_heads
        head_dim = config.head_dim
        num_decoder_layers = getattr(config, "num_decoder_layers", config.num_hidden_layers)

        # Self-attention KV cache
        past_self_kvs = []
        for i in range(num_decoder_layers):
            past_key = ir.Value(
                name=f"past_key_values.{i}.self.key",
                shape=ir.Shape([batch, num_heads, past_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            past_value = ir.Value(
                name=f"past_key_values.{i}.self.value",
                shape=ir.Shape([batch, num_heads, past_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            graph_inputs.extend([past_key, past_value])
            past_self_kvs.append((past_key, past_value))

        # Cross-attention KV cache
        cross_past_kvs = []
        for i in range(num_decoder_layers):
            past_key = ir.Value(
                name=f"past_key_values.{i}.cross.key",
                shape=ir.Shape([batch, num_heads, enc_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            past_value = ir.Value(
                name=f"past_key_values.{i}.cross.value",
                shape=ir.Shape([batch, num_heads, enc_seq_len, head_dim]),
                type=ir.TensorType(config.dtype),
            )
            graph_inputs.extend([past_key, past_value])
            cross_past_kvs.append((past_key, past_value))

        graph = ir.Graph(
            graph_inputs,
            [],
            nodes=[],
            name="decoder",
            opset_imports={"": opset_version},
        )
        builder = GraphBuilder(graph)
        op = builder.op

        logits, present_self_kvs, present_cross_kvs = module.decoder(
            op,
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_self_kvs,
            cross_past_key_values=cross_past_kvs,
        )

        logits.name = "logits"
        graph.outputs.append(logits)

        for i, (present_key, present_value) in enumerate(present_self_kvs):
            present_key.name = f"present.{i}.self.key"
            present_value.name = f"present.{i}.self.value"
            graph.outputs.extend([present_key, present_value])

        for i, (present_key, present_value) in enumerate(present_cross_kvs):
            present_key.name = f"present.{i}.cross.key"
            present_value.name = f"present.{i}.cross.value"
            graph.outputs.extend([present_key, present_value])

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = onnx_genai_models.__version__
        return model
