# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Base class for model tasks and shared graph construction helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

import onnx_genai_models
from onnx_genai_models._configs import BaseModelConfig
from onnx_genai_models._model_package import ModelPackage


def _make_graph(
    inputs: list[ir.Value],
    opset_version: int,
    name: str = "main_graph",
) -> tuple[ir.Graph, GraphBuilder]:
    """Create an empty graph and its builder.

    Returns:
        ``(graph, builder)`` — call ``builder.op`` to get the op handle.
    """
    graph = ir.Graph(
        inputs,
        [],
        nodes=[],
        name=name,
        opset_imports={"": opset_version},
    )
    return graph, GraphBuilder(graph)


def _make_model(graph: ir.Graph, *, ir_version: int = 10) -> ir.Model:
    """Create an ``ir.Model`` with standard producer metadata."""
    model = ir.Model(graph, ir_version=ir_version)
    model.producer_name = "onnx_genai_models"
    model.producer_version = onnx_genai_models.__version__
    return model


def _make_kv_cache_inputs(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: ir.DataType,
    batch: ir.SymbolicDim,
    past_seq_len: ir.SymbolicDim,
    *,
    prefix: str = "past_key_values",
) -> tuple[list[ir.Value], list[tuple[ir.Value, ir.Value]]]:
    """Create KV cache input values for ``num_layers`` layers.

    Returns:
        ``(flat_inputs, kv_pairs)`` where *flat_inputs* is a flat list
        suitable for extending ``graph_inputs`` and *kv_pairs* is a list
        of ``(key, value)`` tuples for passing to the module.
    """
    flat: list[ir.Value] = []
    pairs: list[tuple[ir.Value, ir.Value]] = []
    for i in range(num_layers):
        past_key = ir.Value(
            name=f"{prefix}.{i}.key",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
            type=ir.TensorType(dtype),
        )
        past_value = ir.Value(
            name=f"{prefix}.{i}.value",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
            type=ir.TensorType(dtype),
        )
        flat.extend([past_key, past_value])
        pairs.append((past_key, past_value))
    return flat, pairs


def _register_kv_cache_outputs(
    graph: ir.Graph,
    present_key_values: list[tuple[ir.Value, ir.Value]],
    *,
    prefix: str = "present",
) -> None:
    """Name and register KV cache outputs on the graph."""
    for i, (present_key, present_value) in enumerate(present_key_values):
        present_key.name = f"{prefix}.{i}.key"
        present_value.name = f"{prefix}.{i}.value"
        graph.outputs.append(present_key)
        graph.outputs.append(present_value)


class ModelTask(ABC):
    """Abstract base defining how to wire a module into an ONNX graph.

    Subclass this to support new model tasks (e.g. feature extraction,
    sequence classification). Each task defines its own graph I/O contract.
    """

    @abstractmethod
    def build(
        self,
        module: nn.Module,
        config: BaseModelConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        """Build a :class:`ModelPackage` for this task.

        Single-component tasks return a package with one ``"model"`` entry.
        Multi-component tasks (e.g. encoder-decoder) return a package with
        separate entries for each component.

        Args:
            module: The onnxscript.nn.Module to wire into the graph.
            config: Architecture configuration.
            opset_version: ONNX opset version.

        Returns:
            A :class:`ModelPackage` containing the built model(s).
        """
        ...
