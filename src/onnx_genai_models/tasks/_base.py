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

OPSET_VERSION = 23


def _make_graph(
    inputs: list[ir.Value],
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
        opset_imports={"": OPSET_VERSION},
    )
    return graph, GraphBuilder(graph)


def _make_model(graph: ir.Graph) -> ir.Model:
    """Create an ``ir.Model`` with standard producer metadata."""
    model = ir.Model(graph, ir_version=11)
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
    key_head_dim: int | None = None,
    value_head_dim: int | None = None,
) -> tuple[list[ir.Value], list[tuple[ir.Value, ir.Value]]]:
    """Create KV cache input values for ``num_layers`` layers.

    Args:
        key_head_dim: Head dim for keys. Defaults to ``head_dim``.
            For MLA attention, this is ``qk_nope_head_dim + qk_rope_head_dim``.
        value_head_dim: Head dim for values. Defaults to ``head_dim``.
            For MLA attention, this is ``v_head_dim``.

    Returns:
        ``(flat_inputs, kv_pairs)`` where *flat_inputs* is a flat list
        suitable for extending ``graph_inputs`` and *kv_pairs* is a list
        of ``(key, value)`` tuples for passing to the module.
    """
    k_dim = key_head_dim if key_head_dim is not None else head_dim
    v_dim = value_head_dim if value_head_dim is not None else head_dim
    flat: list[ir.Value] = []
    pairs: list[tuple[ir.Value, ir.Value]] = []
    for i in range(num_layers):
        past_key = ir.Value(
            name=f"{prefix}.{i}.key",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, k_dim]),
            type=ir.TensorType(dtype),
        )
        past_value = ir.Value(
            name=f"{prefix}.{i}.value",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, v_dim]),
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
    ) -> ModelPackage:
        """Build a :class:`ModelPackage` for this task.

        Single-component tasks return a package with one ``"model"`` entry.
        Multi-component tasks (e.g. encoder-decoder) return a package with
        separate entries for each component.

        Args:
            module: The onnxscript.nn.Module to wire into the graph.
            config: Architecture configuration.

        Returns:
            A :class:`ModelPackage` containing the built model(s).
        """
        ...


def _make_hybrid_cache_inputs(
    config: BaseModelConfig,
    dtype: ir.DataType,
    batch: ir.SymbolicDim,
    past_seq_len: ir.SymbolicDim,
    *,
    prefix: str = "past_key_values",
) -> tuple[list[ir.Value], list[tuple[ir.Value, ir.Value]]]:
    """Create cache inputs for hybrid linear/full attention models.

    For ``"full_attention"`` layers, creates standard KV cache inputs
    ``(batch, num_kv_heads, past_seq_len, head_dim)``.

    For ``"linear_attention"`` (DeltaNet) layers, creates:
      - conv_state: ``(batch, conv_dim, kernel_size-1)``
      - recurrent_state: ``(batch, num_v_heads, head_k_dim, head_v_dim)``

    Returns:
        ``(flat_inputs, state_pairs)`` — same shape as
        :func:`_make_kv_cache_inputs`.
    """
    layer_types = config.layer_types or []
    flat: list[ir.Value] = []
    pairs: list[tuple[ir.Value, ir.Value]] = []

    # DeltaNet dimensions from config
    num_k_heads = config.linear_num_key_heads or 16
    head_k_dim = config.linear_key_head_dim or 128
    num_v_heads = config.linear_num_value_heads or 48
    head_v_dim = config.linear_value_head_dim or 128
    conv_kernel = config.linear_conv_kernel_dim or 4
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    conv_dim = key_dim * 2 + value_dim

    for i in range(config.num_hidden_layers):
        ltype = layer_types[i] if i < len(layer_types) else "full_attention"

        if ltype == "linear_attention":
            conv_state = ir.Value(
                name=f"{prefix}.{i}.conv_state",
                shape=ir.Shape([batch, conv_dim, conv_kernel - 1]),
                type=ir.TensorType(dtype),
            )
            rec_state = ir.Value(
                name=f"{prefix}.{i}.recurrent_state",
                shape=ir.Shape([batch, num_v_heads, head_k_dim, head_v_dim]),
                type=ir.TensorType(dtype),
            )
            flat.extend([conv_state, rec_state])
            pairs.append((conv_state, rec_state))
        else:
            past_key = ir.Value(
                name=f"{prefix}.{i}.key",
                shape=ir.Shape(
                    [batch, config.num_key_value_heads, past_seq_len, config.head_dim]
                ),
                type=ir.TensorType(dtype),
            )
            past_value = ir.Value(
                name=f"{prefix}.{i}.value",
                shape=ir.Shape(
                    [batch, config.num_key_value_heads, past_seq_len, config.head_dim]
                ),
                type=ir.TensorType(dtype),
            )
            flat.extend([past_key, past_value])
            pairs.append((past_key, past_value))

    return flat, pairs


def _register_hybrid_cache_outputs(
    graph: ir.Graph,
    present_key_values: list[tuple[ir.Value, ir.Value]],
    layer_types: list[str],
    *,
    prefix: str = "present",
) -> None:
    """Name and register hybrid cache outputs on the graph.

    Uses ``.key``/``.value`` for full attention layers and
    ``.conv_state``/``.recurrent_state`` for linear attention layers.
    """
    for i, (state_a, state_b) in enumerate(present_key_values):
        ltype = layer_types[i] if i < len(layer_types) else "full_attention"
        if ltype == "linear_attention":
            state_a.name = f"{prefix}.{i}.conv_state"
            state_b.name = f"{prefix}.{i}.recurrent_state"
        else:
            state_a.name = f"{prefix}.{i}.key"
            state_b.name = f"{prefix}.{i}.value"
        graph.outputs.append(state_a)
        graph.outputs.append(state_b)
