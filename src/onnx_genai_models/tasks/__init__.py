# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Model tasks that define graph I/O structure for different use cases.

A ModelTask encapsulates how to wire an onnxscript.nn.Module into an ONNX
graph: what inputs to create, how to invoke the module, and how to name
the outputs. Different tasks produce models with different I/O contracts.

Example::

    from onnx_genai_models.tasks import CausalLMTask
    from onnx_genai_models import build_from_module

    task = CausalLMTask()
    model = build_from_module(my_module, config, task=task)
"""

from __future__ import annotations

__all__ = ["CausalLMTask", "ModelTask", "TASK_REGISTRY", "VisionLanguageTask", "get_task"]

from abc import ABC, abstractmethod

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal.builder import GraphBuilder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._model_package import ModelPackage


class ModelTask(ABC):
    """Abstract base defining how to wire a module into an ONNX graph.

    Subclass this to support new model tasks (e.g. feature extraction,
    sequence classification). Each task defines its own graph I/O contract.
    """

    @abstractmethod
    def build_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> ir.Model:
        """Build the complete ONNX model for this task.

        Args:
            module: The onnxscript.nn.Module to wire into the graph.
            config: Architecture configuration.
            opset_version: ONNX opset version.

        Returns:
            The built ONNX IR model.
        """
        ...

    def build_package(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> ModelPackage:
        """Build a :class:`ModelPackage` for this task.

        The default implementation wraps :meth:`build_graph` in a
        single-component package. Multi-component tasks (e.g. multimodal)
        should override this to return a package with multiple models.

        Args:
            module: The onnxscript.nn.Module to wire into the graph.
            config: Architecture configuration.
            opset_version: ONNX opset version.
            dtype: Data type for float graph inputs (e.g. KV cache).

        Returns:
            A :class:`ModelPackage` containing the built model(s).
        """
        model = self.build_graph(module, config, opset_version, dtype=dtype)
        return ModelPackage({"model": model}, config=config)


class CausalLMTask(ModelTask):
    """Causal language model with KV cache for text generation.

    Inputs:
        - input_ids: [batch, sequence_len] INT64
        - attention_mask: [batch, total_seq_len] INT64
        - position_ids: [batch, sequence_len] INT64
        - past_key_values.{i}.key: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT
        - past_key_values.{i}.value: [batch, num_kv_heads, past_seq_len, head_dim] FLOAT

    Outputs:
        - logits: FLOAT
        - present.{i}.key: FLOAT
        - present.{i}.value: FLOAT

    The module's ``forward()`` must accept
    ``(op, input_ids, attention_mask, position_ids, past_key_values)``
    and return ``(logits, list_of_(key, value)_tuples)``.
    """

    def build_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
        dtype: ir.DataType = ir.DataType.FLOAT,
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

        graph_inputs = [input_ids, attention_mask, position_ids]

        num_hidden_layers = config.num_hidden_layers
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim

        past_key_values = []
        for i in range(num_hidden_layers):
            past_key = ir.Value(
                name=f"past_key_values.{i}.key",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(dtype),
            )
            past_value = ir.Value(
                name=f"past_key_values.{i}.value",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(dtype),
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

        # Invoke the module
        logits, present_key_values = module(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

        # Register outputs
        logits.name = "logits"
        graph.outputs.append(logits)
        for i, (present_key, present_value) in enumerate(present_key_values):
            present_key.name = f"present.{i}.key"
            present_value.name = f"present.{i}.value"
            graph.outputs.append(present_key)
            graph.outputs.append(present_value)

        model = ir.Model(graph, ir_version=10)
        model.producer_name = "onnx_genai_models"
        model.producer_version = "0.1.0"
        return model


class VisionLanguageTask(ModelTask):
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

    def build_graph(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
        dtype: ir.DataType = ir.DataType.FLOAT,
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
            type=ir.TensorType(dtype),
        )

        graph_inputs = [input_ids, attention_mask, position_ids, pixel_values]

        num_hidden_layers = config.num_hidden_layers
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim

        past_key_values = []
        for i in range(num_hidden_layers):
            past_key = ir.Value(
                name=f"past_key_values.{i}.key",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(dtype),
            )
            past_value = ir.Value(
                name=f"past_key_values.{i}.value",
                shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
                type=ir.TensorType(dtype),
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
        model.producer_version = "0.1.0"
        return model

    def build_package(
        self,
        module: nn.Module,
        config: ArchitectureConfig,
        opset_version: int = 23,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> ModelPackage:
        """Build a ModelPackage with the full multimodal model.

        Returns a package containing a single "model" entry with the complete
        vision+text model. For split vision/text export, users can build
        components individually with CausalLMTask.
        """
        model = self.build_graph(module, config, opset_version, dtype=dtype)
        return ModelPackage({"model": model}, config=config)


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: dict[str, type[ModelTask]] = {
    "text-generation": CausalLMTask,
    "vision-language": VisionLanguageTask,
}


def get_task(task: str | ModelTask) -> ModelTask:
    """Resolve a task name or instance to a ModelTask.

    Args:
        task: Either a task name string (e.g. ``"text-generation"``) or
            a ``ModelTask`` instance.

    Returns:
        A ``ModelTask`` instance.

    Raises:
        ValueError: If the task name is not registered.
    """
    if isinstance(task, ModelTask):
        return task
    if task not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{task}'. Available tasks: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[task]()
