# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio feature extraction task.

Builds a single ONNX graph for encoder-only audio models (Wav2Vec2, HuBERT, etc.)
that take raw waveform input and produce hidden state outputs.
"""

from __future__ import annotations

from onnxscript import ir

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import _make_graph, _make_model


class AudioFeatureExtractionTask:
    """Build ONNX graph for audio feature extraction (encoder-only)."""

    name = "audio-feature-extraction"

    def build(
        self,
        module,
        config: ArchitectureConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        input_values = ir.Value(
            name="input_values",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(("batch", "time")),
        )

        graph, builder = _make_graph([input_values], opset_version)
        op = builder.op

        last_hidden_state = module(op, input_values=input_values)

        last_hidden_state.name = "last_hidden_state"
        graph.outputs.append(last_hidden_state)

        return ModelPackage({"model": _make_model(graph, ir_version=9)})
