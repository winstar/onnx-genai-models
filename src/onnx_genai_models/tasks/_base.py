# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Base class for model tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod

from onnxscript import nn

from onnx_genai_models._configs import BaseModelConfig
from onnx_genai_models._model_package import ModelPackage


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
