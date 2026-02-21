# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Base class for model tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import onnx_ir as ir
from onnxscript import nn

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
    ) -> ModelPackage:
        """Build a :class:`ModelPackage` for this task.

        The default implementation wraps :meth:`build_graph` in a
        single-component package. Multi-component tasks (e.g. multimodal)
        should override this to return a package with multiple models.

        Args:
            module: The onnxscript.nn.Module to wire into the graph.
            config: Architecture configuration.
            opset_version: ONNX opset version.

        Returns:
            A :class:`ModelPackage` containing the built model(s).
        """
        model = self.build_graph(module, config, opset_version)
        return ModelPackage({"model": model}, config=config)
