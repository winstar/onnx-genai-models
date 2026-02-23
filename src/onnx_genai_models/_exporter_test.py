# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the build API (build, build_from_module, registry)."""

from __future__ import annotations

import logging

import onnx_ir as ir
import pytest
import torch

from onnx_genai_models._exporter import (
    MODEL_MAP,
    ModelRegistry,
    apply_weights,
    build_from_module,
    registry,
)
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models._testing import make_config
from onnx_genai_models.models.base import CausalLMModel
from onnx_genai_models.tasks import CausalLMTask, ModelTask


class TestBuildFromModule:
    def test_default_task(self):
        config = make_config()
        module = CausalLMModel(config)
        pkg = build_from_module(module, config)
        assert isinstance(pkg, ModelPackage)
        model = pkg["model"]
        assert "logits" in [v.name for v in model.graph.outputs]

    def test_explicit_task_string(self):
        config = make_config()
        module = CausalLMModel(config)
        pkg = build_from_module(module, config, task="text-generation")
        assert isinstance(pkg, ModelPackage)

    def test_explicit_task_instance(self):
        config = make_config()
        module = CausalLMModel(config)
        pkg = build_from_module(module, config, task=CausalLMTask())
        assert isinstance(pkg, ModelPackage)

    def test_custom_opset_version(self):
        config = make_config()
        module = CausalLMModel(config)
        pkg = build_from_module(module, config, opset_version=21)
        assert pkg["model"].graph.opset_imports[""] == 21

    def test_invalid_task_raises(self):
        config = make_config()
        module = CausalLMModel(config)
        with pytest.raises(ValueError, match="Unknown task"):
            build_from_module(module, config, task="nonexistent")

    def test_custom_task(self):
        """User-defined task works with build_from_module."""

        class MinimalTask(ModelTask):
            def build(self, module, config, opset_version=23):
                graph = ir.Graph([], [], nodes=[], name="minimal")
                model = ir.Model(graph, ir_version=10)
                return ModelPackage({"model": model})

        config = make_config()
        module = CausalLMModel(config)
        pkg = build_from_module(module, config, task=MinimalTask())
        assert pkg["model"].graph.name == "minimal"


class TestApplyWeights:
    def test_apply_weights(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]

        # Find a weight name from the model
        init_names = list(model.graph.initializers.keys())
        assert len(init_names) > 0
        name = init_names[0]
        shape = list(model.graph.initializers[name].shape)
        weight = torch.ones(shape)

        apply_weights(model, {name: weight})
        assert model.graph.initializers[name].const_value is not None

    def test_apply_weights_unknown_key_warns(self, caplog):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]

        with caplog.at_level(logging.WARNING):
            apply_weights(model, {"nonexistent.weight": torch.zeros(1)})
        assert "not found in the model" in caplog.text


class TestModelRegistry:
    def test_register_and_get(self):
        reg = ModelRegistry()
        reg.register("test", CausalLMModel)
        assert reg.get("test") is CausalLMModel

    def test_contains(self):
        reg = ModelRegistry()
        reg.register("test", CausalLMModel)
        assert "test" in reg
        assert "other" not in reg

    def test_len(self):
        reg = ModelRegistry()
        assert len(reg) == 0
        reg.register("a", CausalLMModel)
        reg.register("b", CausalLMModel)
        assert len(reg) == 2

    def test_architectures_sorted(self):
        reg = ModelRegistry()
        reg.register("zulu", CausalLMModel)
        reg.register("alpha", CausalLMModel)
        assert reg.architectures() == ["alpha", "zulu"]

    def test_get_unknown_raises(self):
        reg = ModelRegistry()
        with pytest.raises(KeyError, match="not registered"):
            reg.get("unknown")

    def test_default_registry_has_all_architectures(self):
        assert len(registry) >= 50
        assert "llama" in registry
        assert "phi3" in registry
        assert "mixtral" in registry

    def test_model_map_is_registry_backed(self):
        """MODEL_MAP dict is backed by the registry."""
        assert MODEL_MAP is registry._map
