"""Tests for ModelTask and CausalLMTask."""
from __future__ import annotations

import onnx_ir as ir
import pytest
from onnxscript.nn import Module

from onnx_genai_models.conftest import make_config
from onnx_genai_models._task import CausalLMTask, ModelTask, TASK_REGISTRY, get_task
from onnx_genai_models.models.base import CausalLMModel


class TestGetTask:
    def test_get_task_by_name(self):
        task = get_task("text-generation")
        assert isinstance(task, CausalLMTask)

    def test_get_task_by_instance(self):
        instance = CausalLMTask()
        assert get_task(instance) is instance

    def test_get_task_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown task"):
            get_task("nonexistent-task")

    def test_task_registry_has_text_generation(self):
        assert "text-generation" in TASK_REGISTRY


class TestCausalLMTask:
    def test_build_graph_returns_model(self):
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(module, config)
        assert isinstance(model, ir.Model)

    def test_build_graph_inputs(self):
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(module, config)
        input_names = [v.name for v in model.graph.inputs]
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names
        # 2 layers × 2 (key, value)
        assert "past_key_values.0.key" in input_names
        assert "past_key_values.1.value" in input_names

    def test_build_graph_outputs(self):
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(module, config)
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
        assert "present.0.key" in output_names
        assert "present.0.value" in output_names

    def test_build_graph_custom_opset(self):
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(module, config, opset_version=21)
        assert model.graph.opset_imports[""] == 21

    def test_build_graph_producer_info(self):
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(module, config)
        assert model.producer_name == "onnx_genai_models"


class TestCustomTask:
    """Test that users can create custom tasks."""

    def test_subclass_model_task(self):
        class MyTask(ModelTask):
            def build_graph(self, module, config, opset_version=23):
                # Minimal: just create an empty model
                graph = ir.Graph([], [], nodes=[], name="custom")
                return ir.Model(graph, ir_version=10)

        task = MyTask()
        config = make_config()
        module = CausalLMModel(config)
        model = task.build_graph(module, config)
        assert isinstance(model, ir.Model)
        assert model.graph.name == "custom"


class TestCustomModuleWithTask:
    """Test the user story: custom module + standard task."""

    def test_custom_module_with_causal_lm_task(self):
        """A user-defined module should work with CausalLMTask if it
        follows the expected forward signature."""
        config = make_config()

        # Re-use CausalLMModel as a "custom" module — it has the right signature
        custom_module = CausalLMModel(config)
        task = CausalLMTask()
        model = task.build_graph(custom_module, config)

        assert isinstance(model, ir.Model)
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
