"""Tests for ModelTask and CausalLMTask."""
from __future__ import annotations

import onnx_ir as ir
import pytest
from onnxscript import nn

from onnx_genai_models._testing import make_config
from onnx_genai_models.tasks import (
    CausalLMTask,
    ModelTask,
    TASK_REGISTRY,
    VisionLanguageTask,
    get_task,
)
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


def _make_multimodal_config():
    return make_config(
        sliding_window=8,
        layer_types=["full_attention", "sliding_attention"],
        attn_qk_norm=True,
        rope_local_base_freq=10_000.0,
        vision_hidden_size=64,
        vision_intermediate_size=128,
        vision_num_hidden_layers=2,
        vision_num_attention_heads=4,
        vision_image_size=32,
        vision_patch_size=8,
        vision_norm_eps=1e-6,
        image_token_id=999,
    )


class TestVisionLanguageTask:
    def test_task_registered(self):
        assert "vision-language" in TASK_REGISTRY

    def test_get_task_by_name(self):
        task = get_task("vision-language")
        assert isinstance(task, VisionLanguageTask)

    def test_build_graph_returns_model(self):
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        model = task.build_graph(module, config)
        assert isinstance(model, ir.Model)

    def test_build_graph_has_pixel_values_input(self):
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        model = task.build_graph(module, config)
        input_names = [v.name for v in model.graph.inputs]
        assert "pixel_values" in input_names
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names

    def test_build_graph_has_kv_cache_inputs(self):
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        model = task.build_graph(module, config)
        input_names = [v.name for v in model.graph.inputs]
        assert "past_key_values.0.key" in input_names
        assert "past_key_values.0.value" in input_names

    def test_build_graph_outputs(self):
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        model = task.build_graph(module, config)
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
        assert "present.0.key" in output_names

    def test_build_package_returns_package(self):
        from onnx_genai_models._model_package import ModelPackage
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        pkg = task.build_package(module, config)
        assert isinstance(pkg, ModelPackage)
        assert "model" in pkg

    def test_build_graph_producer_info(self):
        from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel

        config = _make_multimodal_config()
        module = Gemma3MultiModalModel(config)
        task = VisionLanguageTask()
        model = task.build_graph(module, config)
        assert model.producer_name == "onnx_genai_models"
