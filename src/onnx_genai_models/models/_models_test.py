"""Tests for model building — end-to-end graph construction for all architectures."""
from __future__ import annotations

import os

import onnx_ir as ir
import pytest

from onnx_genai_models.conftest import make_config
from onnx_genai_models._exporter import MODEL_MAP, build_model
from onnx_genai_models.models.base import CausalLMModel, TextModel


class TestTextModel:
    def test_text_model_params(self):
        config = make_config()
        model = TextModel(config)
        param_names = [n for n, _ in model.named_parameters()]
        assert any("embed_tokens" in n for n in param_names)
        assert any("norm" in n for n in param_names)
        assert any("layers" in n for n in param_names)

    def test_text_model_num_layers(self):
        config = make_config(num_hidden_layers=4)
        model = TextModel(config)
        assert len(model.layers) == 4


class TestCausalLMModel:
    def test_causal_lm_model_has_lm_head(self):
        config = make_config()
        model = CausalLMModel(config)
        param_names = [n for n, _ in model.named_parameters()]
        assert any("lm_head" in n for n in param_names)

    def test_preprocess_weights_tied_embeddings(self):
        config = make_config(tie_word_embeddings=True)
        model = CausalLMModel(config)
        import numpy as np

        weight = np.zeros((100, 64), dtype=np.float32)
        sd = {"lm_head.weight": weight}
        sd = model.preprocess_weights(sd)
        assert "model.embed_tokens.weight" in sd
        assert sd["model.embed_tokens.weight"] is weight

    def test_preprocess_weights_no_tied(self):
        config = make_config(tie_word_embeddings=False)
        model = CausalLMModel(config)
        sd = {"lm_head.weight": "dummy"}
        sd = model.preprocess_weights(sd)
        assert "model.embed_tokens.weight" not in sd


class TestBuildModel:
    def test_build_base_model(self):
        config = make_config()
        model = build_model(CausalLMModel, config)
        assert isinstance(model, ir.Model)
        assert model.graph.num_nodes() > 0
        assert len(model.graph.inputs) > 0
        assert len(model.graph.outputs) > 0

    def test_build_model_inputs(self):
        config = make_config()
        model = build_model(CausalLMModel, config)
        input_names = [v.name for v in model.graph.inputs]
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names
        assert "past_key_values.0.key" in input_names
        assert "past_key_values.0.value" in input_names

    def test_build_model_outputs(self):
        config = make_config()
        model = build_model(CausalLMModel, config)
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
        assert "present.0.key" in output_names
        assert "present.0.value" in output_names

    def test_build_model_num_kv_caches(self):
        config = make_config(num_hidden_layers=3)
        model = build_model(CausalLMModel, config)
        output_names = [v.name for v in model.graph.outputs]
        for i in range(3):
            assert f"present.{i}.key" in output_names
            assert f"present.{i}.value" in output_names

    def test_build_model_has_initializers(self):
        config = make_config()
        model = build_model(CausalLMModel, config)
        init_names = list(model.graph.initializers.keys())
        assert len(init_names) > 0
        assert any("embed_tokens" in n for n in init_names)
        assert any("lm_head" in n for n in init_names)

    def test_build_model_save_load_roundtrip(self, tmp_path):
        config = make_config()
        model = build_model(CausalLMModel, config)
        path = str(tmp_path / "test_roundtrip.onnx")
        ir.save(model, path)
        loaded = ir.load(path)
        assert loaded.graph.num_nodes() == model.graph.num_nodes()


# Parametrized tests for all model classes that use the base config
_BASE_CONFIG_MODELS = [
    "llama",
    "mistral",
    "qwen2",
    "chatglm",
    "ernie4_5",
    "granite",
    "internlm2",
    "olmo",
    "phi",
    "phi3",
    "phi3small",
    "phi3v",
    "phi4mm",
    "phimoe",
    "qwen",
    "qwen3",
    "qwen2_5_vl",
    "nemotron",
    "gptoss",
]


@pytest.mark.parametrize("arch", _BASE_CONFIG_MODELS)
def test_build_model_architecture(arch):
    """Test that each architecture builds a valid ONNX model."""
    config = make_config()
    model_class = MODEL_MAP[arch]
    model = build_model(model_class, config)
    assert isinstance(model, ir.Model)
    assert model.graph.num_nodes() > 0
    assert len(model.graph.outputs) >= 1
    output_names = [v.name for v in model.graph.outputs]
    assert "logits" in output_names


def test_build_gemma_model():
    config = make_config()
    model = build_model(MODEL_MAP["gemma"], config)
    assert model.graph.num_nodes() > 0


def test_build_gemma2_model():
    config = make_config(sliding_window=8)
    model = build_model(MODEL_MAP["gemma2"], config)
    assert model.graph.num_nodes() > 0


def test_build_gemma3_text_model():
    config = make_config(
        sliding_window=8,
        layer_types=["full_attention", "sliding_attention"],
        attn_qk_norm=True,
        rope_local_base_freq=10_000.0,
    )
    model = build_model(MODEL_MAP["gemma3_text"], config)
    assert model.graph.num_nodes() > 0


def test_build_gemma3_model():
    config = make_config(
        sliding_window=8,
        layer_types=["full_attention", "sliding_attention"],
        attn_qk_norm=True,
        rope_local_base_freq=10_000.0,
    )
    model = build_model(MODEL_MAP["gemma3"], config)
    assert model.graph.num_nodes() > 0


def test_build_smollm3_model():
    config = make_config(
        sliding_window=8,
        layer_types=["full_attention", "sliding_attention"],
    )
    model = build_model(MODEL_MAP["smollm3"], config)
    assert model.graph.num_nodes() > 0


class TestModelMap:
    def test_model_map_not_empty(self):
        assert len(MODEL_MAP) > 0

    def test_model_map_has_24_architectures(self):
        assert len(MODEL_MAP) == 24

    def test_all_model_map_values_are_callable(self):
        for name, cls in MODEL_MAP.items():
            assert callable(cls), f"MODEL_MAP['{name}'] is not callable"
