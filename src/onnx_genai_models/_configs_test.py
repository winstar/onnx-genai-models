# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ArchitectureConfig."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import pytest

from onnx_genai_models._configs import (
    DEFAULT_INT,
    SUPPORTED_ARCHITECTURES,
    ArchitectureConfig,
)


class TestArchitectureConfig:
    def test_default_values(self):
        config = ArchitectureConfig()
        assert config.vocab_size == DEFAULT_INT
        assert config.hidden_size == DEFAULT_INT
        assert config.num_hidden_layers == DEFAULT_INT
        assert config.rms_norm_eps == pytest.approx(1e-6)
        assert config.rope_type == "default"
        assert config.rope_theta == pytest.approx(10_000.0)
        assert config.partial_rotary_factor == pytest.approx(1.0)
        assert config.attn_qkv_bias is False
        assert config.attn_o_bias is False
        assert config.attn_qk_norm is False
        assert config.mlp_bias is False
        assert config.tie_word_embeddings is False

    def test_custom_values(self):
        config = ArchitectureConfig(
            vocab_size=32000,
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            hidden_act="silu",
        )
        assert config.vocab_size == 32000
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 32
        assert config.num_key_value_heads == 8
        assert config.head_dim == 128
        assert config.hidden_act == "silu"

    def test_is_dataclass(self):
        config = ArchitectureConfig()
        assert dataclasses.is_dataclass(config)

    def test_supported_architectures_not_empty(self):
        assert len(SUPPORTED_ARCHITECTURES) > 0
        assert "llama" in SUPPORTED_ARCHITECTURES
        assert "mistral" in SUPPORTED_ARCHITECTURES
        assert "phi3" in SUPPORTED_ARCHITECTURES
        assert "qwen2" in SUPPORTED_ARCHITECTURES
        assert "gemma3_text" in SUPPORTED_ARCHITECTURES

    def test_supported_architectures_includes_all_ort_models(self):
        expected = {
            "bart",
            "bert",
            "blenderbot",
            "blenderbot-small",
            "camembert",
            "chatglm",
            "cohere",
            "cohere2",
            "clip_vision_model",
            "deit",
            "diffllama",
            "distilbert",
            "doge",
            "dots1",
            "electra",
            "ernie4_5",
            "exaone4",
            "gemma",
            "gemma2",
            "gemma3",
            "gemma3_text",
            "glm",
            "glm4",
            "gpt2",
            "gptoss",
            "granite",
            "granitemoe",
            "helium",
            "hubert",
            "hunyuan_v1_dense",
            "internlm2",
            "llama",
            "llama4_text",
            "llava",
            "llava_next",
            "llava_onevision",
            "m2m_100",
            "marian",
            "mbart",
            "ministral",
            "ministral3",
            "mistral",
            "mixtral",
            "mt5",
            "nanochat",
            "nemotron",
            "olmo",
            "olmo2",
            "olmo3",
            "olmoe",
            "opt",
            "pegasus",
            "phi",
            "phi3",
            "phi3small",
            "phi3v",
            "phi4mm",
            "phimoe",
            "qwen",
            "qwen2",
            "qwen2_moe",
            "qwen3",
            "qwen3_moe",
            "qwen3_5_text",
            "qwen3_next",
            "qwen2_5_vl",
            "qwen2_5_vl_text",
            "qwen3_vl",
            "qwen3_vl_text",
            "roberta",
            "smollm3",
            "solar_open",
            "stablelm",
            "starcoder2",
            "t5",
            "vit",
            "wav2vec2",
            "wavlm",
            "xlm-roberta",
            "youtu",
        }
        assert expected == SUPPORTED_ARCHITECTURES

    def test_from_transformers_unsupported_raises(self):
        class FakeConfig:
            model_type = "unsupported_model"

        with pytest.raises(ValueError, match="not supported"):
            ArchitectureConfig.from_transformers(FakeConfig())

    def test_from_transformers_llama(self):
        class FakeLlamaConfig:
            model_type = "llama"
            num_attention_heads = 32
            num_key_value_heads = 8
            num_hidden_layers = 32
            vocab_size = 32000
            hidden_size = 4096
            intermediate_size = 11008
            hidden_act = "silu"
            max_position_embeddings = 4096
            head_dim = 128
            pad_token_id = 0
            rms_norm_eps = 1e-5
            rope_theta = 10000.0
            rope_scaling = None

        config = ArchitectureConfig.from_transformers(FakeLlamaConfig())
        assert config.vocab_size == 32000
        assert config.hidden_size == 4096
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 8
        assert config.head_dim == 128
        assert config.hidden_act == "silu"
        assert config.rope_type == "default"
        assert config.attn_qkv_bias is False
        assert config.attn_qk_norm is False
        assert config.tie_word_embeddings is False

    def test_from_transformers_qwen2_has_qkv_bias(self):
        class FakeQwen2Config:
            model_type = "qwen2"
            num_attention_heads = 16
            num_key_value_heads = 4
            num_hidden_layers = 24
            vocab_size = 151936
            hidden_size = 2048
            intermediate_size = 5504
            hidden_act = "silu"
            max_position_embeddings = 32768
            head_dim = None
            pad_token_id = 0
            rms_norm_eps = 1e-6
            rope_theta = 1000000.0
            rope_scaling = None

        config = ArchitectureConfig.from_transformers(FakeQwen2Config())
        assert config.attn_qkv_bias is True
        assert config.head_dim == 2048 // 16  # inferred from hidden_size / num_heads

    def test_from_transformers_qwen3_has_qk_norm(self):
        class FakeQwen3Config:
            model_type = "qwen3"
            num_attention_heads = 16
            num_key_value_heads = 4
            num_hidden_layers = 24
            vocab_size = 151936
            hidden_size = 2048
            intermediate_size = 5504
            hidden_act = "silu"
            max_position_embeddings = 32768
            head_dim = 128
            pad_token_id = 0
            rms_norm_eps = 1e-6
            rope_theta = 1000000.0
            rope_scaling = None

        config = ArchitectureConfig.from_transformers(FakeQwen3Config())
        assert config.attn_qk_norm is True

    def test_from_transformers_rope_scaling(self):
        class FakeConfig:
            model_type = "llama"
            num_attention_heads = 32
            num_key_value_heads = 8
            num_hidden_layers = 32
            vocab_size = 32000
            hidden_size = 4096
            intermediate_size = 11008
            hidden_act = "silu"
            max_position_embeddings = 131072
            head_dim = 128
            pad_token_id = 0
            rms_norm_eps = 1e-5
            rope_theta = 500000.0
            rope_scaling: ClassVar[dict] = {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            }

        config = ArchitectureConfig.from_transformers(FakeConfig())
        assert config.rope_type == "llama3"
        assert config.original_max_position_embeddings == 8192
