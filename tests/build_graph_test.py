# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests: build ONNX graphs for all supported architectures (no weights).

These tests verify that each model architecture can construct a valid ONNX
graph without downloading any weights. They are fast and require no network
access. Run with::

    pytest tests/build_graph_test.py -v

To run a single model::

    pytest tests/build_graph_test.py -k "qwen2"
"""

from __future__ import annotations

import onnx_ir as ir
import pytest

from onnx_genai_models._configs import (
    ArchitectureConfig,
    AudioConfig,
    CodePredictorConfig,
    SpeakerEncoderConfig,
    TTSConfig,
)
from onnx_genai_models._exporter import (
    DTYPE_MAP,
    _default_task_for_model,
    build_from_module,
    registry,
)
from onnx_genai_models.tasks import (
    CausalLMTask,
    MultiModalTask,
    Qwen3VLVisionLanguageTask,
    get_task,
)

# Minimal configs for each architecture. These are hand-crafted small configs
# that exercise each model class without needing to download from HuggingFace.
_TINY_HIDDEN = 64
_TINY_INTERMEDIATE = 128
_TINY_HEADS = 4
_TINY_KV_HEADS = 2
_TINY_HEAD_DIM = _TINY_HIDDEN // _TINY_HEADS
_TINY_LAYERS = 2
_TINY_VOCAB = 256


def _base_config(**overrides) -> ArchitectureConfig:
    defaults = dict(
        hidden_size=_TINY_HIDDEN,
        intermediate_size=_TINY_INTERMEDIATE,
        num_attention_heads=_TINY_HEADS,
        num_key_value_heads=_TINY_KV_HEADS,
        head_dim=_TINY_HEAD_DIM,
        num_hidden_layers=_TINY_LAYERS,
        vocab_size=_TINY_VOCAB,
        max_position_embeddings=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_type="default",
        rope_theta=10_000.0,
        pad_token_id=0,
    )
    defaults.update(overrides)
    return ArchitectureConfig(**defaults)


_LONGROPE_FACTORS = [1.0] * (int(_TINY_HEAD_DIM * 0.5) // 2)  # 4 factors for dim=8

# Each entry: (model_type, config_overrides)
_MODEL_CONFIGS: list[tuple[str, dict]] = [
    # === Text Generation (Llama-compatible) ===
    ("llama", {}),
    ("mistral", {}),
    ("qwen2", {}),
    ("cohere", {"tie_word_embeddings": True}),
    ("cohere2", {"tie_word_embeddings": True}),
    ("diffllama", {}),
    ("doge", {}),
    ("dots1", {}),
    ("exaone4", {}),
    ("glm", {"attn_qkv_bias": True, "attn_o_bias": True}),
    ("glm4", {"attn_qkv_bias": True, "attn_o_bias": True}),
    ("helium", {}),
    ("hunyuan_v1_dense", {}),
    ("llama4_text", {}),
    ("ministral", {}),
    ("ministral3", {}),
    ("nanochat", {"hidden_act": "relu2"}),
    ("olmo2", {"attn_qk_norm": True, "attn_qk_norm_full": True}),
    ("olmo3", {"attn_qk_norm": True, "attn_qk_norm_full": True}),
    ("qwen3_5_text", {}),
    (
        "qwen3_next",
        {
            "hidden_act": "silu",
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_hidden_layers": 4,
            "partial_rotary_factor": 0.25,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": True,
            "attn_output_gate": True,
            "attn_qk_norm": True,
        },
    ),
    ("solar_open", {}),
    ("stablelm", {"partial_rotary_factor": 0.25}),
    ("starcoder2", {"hidden_act": "gelu_pytorch_tanh", "tie_word_embeddings": True}),
    ("youtu", {"tie_word_embeddings": True}),
    # === Absolute positional embeddings (non-RoPE) ===
    ("gpt2", {"hidden_act": "gelu_new", "tie_word_embeddings": True}),
    ("opt", {"hidden_act": "relu", "tie_word_embeddings": True}),
    # === Text Generation (architecture-specific) ===
    ("gemma", {"attn_qkv_bias": True, "attn_o_bias": True}),
    ("gemma2", {"attn_qkv_bias": True, "attn_o_bias": True}),
    (
        "gemma3_text",
        {
            "attn_qk_norm": True,
            "rope_local_base_freq": 10_000.0,
            "layer_types": ["full_attention", "sliding_attention"],
        },
    ),
    ("granite", {}),
    ("olmo", {}),
    ("internlm2", {"attn_qkv_bias": True}),
    ("nemotron", {}),
    (
        "phi3",
        {
            "partial_rotary_factor": 0.5,
            "rope_type": "longrope",
            "rope_scaling": {
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            "original_max_position_embeddings": 128,
        },
    ),
    (
        "phi4mm",
        {
            "partial_rotary_factor": 0.5,
            "rope_type": "longrope",
            "rope_scaling": {
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            "original_max_position_embeddings": 128,
            "vision_lora": {"r": 4, "lora_alpha": 8},
            "speech_lora": {"r": 8, "lora_alpha": 16},
            # Vision config (SigLIP, tiny)
            "vision_hidden_size": 32,
            "vision_intermediate_size": 64,
            "vision_num_hidden_layers": 1,
            "vision_num_attention_heads": 2,
            "vision_image_size": 28,
            "vision_patch_size": 14,
            "vision_norm_eps": 1e-6,
            # Audio config (Conformer, tiny)
            "audio_attention_dim": 32,
            "audio_attention_heads": 2,
            "audio_num_blocks": 1,
            "audio_linear_units": 64,
            "audio_kernel_size": 3,
            "audio_input_size": 16,
            "audio_conv_channels": 32,
            "audio_t5_bias_max_distance": 10,
            "image_token_id": 200010,
        },
    ),
    ("qwen3", {"attn_qk_norm": True}),
    (
        "qwen3_5_text",
        {
            "partial_rotary_factor": 0.5,
            "layer_types": ["linear_attention", "full_attention"],
        },
    ),
    ("qwen3_5_vl_text", {"attn_qk_norm": True}),
    ("qwen3_vl_text", {"attn_qk_norm": True}),
    ("smollm3", {}),
    # === Mixture of Experts ===
    (
        "phimoe",
        {
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "partial_rotary_factor": 0.5,
            "rope_type": "longrope",
            "rope_scaling": {
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            "original_max_position_embeddings": 128,
        },
    ),
    ("granitemoe", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("mixtral", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("olmoe", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("qwen2_moe", {"num_local_experts": 4, "num_experts_per_tok": 2, "attn_qkv_bias": True}),
    ("qwen3_moe", {"num_local_experts": 4, "num_experts_per_tok": 2, "attn_qk_norm": True}),
    (
        "qwen3_5_moe",
        {
            "hidden_act": "silu",
            "layer_types": ["linear_attention", "full_attention"],
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        },
    ),
    # === ALiBi attention (Falcon, Bloom) ===
    ("falcon", {"attn_qkv_bias": True}),
    ("bloom", {"attn_qkv_bias": True}),
    # === Additional Llama-compatible aliases ===
    ("baichuan", {}),
    ("codegen2", {}),
    ("command_r", {}),
    # === DeepSeek (MLA + MoE) ===
    (
        "deepseek_v3",
        {
            "q_lora_rank": 32,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "n_group": 2,
            "topk_group": 1,
            "routed_scaling_factor": 2.5,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "first_k_dense_replace": 1,
            "n_shared_experts": 1,
            "rope_interleave": True,
            "rope_type": "yarn",
            "rope_scaling": {
                "factor": 4.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 128,
            },
        },
    ),
    (
        "deepseek_v2",
        {
            "q_lora_rank": 32,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "n_group": 2,
            "topk_group": 1,
            "routed_scaling_factor": 1.0,
            "scoring_func": "softmax",
            "topk_method": "group_limited_greedy",
            "first_k_dense_replace": 1,
            "n_shared_experts": 1,
        },
    ),
    (
        "deepseek_v2_moe",
        {
            "q_lora_rank": 32,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "n_group": 2,
            "topk_group": 1,
            "routed_scaling_factor": 1.0,
            "scoring_func": "softmax",
            "topk_method": "group_limited_greedy",
            "first_k_dense_replace": 1,
            "n_shared_experts": 1,
        },
    ),
    ("exaone", {}),
    # DeepSeek-V2 without MLA (standard attention + MoE, like OCR-2 LLM)
    (
        "deepseek_v2",
        {
            "qk_nope_head_dim": 0,
            "qk_rope_head_dim": 0,
            "v_head_dim": 0,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "n_group": 1,
            "topk_group": 1,
            "routed_scaling_factor": 1.0,
            "scoring_func": "softmax",
            "topk_method": "greedy",
            "first_k_dense_replace": 1,
            "n_shared_experts": 2,
        },
    ),
    ("minicpm", {}),
    ("minicpm3", {}),
    ("mistral3", {}),
    ("openelm", {}),
    ("persimmon", {}),
    ("yi", {}),
    ("zamba", {}),
    # === Architecture-specific (untested classes) ===
    ("chatglm", {}),
    ("ernie4_5", {}),
    (
        "gemma3",
        {
            "attn_qk_norm": True,
            "rope_local_base_freq": 10_000.0,
            "layer_types": ["full_attention", "sliding_attention"],
        },
    ),
    ("phi", {"partial_rotary_factor": 0.5}),
    (
        "phi3",
        {
            "partial_rotary_factor": 0.5,
            "rope_type": "longrope",
            "rope_scaling": {
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            "original_max_position_embeddings": 128,
        },
    ),
    ("phi3small", {"partial_rotary_factor": 0.5}),
    ("qwen", {}),
    # === MoE aliases ===
    ("arctic", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("dbrx", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("gptoss", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("jamba", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    ("jetmoe", {"num_local_experts": 4, "num_experts_per_tok": 2}),
]

_MODEL_PARAMS = [
    pytest.param(model_type, overrides, id=model_type)
    for model_type, overrides in _MODEL_CONFIGS
]


@pytest.mark.parametrize("model_type,config_overrides", _MODEL_PARAMS)
class TestBuildGraph:
    """Verify that each model type builds a valid ONNX graph."""

    def test_graph_builds_without_weights(self, model_type: str, config_overrides: dict):
        """Build a model graph from a tiny config and verify basic structure."""
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]

        # Basic structure checks
        assert model.graph is not None
        assert len(model.graph.inputs) > 0, "Model should have inputs"
        assert len(model.graph.outputs) > 0, "Model should have outputs"

        # Check expected inputs exist
        input_names = {inp.name for inp in model.graph.inputs}
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names

        # Check outputs include logits and KV cache
        output_names = {out.name for out in model.graph.outputs}
        assert "logits" in output_names

        # Check KV cache / hybrid cache outputs
        num_layers = config.num_hidden_layers
        layer_types = config.layer_types or []
        for i in range(num_layers):
            ltype = layer_types[i] if i < len(layer_types) else "full_attention"
            if ltype == "linear_attention":
                assert f"present.{i}.conv_state" in output_names, (
                    f"Missing present.{i}.conv_state"
                )
                assert f"present.{i}.recurrent_state" in output_names, (
                    f"Missing present.{i}.recurrent_state"
                )
            else:
                assert f"present.{i}.key" in output_names, f"Missing present.{i}.key"
                assert f"present.{i}.value" in output_names, f"Missing present.{i}.value"

    def test_graph_has_initializers(self, model_type: str, config_overrides: dict):
        """Verify the graph has initializers (parameters) even without weight values."""
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]

        init_names = list(model.graph.initializers)
        assert len(init_names) > 0, "Model should have initializers"

        # Check for expected parameter patterns
        has_embed = any("embed_tokens" in n for n in init_names)
        has_attn = any("self_attn" in n for n in init_names)
        has_mlp = any("mlp" in n or "expert" in n for n in init_names)
        assert has_embed, "Should have embedding parameters"
        assert has_attn, "Should have attention parameters"
        assert has_mlp, "Should have MLP parameters"


# === Encoder-only model configs ===
_ENCODER_MODEL_CONFIGS: list[tuple[str, dict]] = [
    ("bert", {"hidden_act": "gelu", "type_vocab_size": 2}),
    ("albert", {"hidden_act": "gelu", "type_vocab_size": 2}),
    ("camembert", {"hidden_act": "gelu", "type_vocab_size": 1}),
    ("deberta", {"hidden_act": "gelu", "type_vocab_size": 2}),
    ("deberta-v2", {"hidden_act": "gelu", "type_vocab_size": 2}),
    (
        "distilbert",
        {"hidden_act": "gelu", "type_vocab_size": 0, "max_position_embeddings": 64},
    ),
    ("electra", {"hidden_act": "gelu", "type_vocab_size": 2}),
    ("roberta", {"hidden_act": "gelu", "type_vocab_size": 1}),
    ("xlm-roberta", {"hidden_act": "gelu", "type_vocab_size": 1}),
    ("xlnet", {"hidden_act": "gelu", "type_vocab_size": 2}),
]

_ENCODER_MODEL_PARAMS = [
    pytest.param(model_type, overrides, id=model_type)
    for model_type, overrides in _ENCODER_MODEL_CONFIGS
]


@pytest.mark.parametrize("model_type,config_overrides", _ENCODER_MODEL_PARAMS)
class TestBuildEncoderGraph:
    """Verify that encoder-only model types build valid ONNX graphs."""

    def test_graph_builds_without_weights(self, model_type: str, config_overrides: dict):
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "token_type_ids" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "last_hidden_state" in output_names
        # No KV cache outputs for encoder-only models
        assert not any(n.startswith("present.") for n in output_names)

    def test_graph_has_initializers(self, model_type: str, config_overrides: dict):
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]

        init_names = list(model.graph.initializers)
        assert len(init_names) > 0
        has_embed = any("word_embeddings" in n for n in init_names)
        has_attn = any("self_attn" in n or "attention" in n for n in init_names)
        has_mlp = any("mlp" in n or "ffn" in n for n in init_names)
        assert has_embed, "Should have word embedding parameters"
        assert has_attn, "Should have attention parameters"
        assert has_mlp, "Should have MLP parameters"


# === Encoder-decoder model configs ===
_SEQ2SEQ_MODEL_CONFIGS: list[tuple[str, dict]] = [
    ("bart", {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64}),
    (
        "bigbird_pegasus",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    (
        "blenderbot",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    (
        "blenderbot-small",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    ("led", {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64}),
    ("longt5", {"hidden_act": "relu", "num_decoder_layers": 2}),
    (
        "m2m_100",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    ("marian", {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64}),
    ("mbart", {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64}),
    ("mt5", {"hidden_act": "relu", "num_decoder_layers": 2}),
    (
        "nllb_moe",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    (
        "pegasus",
        {"hidden_act": "relu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    ("plbart", {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64}),
    (
        "prophetnet",
        {"hidden_act": "gelu", "num_decoder_layers": 2, "max_position_embeddings": 64},
    ),
    ("t5", {"hidden_act": "relu", "num_decoder_layers": 2}),
]

_SEQ2SEQ_MODEL_PARAMS = [
    pytest.param(model_type, overrides, id=model_type)
    for model_type, overrides in _SEQ2SEQ_MODEL_CONFIGS
]


@pytest.mark.parametrize("model_type,config_overrides", _SEQ2SEQ_MODEL_PARAMS)
class TestBuildSeq2SeqGraph:
    """Verify that encoder-decoder model types build valid ONNX graphs."""

    def test_encoder_graph_builds(self, model_type: str, config_overrides: dict):
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["encoder"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "input_ids" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "last_hidden_state" in output_names

    def test_package_has_encoder_and_decoder(self, model_type: str, config_overrides: dict):
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)

        assert "encoder" in pkg
        assert "decoder" in pkg

        dec_outputs = {out.name for out in pkg["decoder"].graph.outputs}
        assert "logits" in dec_outputs


# === Vision model configs ===
_VISION_MODEL_CONFIGS: list[tuple[str, dict]] = [
    ("beit", {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3}),
    (
        "clip_vision_model",
        {"hidden_act": "quick_gelu", "image_size": 32, "patch_size": 8, "num_channels": 3},
    ),
    ("deit", {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3}),
    ("dinov2", {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3}),
    (
        "siglip_vision_model",
        {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3},
    ),
    ("swin", {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3}),
    ("vit", {"hidden_act": "gelu", "image_size": 32, "patch_size": 8, "num_channels": 3}),
]

_VISION_MODEL_PARAMS = [
    pytest.param(model_type, overrides, id=model_type)
    for model_type, overrides in _VISION_MODEL_CONFIGS
]


@pytest.mark.parametrize("model_type,config_overrides", _VISION_MODEL_PARAMS)
class TestBuildVisionGraph:
    """Verify that vision model types build valid ONNX graphs."""

    def test_graph_builds_without_weights(self, model_type: str, config_overrides: dict):
        config = _base_config(**config_overrides)
        model_cls = registry.get(model_type)
        module = model_cls(config)
        task_name = _default_task_for_model(model_type)
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "pixel_values" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "last_hidden_state" in output_names


class TestBuildGraphLoRA:
    """Verify LoRA-specific structure in Phi4MM graph."""

    def _phi4mm_config(self):
        return _base_config(
            partial_rotary_factor=0.5,
            rope_type="longrope",
            rope_scaling={
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            original_max_position_embeddings=128,
            vision_lora={"r": 4, "lora_alpha": 8},
            speech_lora={"r": 8, "lora_alpha": 16},
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            audio_attention_dim=32,
            audio_attention_heads=2,
            audio_num_blocks=1,
            audio_linear_units=64,
            audio_kernel_size=3,
            audio_input_size=16,
            audio_conv_channels=32,
            audio_t5_bias_max_distance=10,
            image_token_id=200010,
        )

    def test_lora_initializers_present(self):
        config = self._phi4mm_config()
        model_cls = registry.get("phi4mm")
        module = model_cls(config)
        task = CausalLMTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        init_names = list(model.graph.initializers)
        lora_names = [n for n in init_names if "lora" in n]
        assert len(lora_names) > 0, "Phi4MM should have LoRA initializers"

        # Each layer should have LoRA for q/k/v/o_proj and gate/up/down_proj
        # Each proj has lora_A and lora_B for both vision and speech adapters
        vision_a = [n for n in lora_names if "lora_A.vision" in n]
        vision_b = [n for n in lora_names if "lora_B.vision" in n]
        speech_a = [n for n in lora_names if "lora_A.speech" in n]
        speech_b = [n for n in lora_names if "lora_B.speech" in n]
        assert len(vision_a) > 0, "Should have vision lora_A"
        assert len(vision_b) > 0, "Should have vision lora_B"
        assert len(speech_a) > 0, "Should have speech lora_A"
        assert len(speech_b) > 0, "Should have speech lora_B"


class TestBuildGraphVisionLanguage:
    """Verify multimodal models build correctly."""

    def test_phi4mm_multimodal_graph(self):
        """Build Phi4MM with MultiModalTask and verify vision+audio inputs."""
        config = _base_config(
            partial_rotary_factor=0.5,
            rope_type="longrope",
            rope_scaling={
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            original_max_position_embeddings=128,
            vision_lora={"r": 4, "lora_alpha": 8},
            speech_lora={"r": 8, "lora_alpha": 16},
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            audio_attention_dim=32,
            audio_attention_heads=2,
            audio_num_blocks=1,
            audio_linear_units=64,
            audio_kernel_size=3,
            audio_input_size=16,
            audio_conv_channels=32,
            audio_t5_bias_max_distance=10,
            image_token_id=200010,
        )
        model_cls = registry.get("phi4mm")
        module = model_cls(config)
        task = MultiModalTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        input_names = {inp.name for inp in model.graph.inputs}
        assert "pixel_values" in input_names, "MultiModalTask should add pixel_values input"
        assert "audio_features" in input_names, (
            "MultiModalTask should add audio_features input"
        )
        assert "input_ids" in input_names
        assert "logits" in {out.name for out in model.graph.outputs}

        # Vision encoder initializers should be present in the graph
        init_names = list(model.graph.initializers)
        has_img_processor = any("img_processor" in n for n in init_names)
        has_img_projection = any("img_projection" in n for n in init_names)
        assert has_img_processor, "Should have SigLIP vision encoder initializers"
        assert has_img_projection, "Should have image projection initializers"

    def test_llava_vision_language_graph(self):
        """Build LLaVA with 3-model split and verify all components."""
        config = _base_config(
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            image_token_id=32000,
        )
        model_cls = registry.get("llava")
        module = model_cls(config)
        task_name = _default_task_for_model("llava")
        task = get_task(task_name)
        pkg = task.build(module, config)

        assert set(pkg.keys()) == {"decoder", "vision", "embedding"}

        decoder = pkg["decoder"]
        assert "inputs_embeds" in {i.name for i in decoder.graph.inputs}
        assert "logits" in {o.name for o in decoder.graph.outputs}

        vision = pkg["vision"]
        assert "pixel_values" in {i.name for i in vision.graph.inputs}
        assert "image_features" in {o.name for o in vision.graph.outputs}

        embed = pkg["embedding"]
        assert "input_ids" in {i.name for i in embed.graph.inputs}
        assert "inputs_embeds" in {o.name for o in embed.graph.outputs}

    def test_qwen2_5_vl_graph(self):
        """Build Qwen2.5-VL with its auto-detected 3-model task."""
        config = _base_config(
            attn_qkv_bias=True,
            mrope_section=[8, 12, 12],
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=2,
            vision_num_attention_heads=4,
            vision_patch_size=14,
            temporal_patch_size=2,
            vision_in_channels=3,
            vision_out_hidden_size=64,
            spatial_merge_size=2,
            fullatt_block_indexes=[1],
            image_token_id=151655,
        )
        model_cls = registry.get("qwen2_5_vl")
        module = model_cls(config)
        task_name = _default_task_for_model("qwen2_5_vl")
        task = get_task(task_name)
        pkg = task.build(module, config)

        # 3-model split: decoder, vision, embedding
        assert set(pkg.keys()) == {"decoder", "vision", "embedding"}

        # Decoder: inputs_embeds → logits + KV cache
        decoder = pkg["decoder"]
        assert "inputs_embeds" in {i.name for i in decoder.graph.inputs}
        assert "logits" in {o.name for o in decoder.graph.outputs}

        # Vision: pixel_values → image_features
        vision = pkg["vision"]
        assert "pixel_values" in {i.name for i in vision.graph.inputs}
        assert "image_features" in {o.name for o in vision.graph.outputs}

        # Embedding: input_ids + image_features → inputs_embeds
        embed = pkg["embedding"]
        assert "input_ids" in {i.name for i in embed.graph.inputs}
        assert "inputs_embeds" in {o.name for o in embed.graph.outputs}

    def test_qwen2_5_vl_text_graph(self):
        """Build Qwen2.5-VL text-only model."""
        config = _base_config(attn_qkv_bias=True, mrope_section=[8, 12, 12])
        model_cls = registry.get("qwen2_5_vl_text")
        module = model_cls(config)
        task_name = _default_task_for_model("qwen2_5_vl_text")
        task = get_task(task_name)
        pkg = task.build(module, config)
        model = pkg["model"]
        assert model.graph is not None
        assert "logits" in {out.name for out in model.graph.outputs}

    def test_qwen3_vl_graph(self):
        """Build Qwen3-VL with its auto-detected 3-model task."""
        config = _base_config(
            attn_qk_norm=True,
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=2,
            vision_num_attention_heads=4,
            vision_patch_size=16,
            temporal_patch_size=2,
            vision_in_channels=3,
            vision_out_hidden_size=64,
            spatial_merge_size=2,
            vision_num_position_embeddings=16,
            deepstack_visual_indexes=[0],
            image_token_id=151655,
            mrope_section=[8, 12, 12],
        )
        model_cls = registry.get("qwen3_vl")
        module = model_cls(config)
        task_name = _default_task_for_model("qwen3_vl")
        task = get_task(task_name)
        pkg = task.build(module, config)

        # 3-model split produces decoder, vision, embedding
        assert "decoder" in pkg
        assert "vision" in pkg
        assert "embedding" in pkg

        # Decoder should have logits output and inputs_embeds input
        decoder = pkg["decoder"]
        assert "logits" in {out.name for out in decoder.graph.outputs}
        assert "inputs_embeds" in {inp.name for inp in decoder.graph.inputs}

    def test_qwen35_vl_graph(self):
        """Build Qwen3.5-VL with its auto-detected 3-model task."""
        config = _base_config(
            attn_qk_norm=True,
            partial_rotary_factor=0.5,
            layer_types=["linear_attention", "full_attention"],
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=2,
            vision_num_attention_heads=4,
            vision_patch_size=16,
            temporal_patch_size=2,
            vision_in_channels=3,
            vision_out_hidden_size=64,
            spatial_merge_size=2,
            vision_num_position_embeddings=16,
            deepstack_visual_indexes=[0],
            image_token_id=248056,
            mrope_section=[8, 12, 12],
        )
        model_cls = registry.get("qwen3_5_vl")
        module = model_cls(config)
        task_name = _default_task_for_model("qwen3_5_vl")
        task = get_task(task_name)
        pkg = task.build(module, config)

        # 3-model split produces decoder, vision, embedding
        assert "decoder" in pkg
        assert "vision" in pkg
        assert "embedding" in pkg

        # Decoder should have logits output and inputs_embeds input
        decoder = pkg["decoder"]
        assert "logits" in {out.name for out in decoder.graph.outputs}
        assert "inputs_embeds" in {inp.name for inp in decoder.graph.inputs}

        # Verify hybrid cache: linear_attention layer gets conv_state/recurrent_state,
        # full_attention layer gets key/value
        output_names = {out.name for out in decoder.graph.outputs}
        assert "present.0.conv_state" in output_names
        assert "present.0.recurrent_state" in output_names
        assert "present.1.key" in output_names
        assert "present.1.value" in output_names

    def test_qwen3_vl_single_model_graph(self):
        """Build Qwen3-VL with single-model Qwen3VLVisionLanguageTask."""
        config = _base_config(
            attn_qk_norm=True,
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=2,
            vision_num_attention_heads=4,
            vision_patch_size=16,
            temporal_patch_size=2,
            vision_in_channels=3,
            vision_out_hidden_size=64,
            spatial_merge_size=2,
            vision_num_position_embeddings=16,
            deepstack_visual_indexes=[0],
            image_token_id=151655,
            mrope_section=[8, 12, 12],
        )
        model_cls = registry.get("qwen3_vl_single")
        module = model_cls(config)
        task = Qwen3VLVisionLanguageTask()
        pkg = task.build(module, config)
        model = pkg["model"]
        assert model.graph is not None
        assert "logits" in {out.name for out in model.graph.outputs}

    def test_gemma3_multimodal_graph(self):
        """Build Gemma3 multimodal model with 3-model split."""
        config = _base_config(
            attn_qk_norm=True,
            rope_local_base_freq=10_000.0,
            layer_types=["full_attention", "sliding_attention"],
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            mm_tokens_per_image=4,
            image_token_id=255999,
        )
        model_cls = registry.get("gemma3_multimodal")
        module = model_cls(config)
        task_name = _default_task_for_model("gemma3_multimodal")
        task = get_task(task_name)
        pkg = task.build(module, config)

        assert set(pkg.keys()) == {"decoder", "vision", "embedding"}
        assert "pixel_values" in {i.name for i in pkg["vision"].graph.inputs}
        assert "logits" in {o.name for o in pkg["decoder"].graph.outputs}

    def test_llava_aliases_build(self):
        """LLaVA aliases (llava_next, llava_onevision, video_llava, etc.) all build."""
        config = _base_config(
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            image_token_id=32000,
        )
        for model_type in (
            "llava_next",
            "llava_onevision",
            "video_llava",
            "chameleon",
            "florence2",
            "fuyu",
            "idefics2",
            "idefics3",
            "instructblip",
            "internvl2",
            "molmo",
            "paligemma",
            "pixtral",
        ):
            model_cls = registry.get(model_type)
            module = model_cls(config)
            task_name = _default_task_for_model(model_type)
            task = get_task(task_name)
            pkg = task.build(module, config)

            assert set(pkg.keys()) == {"decoder", "vision", "embedding"}, (
                f"{model_type} should produce 3 models"
            )
            assert "logits" in {o.name for o in pkg["decoder"].graph.outputs}, (
                f"{model_type} decoder missing logits"
            )
            assert "pixel_values" in {i.name for i in pkg["vision"].graph.inputs}, (
                f"{model_type} vision missing pixel_values"
            )

    def test_deepseek_ocr2_graph(self):
        """Build DeepSeek-OCR-2 with 3-model VL split."""
        config = _base_config(
            # LLM decoder: DeepSeek-V2 non-MLA + MoE
            qk_nope_head_dim=0,
            qk_rope_head_dim=0,
            v_head_dim=0,
            num_local_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=1.0,
            scoring_func="softmax",
            topk_method="greedy",
            first_k_dense_replace=1,
            n_shared_experts=2,
            image_token_id=100015,
        )
        model_cls = registry.get("deepseek_vl_v2")
        module = model_cls(config)
        task_name = _default_task_for_model("deepseek_vl_v2")
        task = get_task(task_name)
        pkg = task.build(module, config)

        assert set(pkg.keys()) == {"decoder", "vision", "embedding"}

        decoder = pkg["decoder"]
        assert "inputs_embeds" in {i.name for i in decoder.graph.inputs}
        assert "logits" in {o.name for o in decoder.graph.outputs}

        vision = pkg["vision"]
        assert "pixel_values" in {i.name for i in vision.graph.inputs}
        assert "image_features" in {o.name for o in vision.graph.outputs}

        embed = pkg["embedding"]
        assert "input_ids" in {i.name for i in embed.graph.inputs}
        assert "inputs_embeds" in {o.name for o in embed.graph.outputs}


class TestBuildGraphDtype:
    """Verify dtype casting for model initializers."""

    @pytest.mark.parametrize(
        "dtype_str,expected",
        [
            ("f16", "FLOAT16"),
            ("bf16", "BFLOAT16"),
        ],
    )
    def test_dtype_casts_float_initializers(self, dtype_str, expected):
        """Build with dtype and verify Parameter-derived initializers are cast."""
        config = _base_config()
        config.dtype = DTYPE_MAP[dtype_str]
        model_cls = registry.get("llama")
        module = model_cls(config)
        model = build_from_module(module, config)["model"]

        expected_dtype = ir.DataType[expected]
        for name, init in model.graph.initializers.items():
            if init.dtype == ir.DataType.INT64:
                continue
            # Lifted scalar constants (e.g. const_1.0_f32) stay f32
            if name.startswith("const_"):
                continue
            assert init.dtype == expected_dtype, (
                f"Initializer '{name}' dtype is {init.dtype}, expected {expected_dtype}"
            )


class TestBuildGraphMultiModal:
    """Verify Phi4MM builds with MultiModalTask (vision + audio)."""

    def test_phi4mm_multimodal_graph(self):
        """Build Phi4MM with MultiModalTask and verify audio + vision inputs."""
        config = _base_config(
            partial_rotary_factor=0.5,
            rope_type="longrope",
            rope_scaling={
                "short_factor": _LONGROPE_FACTORS,
                "long_factor": _LONGROPE_FACTORS,
            },
            original_max_position_embeddings=128,
            vision_lora={"r": 4, "lora_alpha": 8},
            speech_lora={"r": 8, "lora_alpha": 16},
            vision_hidden_size=32,
            vision_intermediate_size=64,
            vision_num_hidden_layers=1,
            vision_num_attention_heads=2,
            vision_image_size=28,
            vision_patch_size=14,
            vision_norm_eps=1e-6,
            audio_attention_dim=32,
            audio_attention_heads=2,
            audio_num_blocks=1,
            audio_linear_units=64,
            audio_kernel_size=3,
            audio_input_size=16,
            audio_conv_channels=32,
            audio_t5_bias_max_distance=10,
            image_token_id=200010,
            audio_token_id=200011,
        )
        model_cls = registry.get("phi4mm")
        module = model_cls(config)
        task = MultiModalTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        input_names = {inp.name for inp in model.graph.inputs}
        assert "pixel_values" in input_names, "MultiModalTask should add pixel_values input"
        assert "audio_features" in input_names, (
            "MultiModalTask should add audio_features input"
        )
        assert "input_ids" in input_names
        assert "logits" in {out.name for out in model.graph.outputs}

        # Both vision and audio encoder initializers should be present
        init_names = list(model.graph.initializers)
        has_img_processor = any("img_processor" in n for n in init_names)
        has_audio_encoder = any("audio_embed" in n for n in init_names)
        assert has_img_processor, "Should have SigLIP vision encoder initializers"
        assert has_audio_encoder, "Should have audio encoder initializers"


class TestBuildGraphWhisper:
    """Verify Whisper encoder-decoder builds with SpeechToTextTask."""

    def _whisper_config(self):
        from onnx_genai_models._configs import WhisperConfig

        return WhisperConfig(
            vocab_size=512,
            hidden_size=_TINY_HIDDEN,
            intermediate_size=_TINY_INTERMEDIATE,
            num_hidden_layers=_TINY_LAYERS,
            num_attention_heads=_TINY_HEADS,
            num_key_value_heads=_TINY_HEADS,
            head_dim=_TINY_HIDDEN // _TINY_HEADS,
            hidden_act="gelu",
            pad_token_id=0,
            tie_word_embeddings=True,
            attn_qkv_bias=True,
            attn_o_bias=True,
            encoder_layers=_TINY_LAYERS,
            encoder_attention_heads=_TINY_HEADS,
            encoder_ffn_dim=_TINY_INTERMEDIATE,
            num_mel_bins=16,
            max_source_positions=100,
            max_target_positions=50,
            scale_embedding=True,
        )

    def test_whisper_package_builds(self):
        """Build Whisper with SpeechToTextTask and verify encoder + decoder."""
        from onnx_genai_models._exporter import build_from_module
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
        from onnx_genai_models.tasks import SpeechToTextTask

        config = self._whisper_config()
        module = WhisperForConditionalGeneration(config)
        task = SpeechToTextTask()
        pkg = build_from_module(module, config, task=task)

        assert "encoder" in pkg
        assert "decoder" in pkg

    def test_whisper_encoder_io(self):
        """Verify encoder inputs/outputs."""
        from onnx_genai_models._exporter import build_from_module
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
        from onnx_genai_models.tasks import SpeechToTextTask

        config = self._whisper_config()
        module = WhisperForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechToTextTask())
        encoder = pkg["encoder"]

        input_names = {inp.name for inp in encoder.graph.inputs}
        output_names = {out.name for out in encoder.graph.outputs}
        assert "input_features" in input_names
        assert "encoder_hidden_states" in output_names

    def test_whisper_decoder_io(self):
        """Verify decoder inputs/outputs including KV cache."""
        from onnx_genai_models._exporter import build_from_module
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
        from onnx_genai_models.tasks import SpeechToTextTask

        config = self._whisper_config()
        module = WhisperForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechToTextTask())
        decoder = pkg["decoder"]

        input_names = {inp.name for inp in decoder.graph.inputs}
        output_names = {out.name for out in decoder.graph.outputs}

        assert "decoder_input_ids" in input_names
        assert "encoder_hidden_states" in input_names
        assert "position_ids" in input_names
        assert "logits" in output_names

        # KV cache inputs/outputs
        for i in range(_TINY_LAYERS):
            assert f"past_key_values.{i}.key" in input_names
            assert f"past_key_values.{i}.value" in input_names
            assert f"present.{i}.key" in output_names
            assert f"present.{i}.value" in output_names

    def test_whisper_encoder_has_initializers(self):
        """Verify encoder has conv and layer norm initializers."""
        from onnx_genai_models._exporter import build_from_module
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
        from onnx_genai_models.tasks import SpeechToTextTask

        config = self._whisper_config()
        module = WhisperForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechToTextTask())
        encoder = pkg["encoder"]

        init_names = list(encoder.graph.initializers)
        assert any("conv1" in n for n in init_names), "Should have conv1 initializers"
        assert any("conv2" in n for n in init_names), "Should have conv2 initializers"
        assert any("self_attn" in n for n in init_names), "Should have attention initializers"
        assert any("layer_norm" in n for n in init_names), "Should have LayerNorm initializer"

    def test_whisper_decoder_has_initializers(self):
        """Verify decoder has embedding, attention, cross-attention, and proj_out initializers."""
        from onnx_genai_models._exporter import build_from_module
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
        from onnx_genai_models.tasks import SpeechToTextTask

        config = self._whisper_config()
        module = WhisperForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechToTextTask())
        decoder = pkg["decoder"]

        init_names = list(decoder.graph.initializers)
        assert any("embed_tokens" in n for n in init_names), "Should have token embeddings"
        assert any("embed_positions" in n for n in init_names), (
            "Should have position embeddings"
        )
        assert any("self_attn" in n for n in init_names), "Should have self-attention"
        assert any("encoder_attn" in n for n in init_names), "Should have cross-attention"
        assert any("proj_out" in n for n in init_names), "Should have proj_out"

    def test_whisper_registry_lookup(self):
        """Verify whisper model_type is properly registered."""
        model_cls = registry.get("whisper")
        from onnx_genai_models.models.whisper import WhisperForConditionalGeneration

        assert model_cls is WhisperForConditionalGeneration


class TestBuildGraphQwen3ASR:
    """Verify Qwen3-ASR 3-model split with SpeechLanguageTask."""

    def _asr_config(self):
        return _base_config(
            attn_qk_norm=True,
            hidden_act="silu",
            mrope_section=[24, 20, 20],
            mrope_interleaved=True,
            audio=AudioConfig(
                d_model=64,
                encoder_layers=2,
                encoder_attention_heads=4,
                encoder_ffn_dim=128,
                num_mel_bins=128,
                max_source_positions=256,
                downsample_hidden_size=32,
                output_dim=64,
                audio_token_id=100,
            ),
        )

    def test_package_builds_3_models(self):
        """Build Qwen3-ASR and verify 3-model package."""
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
        from onnx_genai_models.tasks import SpeechLanguageTask

        config = self._asr_config()
        module = Qwen3ASRForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechLanguageTask())

        assert "audio_encoder" in pkg
        assert "embedding" in pkg
        assert "decoder" in pkg

    def test_audio_encoder_io(self):
        """Verify audio encoder inputs/outputs."""
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
        from onnx_genai_models.tasks import SpeechLanguageTask

        config = self._asr_config()
        module = Qwen3ASRForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechLanguageTask())
        encoder = pkg["audio_encoder"]

        input_names = {inp.name for inp in encoder.graph.inputs}
        assert "input_features" in input_names

        output_names = {out.name for out in encoder.graph.outputs}
        assert "audio_features" in output_names

    def test_embedding_io(self):
        """Verify embedding model inputs/outputs."""
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
        from onnx_genai_models.tasks import SpeechLanguageTask

        config = self._asr_config()
        module = Qwen3ASRForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechLanguageTask())
        embedding = pkg["embedding"]

        input_names = {inp.name for inp in embedding.graph.inputs}
        assert "input_ids" in input_names
        assert "audio_features" in input_names

        output_names = {out.name for out in embedding.graph.outputs}
        assert "inputs_embeds" in output_names

    def test_decoder_io(self):
        """Verify decoder has MRoPE position_ids and KV cache."""
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
        from onnx_genai_models.tasks import SpeechLanguageTask

        config = self._asr_config()
        module = Qwen3ASRForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechLanguageTask())
        decoder = pkg["decoder"]

        input_names = {inp.name for inp in decoder.graph.inputs}
        assert "inputs_embeds" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names

        output_names = {out.name for out in decoder.graph.outputs}
        assert "logits" in output_names
        assert "present.0.key" in output_names
        assert "present.0.value" in output_names

    def test_registry_lookup(self):
        """Verify qwen3_asr is registered with speech-language task."""
        model_cls = registry.get("qwen3_asr")
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )

        assert model_cls is Qwen3ASRForConditionalGeneration
        assert _default_task_for_model("qwen3_asr") == "speech-language"

    def test_3model_pipeline_runs_with_ort(self):
        """Run audio_encoder → embedding with ORT.

        Guards against audio token count mismatches: the number of
        AUDIO_TOKEN_ID positions in input_ids must equal the number of
        audio feature rows from the encoder, otherwise the embedding
        Gather goes out of bounds.
        """
        import numpy as np

        from onnx_genai_models._testing.ort_inference import (
            OnnxModelSession,
        )
        from onnx_genai_models.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
        from onnx_genai_models.rewrite_rules._testing_utils import (
            fill_random_weights,
        )
        from onnx_genai_models.tasks import SpeechLanguageTask

        config = self._asr_config()
        module = Qwen3ASRForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=SpeechLanguageTask())

        for model in pkg.values():
            fill_random_weights(model)

        # Step 1: Audio encoder — random mel input
        enc_sess = OnnxModelSession(pkg["audio_encoder"])
        mel = np.random.randn(1, config.audio.num_mel_bins, 100).astype(np.float32)
        enc_out = enc_sess.run({"input_features": mel})
        audio_features = enc_out["audio_features"]
        num_audio_tokens = audio_features.shape[1]
        # Flatten to 2D: (num_audio_tokens, output_dim)
        audio_features_2d = audio_features.reshape(-1, audio_features.shape[-1])
        enc_sess.close()

        # Step 2: Embedding — mix text + audio tokens
        # Build input_ids with exactly num_audio_tokens audio pad tokens
        # Use the config's audio_token_id (must be within vocab_size)
        audio_token_id = config.audio.audio_token_id
        prefix = [1, 2, 3]  # mock system/user tokens
        suffix = [4, 5]  # mock footer tokens
        input_ids = np.array(
            [prefix + [audio_token_id] * num_audio_tokens + suffix],
            dtype=np.int64,
        )

        embed_sess = OnnxModelSession(pkg["embedding"])
        embed_out = embed_sess.run(
            {
                "input_ids": input_ids,
                "audio_features": audio_features_2d,
            }
        )
        inputs_embeds = embed_out["inputs_embeds"]
        embed_sess.close()

        seq_len = inputs_embeds.shape[1]
        assert seq_len == input_ids.shape[1]
        assert inputs_embeds.shape[2] == config.hidden_size

        # Step 3: Decoder — single forward pass with MRoPE
        decoder_sess = OnnxModelSession(pkg["decoder"])
        past_kv = {}
        for i in range(config.num_hidden_layers):
            past_kv[f"past_key_values.{i}.key"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )
            past_kv[f"past_key_values.{i}.value"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )

        pos = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
        # MRoPE: (3, 1, seq_len)
        position_ids = np.stack([pos, pos, pos])

        dec_out = decoder_sess.run(
            {
                "inputs_embeds": inputs_embeds,
                "attention_mask": np.ones((1, seq_len), dtype=np.int64),
                "position_ids": position_ids,
                **past_kv,
            }
        )
        decoder_sess.close()

        logits = dec_out["logits"]
        assert logits.shape[0] == 1
        assert logits.shape[1] == seq_len


class TestBuildGraphQwen3TTS:
    """Verify Qwen3-TTS 4-model split with TTSTask."""

    def _tts_config(self):
        """Tiny config mimicking 0.6B: hidden_size=64 but text_hidden_size=128."""
        return _base_config(
            attn_qk_norm=True,
            hidden_act="silu",
            rope_scaling={
                "rope_type": "default",
                "mrope_section": [24, 20, 20],
            },
            mrope_interleaved=True,
            tts=TTSConfig(
                text_hidden_size=_TINY_INTERMEDIATE,  # 128 (larger than hidden)
                text_vocab_size=_TINY_VOCAB,
                num_code_groups=4,  # Fewer groups for testing
                code_predictor=CodePredictorConfig(
                    hidden_size=_TINY_HIDDEN,
                    intermediate_size=_TINY_INTERMEDIATE,
                    num_hidden_layers=2,
                    num_attention_heads=_TINY_HEADS,
                    num_key_value_heads=_TINY_KV_HEADS,
                    head_dim=_TINY_HEAD_DIM,
                    vocab_size=_TINY_VOCAB,
                    num_code_groups=4,
                ),
                speaker_encoder=SpeakerEncoderConfig(
                    mel_dim=32,
                    enc_dim=_TINY_HIDDEN,
                    enc_channels=[16, 16, 16, 16, 48],
                    enc_kernel_sizes=[5, 3, 3, 3, 1],
                    enc_dilations=[1, 2, 3, 4, 1],
                    enc_attention_channels=16,
                    enc_res2net_scale=2,
                    enc_se_channels=16,
                ),
            ),
        )

    def test_package_builds_4_models(self):
        """Build Qwen3-TTS and verify 4-model package."""
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )
        from onnx_genai_models.tasks import TTSTask

        config = self._tts_config()
        module = Qwen3TTSForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=TTSTask())

        assert "talker" in pkg
        assert "code_predictor" in pkg
        assert "embedding" in pkg
        assert "speaker_encoder" in pkg

    def test_talker_io(self):
        """Verify talker has inputs_embeds, logits, last_hidden_state, KV cache."""
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )
        from onnx_genai_models.tasks import TTSTask

        config = self._tts_config()
        module = Qwen3TTSForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=TTSTask())
        talker = pkg["talker"]

        input_names = {inp.name for inp in talker.graph.inputs}
        assert "inputs_embeds" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names
        assert "past_key_values.0.key" in input_names

        output_names = {out.name for out in talker.graph.outputs}
        assert "logits" in output_names
        assert "last_hidden_state" in output_names
        assert "present.0.key" in output_names

    def test_code_predictor_io(self):
        """Verify code predictor takes inputs_embeds and step_index."""
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )
        from onnx_genai_models.tasks import TTSTask

        config = self._tts_config()
        module = Qwen3TTSForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=TTSTask())
        cp = pkg["code_predictor"]

        input_names = {inp.name for inp in cp.graph.inputs}
        assert "inputs_embeds" in input_names
        assert "step_index" in input_names
        assert "position_ids" in input_names
        assert "attention_mask" in input_names

        output_names = {out.name for out in cp.graph.outputs}
        assert "logits" in output_names

        # Verify 2D position_ids (1D RoPE, not 3D MRoPE)
        pos_input = next(i for i in cp.graph.inputs if i.name == "position_ids")
        assert len(pos_input.shape) == 2  # (batch, seq_len)

    def test_embedding_io(self):
        """Verify embedding model takes text_ids + codec_ids."""
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )
        from onnx_genai_models.tasks import TTSTask

        config = self._tts_config()
        module = Qwen3TTSForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=TTSTask())
        embedding = pkg["embedding"]

        input_names = {inp.name for inp in embedding.graph.inputs}
        assert "text_ids" in input_names
        assert "codec_ids" in input_names

        output_names = {out.name for out in embedding.graph.outputs}
        assert "text_embeds" in output_names
        assert "codec_embeds" in output_names

    def test_speaker_encoder_io(self):
        """Verify speaker encoder takes mel_input."""
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )
        from onnx_genai_models.tasks import TTSTask

        config = self._tts_config()
        module = Qwen3TTSForConditionalGeneration(config)
        pkg = build_from_module(module, config, task=TTSTask())
        se = pkg["speaker_encoder"]

        input_names = {inp.name for inp in se.graph.inputs}
        assert "mel_input" in input_names

        output_names = {out.name for out in se.graph.outputs}
        assert "speaker_embedding" in output_names

    def test_registry_lookup(self):
        """Verify qwen3_tts is registered with tts task."""
        model_cls = registry.get("qwen3_tts")
        from onnx_genai_models.models.qwen3_tts import (
            Qwen3TTSForConditionalGeneration,
        )

        assert model_cls is Qwen3TTSForConditionalGeneration
        assert _default_task_for_model("qwen3_tts") == "tts"


class TestBuildVAEGraph:
    """Verify VAE (AutoencoderKL) graph construction."""

    def _vae_config(self):
        from onnx_genai_models._diffusers_configs import VAEConfig

        return VAEConfig(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(32, 64),
            layers_per_block=1,
            norm_num_groups=32,
            act_fn="silu",
            mid_block_add_attention=True,
            use_quant_conv=True,
            use_post_quant_conv=True,
        )

    def test_decoder_graph_builds(self):
        from onnx_genai_models.models.vae import AutoencoderKLModel
        from onnx_genai_models.tasks import VAETask

        config = self._vae_config()
        module = AutoencoderKLModel(config)
        task = VAETask()
        pkg = task.build(module, config)
        model = pkg["decoder"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "latent_sample" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "sample" in output_names

    def test_package_has_encoder_and_decoder(self):
        from onnx_genai_models.models.vae import AutoencoderKLModel
        from onnx_genai_models.tasks import VAETask

        config = self._vae_config()
        module = AutoencoderKLModel(config)
        task = VAETask()
        pkg = task.build(module, config)

        assert "encoder" in pkg
        assert "decoder" in pkg

        # Encoder: sample → latent_dist
        enc_inputs = {inp.name for inp in pkg["encoder"].graph.inputs}
        enc_outputs = {out.name for out in pkg["encoder"].graph.outputs}
        assert "sample" in enc_inputs
        assert "latent_dist" in enc_outputs

        # Decoder: latent_sample → sample
        dec_inputs = {inp.name for inp in pkg["decoder"].graph.inputs}
        dec_outputs = {out.name for out in pkg["decoder"].graph.outputs}
        assert "latent_sample" in dec_inputs
        assert "sample" in dec_outputs

    def test_decoder_has_initializers(self):
        from onnx_genai_models.models.vae import AutoencoderKLModel
        from onnx_genai_models.tasks import VAETask

        config = self._vae_config()
        module = AutoencoderKLModel(config)
        task = VAETask()
        pkg = task.build(module, config)
        model = pkg["decoder"]

        init_names = list(model.graph.initializers)
        assert len(init_names) > 0
        has_conv = any("conv" in n for n in init_names)
        has_norm = any("norm" in n for n in init_names)
        assert has_conv, "Should have conv initializers"
        assert has_norm, "Should have norm initializers"


class TestBuildAudioGraph:
    """Verify audio encoder-only models build valid ONNX graphs."""

    def test_wav2vec2_graph_builds(self):
        from onnx_genai_models.models.wav2vec2 import Wav2Vec2Model
        from onnx_genai_models.tasks import AudioFeatureExtractionTask

        config = _base_config()
        module = Wav2Vec2Model(config)
        task = AudioFeatureExtractionTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "input_values" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "last_hidden_state" in output_names

    def test_wav2vec2_has_initializers(self):
        from onnx_genai_models.models.wav2vec2 import Wav2Vec2Model
        from onnx_genai_models.tasks import AudioFeatureExtractionTask

        config = _base_config()
        module = Wav2Vec2Model(config)
        task = AudioFeatureExtractionTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        init_names = list(model.graph.initializers)
        has_feature_extractor = any("feature_extractor" in n for n in init_names)
        has_attention = any("attention" in n for n in init_names)
        assert has_feature_extractor, "Should have feature extractor initializers"
        assert has_attention, "Should have attention initializers"

    def test_audio_aliases_build(self):
        """Audio model aliases (hubert, wavlm, musicgen, etc.) all build."""
        from onnx_genai_models.tasks import AudioFeatureExtractionTask

        config = _base_config()
        task = AudioFeatureExtractionTask()
        for model_type in ("hubert", "wavlm", "musicgen", "seamless_m4t", "speecht5"):
            model_cls = registry.get(model_type)
            module = model_cls(config)
            pkg = task.build(module, config)
            model = pkg["model"]
            assert model.graph is not None, f"{model_type} graph should build"

            input_names = {inp.name for inp in model.graph.inputs}
            assert "input_values" in input_names, f"{model_type} missing input_values"

            output_names = {out.name for out in model.graph.outputs}
            assert "last_hidden_state" in output_names, (
                f"{model_type} missing last_hidden_state"
            )

            init_names = list(model.graph.initializers)
            assert len(init_names) > 0, f"{model_type} should have initializers"


class TestBuildUNetGraph:
    """Verify UNet2DConditionModel graph construction."""

    def _unet_config(self):
        from onnx_genai_models._diffusers_configs import UNet2DConfig

        return UNet2DConfig(
            in_channels=4,
            out_channels=4,
            block_out_channels=(32, 64),
            layers_per_block=1,
            norm_num_groups=32,
            cross_attention_dim=32,
            attention_head_dim=8,
        )

    def test_unet_graph_builds(self):
        from onnx_genai_models.models.unet import UNet2DConditionModel
        from onnx_genai_models.tasks import DenoisingTask

        config = self._unet_config()
        module = UNet2DConditionModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "noise_pred" in output_names

    def test_unet_has_initializers(self):
        from onnx_genai_models.models.unet import UNet2DConditionModel
        from onnx_genai_models.tasks import DenoisingTask

        config = self._unet_config()
        module = UNet2DConditionModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        init_names = list(model.graph.initializers)
        assert len(init_names) > 0
        has_time_emb = any("time_embedding" in n for n in init_names)
        has_conv = any("conv" in n for n in init_names)
        has_mid = any("mid_block" in n for n in init_names)
        assert has_time_emb, "Should have time embedding initializers"
        assert has_conv, "Should have conv initializers"
        assert has_mid, "Should have mid block initializers"


class TestBuildDiTGraph:
    """Verify DiT transformer denoiser graph construction."""

    def test_dit_graph_builds(self):
        from onnx_genai_models.models.dit import DiTConfig, DiTTransformer2DModel
        from onnx_genai_models.tasks import DenoisingTask

        config = DiTConfig(
            in_channels=4,
            out_channels=4,
            patch_size=2,
            hidden_size=64,
            num_layers=2,
            num_attention_heads=4,
            cross_attention_dim=32,
            caption_channels=32,
            sample_size=8,
        )
        module = DiTTransformer2DModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "noise_pred" in output_names


class TestBuildControlNetGraph:
    """Verify ControlNet model graph construction."""

    def test_controlnet_graph_builds(self):
        from onnx_genai_models.models.controlnet import ControlNetConfig, ControlNetModel
        from onnx_genai_models.tasks import ControlNetTask

        config = ControlNetConfig(
            in_channels=4,
            conditioning_channels=3,
            block_out_channels=(32, 64),
            layers_per_block=1,
            norm_num_groups=32,
            cross_attention_dim=32,
            attention_head_dim=8,
        )
        module = ControlNetModel(config)
        task = ControlNetTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names
        assert "controlnet_cond" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "mid_block_res" in output_names
        down_res = [n for n in output_names if n.startswith("down_block_res_")]
        assert len(down_res) > 0, "Should have down block residual outputs"


class TestBuildVideoVAEGraph:
    """Verify Video VAE (3D autoencoder) graph construction."""

    def test_video_decoder_graph_builds(self):
        from onnx_genai_models.models.video_vae import VideoAutoencoderModel, VideoVAEConfig
        from onnx_genai_models.tasks import VAETask

        config = VideoVAEConfig(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(32, 64),
            layers_per_block=1,
            norm_num_groups=32,
        )
        module = VideoAutoencoderModel(config)
        task = VAETask()
        pkg = task.build(module, config)
        model = pkg["decoder"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "latent_sample" in input_names

        output_names = {out.name for out in model.graph.outputs}
        assert "sample" in output_names

        init_names = list(model.graph.initializers)
        assert len(init_names) > 0
        has_conv = any("conv" in n for n in init_names)
        assert has_conv, "Should have 3D conv initializers"


class TestBuildSD3Graph:
    """Verify SD3 (MMDiT) transformer denoiser graph construction."""

    def test_sd3_graph_builds(self):
        from onnx_genai_models.models.flux_sd3 import SD3Config, SD3Transformer2DModel
        from onnx_genai_models.tasks import DenoisingTask

        config = SD3Config(
            in_channels=4,
            out_channels=4,
            patch_size=2,
            hidden_size=64,
            num_layers=2,
            num_attention_heads=4,
            joint_attention_dim=32,
            caption_projection_dim=32,
            cross_attention_dim=32,
            sample_size=8,
        )
        module = SD3Transformer2DModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names
        assert "noise_pred" in {out.name for out in model.graph.outputs}


class TestBuildFluxGraph:
    """Verify Flux transformer denoiser graph construction."""

    def test_flux_graph_builds(self):
        from onnx_genai_models.models.flux_sd3 import FluxConfig, FluxTransformer2DModel
        from onnx_genai_models.tasks import DenoisingTask

        config = FluxConfig(
            in_channels=4,
            out_channels=4,
            patch_size=2,
            hidden_size=64,
            num_layers=1,
            num_single_layers=2,
            num_attention_heads=4,
            joint_attention_dim=32,
            cross_attention_dim=32,
            sample_size=8,
        )
        module = FluxTransformer2DModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names
        assert "noise_pred" in {out.name for out in model.graph.outputs}


class TestBuildAdapterGraph:
    """Verify T2I-Adapter and IP-Adapter graph construction."""

    def test_t2i_adapter_graph_builds(self):
        from onnx_genai_models.models.adapters import T2IAdapterConfig, T2IAdapterModel
        from onnx_genai_models.tasks import AdapterTask

        config = T2IAdapterConfig(in_channels=3, channels=(32, 64), num_res_blocks=1)
        module = T2IAdapterModel(config)
        task = AdapterTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "condition" in input_names
        output_names = {out.name for out in model.graph.outputs}
        assert any(n.startswith("feature_") for n in output_names)

    def test_ip_adapter_graph_builds(self):
        from onnx_genai_models.models.adapters import IPAdapterConfig, IPAdapterModel
        from onnx_genai_models.tasks import AdapterTask

        config = IPAdapterConfig(image_embed_dim=32, cross_attention_dim=64, num_tokens=4)
        module = IPAdapterModel(config)
        task = AdapterTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "image_embeds" in input_names
        output_names = {out.name for out in model.graph.outputs}
        assert "adapter_output" in output_names


class TestBuildQwenImageGraph:
    """Verify QwenImage transformer denoiser graph construction."""

    def test_qwen_image_transformer_graph_builds(self):
        from onnx_genai_models._diffusers_configs import QwenImageConfig
        from onnx_genai_models.models.qwen_image import QwenImageTransformer2DModel
        from onnx_genai_models.tasks import DenoisingTask

        config = QwenImageConfig(
            in_channels=4,
            out_channels=4,
            patch_size=2,
            num_layers=2,
            attention_head_dim=32,
            num_attention_heads=2,
            joint_attention_dim=64,
            cross_attention_dim=64,
        )
        module = QwenImageTransformer2DModel(config)
        task = DenoisingTask()
        pkg = task.build(module, config)
        model = pkg["model"]

        assert model.graph is not None
        input_names = {inp.name for inp in model.graph.inputs}
        assert "sample" in input_names
        assert "timestep" in input_names
        assert "encoder_hidden_states" in input_names
        assert "noise_pred" in {out.name for out in model.graph.outputs}

    def test_qwen_image_vae_encoder_decoder_graphs_build(self):
        from onnx_genai_models._diffusers_configs import QwenImageVAEConfig
        from onnx_genai_models.models.qwen_image_vae import AutoencoderKLQwenImageModel
        from onnx_genai_models.tasks import QwenImageVAETask

        config = QwenImageVAEConfig(
            base_dim=8,
            z_dim=4,
            dim_mult=(1, 2),
            num_res_blocks=1,
            temperal_downsample=(False,),
        )
        module = AutoencoderKLQwenImageModel(config)
        task = QwenImageVAETask()
        pkg = task.build(module, config)

        enc = pkg["encoder"]
        assert enc.graph is not None
        assert "sample" in {inp.name for inp in enc.graph.inputs}
        assert "latent_dist" in {out.name for out in enc.graph.outputs}

        dec = pkg["decoder"]
        assert dec.graph is not None
        assert "latent_sample" in {inp.name for inp in dec.graph.inputs}
        assert "sample" in {out.name for out in dec.graph.outputs}


class TestBuildCodecGraph:
    """Verify codec tokenizer (Qwen3-TTS-Tokenizer-12Hz) graph construction."""

    @staticmethod
    def _codec_config():
        from onnx_genai_models._configs import (
            ArchitectureConfig,
            CodecDecoderConfig,
            CodecEncoderConfig,
        )

        return ArchitectureConfig(
            # Use decoder's transformer dims as top-level (from exporter)
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            intermediate_size=64,
            vocab_size=256,
            max_position_embeddings=128,
            rms_norm_eps=1e-5,
            codec_decoder=CodecDecoderConfig(
                codebook_dim=32,
                codebook_size=64,
                latent_dim=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=8,
                rms_norm_eps=1e-5,
                rope_theta=10000.0,
                max_position_embeddings=128,
                decoder_dim=96,
                num_quantizers=4,
                upsample_rates=[2, 2, 2, 2],
                upsampling_ratios=[2, 2],
            ),
            codec_encoder=CodecEncoderConfig(
                codebook_dim=16,
                codebook_size=64,
                hidden_size=32,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=8,
                rope_theta=10000.0,
                max_position_embeddings=128,
                num_quantizers=8,
                num_semantic_quantizers=1,
            ),
        )

    def test_package_builds_2_models(self):
        """Build codec tokenizer and verify 2-model package."""
        from onnx_genai_models.models.qwen3_tts_tokenizer import (
            Qwen3TTSTokenizerV2Model,
        )
        from onnx_genai_models.tasks import CodecTask

        config = self._codec_config()
        module = Qwen3TTSTokenizerV2Model(config)
        pkg = build_from_module(module, config, task=CodecTask())

        assert "decoder" in pkg
        assert "encoder" in pkg

    def test_decoder_io(self):
        """Verify decoder: codes → waveform."""
        from onnx_genai_models.models.qwen3_tts_tokenizer import (
            Qwen3TTSTokenizerV2Model,
        )
        from onnx_genai_models.tasks import CodecTask

        config = self._codec_config()
        module = Qwen3TTSTokenizerV2Model(config)
        pkg = build_from_module(module, config, task=CodecTask())
        decoder = pkg["decoder"]

        input_names = {inp.name for inp in decoder.graph.inputs}
        assert "codes" in input_names

        output_names = {out.name for out in decoder.graph.outputs}
        assert "waveform" in output_names

    def test_encoder_io(self):
        """Verify encoder: waveform → codes."""
        from onnx_genai_models.models.qwen3_tts_tokenizer import (
            Qwen3TTSTokenizerV2Model,
        )
        from onnx_genai_models.tasks import CodecTask

        config = self._codec_config()
        module = Qwen3TTSTokenizerV2Model(config)
        pkg = build_from_module(module, config, task=CodecTask())
        encoder = pkg["encoder"]

        input_names = {inp.name for inp in encoder.graph.inputs}
        assert "waveform" in input_names

        output_names = {out.name for out in encoder.graph.outputs}
        assert "codes" in output_names

    def test_registry_lookup(self):
        """Verify qwen3_tts_tokenizer_12hz is registered with codec task."""
        model_cls = registry.get("qwen3_tts_tokenizer_12hz")
        from onnx_genai_models.models.qwen3_tts_tokenizer import (
            Qwen3TTSTokenizerV2Model,
        )

        assert model_cls is Qwen3TTSTokenizerV2Model
        assert _default_task_for_model("qwen3_tts_tokenizer_12hz") == "codec"
