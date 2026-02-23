# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters

# https://github.com/huggingface/transformers/blob/3e975acc8bf6d029ec0a54b1c5d0691489dfb051/src/transformers/models/auto/configuration_auto.py#L36
SUPPORTED_ARCHITECTURES = {
    "albert",
    "arctic",
    "baichuan",
    "bart",
    "beit",
    "bert",
    "bigbird_pegasus",
    "blenderbot",
    "blenderbot-small",
    "bloom",
    "camembert",
    "chameleon",
    "chatglm",
    "clip_vision_model",
    "codegen2",
    "cohere",
    "cohere2",
    "command_r",
    "dbrx",
    "deberta",
    "deberta-v2",
    "deepseek_v2",
    "deepseek_v2_moe",
    "deepseek_v3",
    "deit",
    "diffllama",
    "dinov2",
    "distilbert",
    "doge",
    "dots1",
    "electra",
    "ernie4_5",
    "exaone",
    "exaone4",
    "falcon",
    "florence2",
    "fuyu",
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
    "idefics2",
    "idefics3",
    "instructblip",
    "internlm2",
    "internvl2",
    "jamba",
    "jetmoe",
    "led",
    "llama",
    "llama4_text",
    "llava",
    "llava_next",
    "llava_onevision",
    "longt5",
    "m2m_100",
    "marian",
    "mbart",
    "minicpm",
    "minicpm3",
    "ministral",
    "ministral3",
    "mistral",
    "mistral3",
    "mixtral",
    "molmo",
    "mt5",
    "musicgen",
    "nanochat",
    "nemotron",
    "nllb_moe",
    "olmo",
    "olmo2",
    "olmo3",
    "olmoe",
    "openelm",
    "opt",
    "paligemma",
    "pegasus",
    "persimmon",
    "phi",
    "phi3",
    "phi3small",
    "phi3v",
    "phi4mm",
    "phimoe",
    "pixtral",
    "plbart",
    "prophetnet",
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
    "seamless_m4t",
    "siglip_vision_model",
    "smollm3",
    "solar_open",
    "stablelm",
    "speecht5",
    "starcoder2",
    "swin",
    "t5",
    "video_llava",
    "vit",
    "wav2vec2",
    "wavlm",
    "whisper",
    "xlm-roberta",
    "xlnet",
    "yi",
    "youtu",
    "zamba",
}


DEFAULT_INT = -42


def _nested_rope_theta(rope_scaling: dict, key: str) -> float | None:
    """Extract rope_theta from a nested rope_scaling dict (e.g. Gemma3)."""
    sub = rope_scaling.get(key)
    if isinstance(sub, dict):
        return sub.get("rope_theta")
    return None


def _nested_rope_type(rope_scaling: dict, key: str) -> str | None:
    """Extract rope_type from a nested rope_scaling dict (e.g. Gemma3)."""
    sub = rope_scaling.get(key)
    if isinstance(sub, dict):
        return sub.get("rope_type")
    return None


def _normalize_rope_scaling(rope_scaling: dict) -> dict:
    """Flatten nested rope_scaling dicts (e.g. Gemma3).

    Gemma3 stores per-attention-type configs::

        {"full_attention": {"rope_type": "linear", "factor": 8.0, ...},
         "sliding_attention": {"rope_type": "default", ...}}

    This normalizes to the ``full_attention`` sub-dict so downstream
    code (e.g. ``LinearRope``) can find ``rope_scaling["factor"]``.
    """
    if not rope_scaling:
        return rope_scaling
    if "full_attention" in rope_scaling and isinstance(rope_scaling["full_attention"], dict):
        return rope_scaling["full_attention"]
    return rope_scaling


@dataclasses.dataclass
class BaseModelConfig:
    """Base configuration shared by all model architectures.

    Contains the minimal set of fields needed by the task/exporter
    infrastructure (KV cache shapes, dtype casting, etc.).
    """

    vocab_size: int = DEFAULT_INT
    hidden_size: int = DEFAULT_INT
    intermediate_size: int = DEFAULT_INT
    num_hidden_layers: int = DEFAULT_INT
    num_attention_heads: int = DEFAULT_INT
    num_key_value_heads: int = DEFAULT_INT
    head_dim: int = DEFAULT_INT
    hidden_act: str | None = None
    pad_token_id: int = DEFAULT_INT
    tie_word_embeddings: bool = False
    attn_qkv_bias: bool = False
    attn_o_bias: bool = False

    # Model dtype (from HF config torch_dtype)
    dtype: ir.DataType = ir.DataType.FLOAT


@dataclasses.dataclass
class ArchitectureConfig(BaseModelConfig):
    """Configuration for decoder-only model architectures."""

    max_position_embeddings: int = DEFAULT_INT

    # attention config
    layer_types: list[str] | None = None
    sliding_window: int | None = None

    rms_norm_eps: float = 1e-6

    # Rotary embedding config
    rope_type: str = "default"
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = None
    partial_rotary_factor: float = 1.0
    rope_local_base_freq: float | None = None
    original_max_position_embeddings: int | None = None

    attn_qk_norm: bool = False
    attn_qk_norm_full: bool = False
    mlp_bias: bool = False

    # Encoder-specific config
    type_vocab_size: int = 0

    # Encoder-decoder config
    num_decoder_layers: int | None = None
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128

    # MoE config
    num_local_experts: int | None = None
    num_experts_per_tok: int | None = None

    # Vision config (for multimodal models)
    vision_hidden_size: int | None = None
    vision_intermediate_size: int | None = None
    vision_num_hidden_layers: int | None = None
    vision_num_attention_heads: int | None = None
    vision_image_size: int | None = None
    vision_patch_size: int | None = None
    vision_norm_eps: float = 1e-6
    mm_tokens_per_image: int | None = None
    image_token_id: int | None = None

    # Qwen VL vision config
    vision_out_hidden_size: int | None = None
    vision_in_channels: int = 3
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    vision_num_position_embeddings: int | None = None
    deepstack_visual_indexes: list[int] | None = None

    # MRoPE config (for multimodal position encoding)
    mrope_section: list[int] | None = None

    # Standalone vision config
    image_size: int = 224
    patch_size: int = 16
    num_channels: int = 3

    # Audio config (for multimodal models like Phi4-MM)
    audio_attention_dim: int | None = None
    audio_attention_heads: int | None = None
    audio_num_blocks: int | None = None
    audio_linear_units: int | None = None
    audio_kernel_size: int | None = None
    audio_input_size: int | None = None
    audio_conv_channels: int | None = None
    audio_t5_bias_max_distance: int | None = None
    audio_projection_hidden_size: int | None = None
    audio_token_id: int | None = None

    # LoRA config (for multimodal models like Phi4-MM)
    vision_lora: dict | None = None
    speech_lora: dict | None = None

    # Phi4MM image embedding config
    image_crop_size: int | None = None

    # Granite scaling multipliers
    embedding_multiplier: float = 1.0
    attention_multiplier: float | None = None
    logits_scaling: float = 1.0
    residual_multiplier: float = 1.0

    @classmethod
    def from_transformers(cls, config, parent_config=None) -> ArchitectureConfig:
        model_type = config.model_type
        if model_type not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Model type '{config.model_type}' not supported. "
                f"Supported architectures: {SUPPORTED_ARCHITECTURES}"
            )

        rope_scaling = getattr(config, "rope_scaling", None) or {}
        options = dict(
            head_dim=(
                config.head_dim
                if (hasattr(config, "head_dim") and config.head_dim is not None)
                else getattr(config, "d_kv", None)
                or config.hidden_size // config.num_attention_heads
            ),
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=(
                getattr(config, "num_key_value_heads", config.num_attention_heads)
            ),
            num_hidden_layers=config.num_hidden_layers,
            vocab_size=getattr(config, "vocab_size", None) or 0,
            hidden_size=config.hidden_size,
            intermediate_size=(
                getattr(config, "intermediate_size", None)
                or getattr(config, "n_inner", None)
                or getattr(config, "encoder_ffn_dim", None)
                or getattr(config, "decoder_ffn_dim", None)
                or 4 * config.hidden_size
            ),
            hidden_act=(
                getattr(config, "hidden_act", None)
                or getattr(config, "hidden_activation", None)
                or getattr(config, "activation_function", None)
            ),
            layer_types=(getattr(config, "layer_types", None)),
            sliding_window=(getattr(config, "sliding_window", None)),
            pad_token_id=(getattr(config, "pad_token_id", 0)),
            rms_norm_eps=(
                getattr(config, "rms_norm_eps", None)
                or getattr(config, "layer_norm_eps", None)
                or getattr(config, "layer_norm_epsilon", None)
                or getattr(config, "norm_epsilon", None)
                or 1e-6
            ),
            attn_qkv_bias=(
                getattr(
                    config,
                    "attention_bias",
                    model_type in ("qwen2", "qwen2_5_vl_text", "qwen2_moe"),
                )
            ),
            attn_o_bias=(getattr(config, "attention_bias", False)),
            attn_qk_norm=(
                model_type
                in ("gemma3_text", "olmo2", "olmo3", "qwen3", "qwen3_vl", "qwen3_vl_text")
                or getattr(config, "use_qk_norm", False)
            ),
            attn_qk_norm_full=(model_type in ("olmo2", "olmo3")),
            mlp_bias=(getattr(config, "use_mlp_bias", False)),
            rope_type=(
                rope_scaling.get("rope_type", None)
                or rope_scaling.get("type", None)
                or _nested_rope_type(rope_scaling, "full_attention")
                or "default"
            ),
            rope_theta=(
                getattr(config, "rope_theta", None)
                or rope_scaling.get("rope_theta", None)
                or _nested_rope_theta(rope_scaling, "full_attention")
                or 10_000.0
            ),
            rope_scaling=(_normalize_rope_scaling(rope_scaling) or None),
            partial_rotary_factor=(
                getattr(config, "partial_rotary_factor", None)
                or rope_scaling.get("partial_rotary_factor", None)
                or 1.0
            ),
            rope_local_base_freq=(
                getattr(config, "rope_local_base_freq", None)
                or _nested_rope_theta(rope_scaling, "sliding_attention")
            ),
            original_max_position_embeddings=(
                getattr(
                    config,
                    "original_max_position_embeddings",
                    rope_scaling.get("original_max_position_embeddings", None),
                )
            ),
            max_position_embeddings=getattr(config, "max_position_embeddings", 0),
            tie_word_embeddings=(
                getattr(config, "tie_word_embeddings", None)
                if getattr(config, "tie_word_embeddings", None) is not None
                else getattr(parent_config, "tie_word_embeddings", False)
            ),
            # MoE
            num_local_experts=(
                getattr(config, "num_local_experts", None)
                or getattr(config, "num_experts", None)
            ),
            num_experts_per_tok=(getattr(config, "num_experts_per_tok", None)),
            # Encoder-specific
            type_vocab_size=getattr(config, "type_vocab_size", 0),
            # Encoder-decoder
            num_decoder_layers=(
                getattr(config, "num_decoder_layers", None)
                or getattr(config, "decoder_layers", None)
            ),
            relative_attention_num_buckets=getattr(
                config, "relative_attention_num_buckets", 32
            ),
            relative_attention_max_distance=getattr(
                config, "relative_attention_max_distance", 128
            ),
            # Standalone vision
            image_size=getattr(config, "image_size", 224),
            patch_size=getattr(config, "patch_size", 16),
            num_channels=getattr(config, "num_channels", 3),
            # Granite scaling multipliers
            embedding_multiplier=getattr(config, "embedding_multiplier", 1.0),
            attention_multiplier=getattr(config, "attention_multiplier", None),
            logits_scaling=getattr(config, "logits_scaling", 1.0),
            residual_multiplier=getattr(config, "residual_multiplier", 1.0),
        )

        # Vision config (from multimodal models)
        # Use parent_config (composite config) when available for vision fields
        vision_source = parent_config or config
        vision_config = getattr(vision_source, "vision_config", None)
        if vision_config is None:
            vision_config = getattr(config, "vision_config", None)
        if vision_config is not None:
            vc = (
                vision_config
                if not isinstance(vision_config, dict)
                else type("VC", (), vision_config)()
            )
            options.update(
                vision_hidden_size=getattr(vc, "hidden_size", None),
                vision_intermediate_size=getattr(vc, "intermediate_size", None),
                vision_num_hidden_layers=(
                    getattr(vc, "num_hidden_layers", None) or getattr(vc, "depth", None)
                ),
                vision_num_attention_heads=(
                    getattr(vc, "num_attention_heads", None) or getattr(vc, "num_heads", None)
                ),
                vision_image_size=getattr(vc, "image_size", None),
                vision_patch_size=getattr(vc, "patch_size", None),
                vision_norm_eps=getattr(vc, "layer_norm_eps", 1e-6),
                # Qwen VL-specific vision fields
                vision_out_hidden_size=getattr(vc, "out_hidden_size", None),
                vision_in_channels=getattr(vc, "in_channels", 3),
                spatial_merge_size=getattr(vc, "spatial_merge_size", 2),
                temporal_patch_size=getattr(vc, "temporal_patch_size", 2),
                vision_num_position_embeddings=getattr(vc, "num_position_embeddings", None),
                deepstack_visual_indexes=getattr(vc, "deepstack_visual_indexes", None),
            )
        options.update(
            mm_tokens_per_image=getattr(vision_source, "mm_tokens_per_image", None),
            image_token_id=getattr(vision_source, "image_token_id", None),
        )

        # MRoPE section — only for composite VL models (parent_config != config),
        # not for text-only models where standard 1D RoPE suffices
        if parent_config is not None and parent_config is not config:
            mrope_section = rope_scaling.get("mrope_section", None)
            if mrope_section is not None:
                options["mrope_section"] = mrope_section

        # LoRA config (e.g. Phi4-MM)
        for attr in ("vision_lora", "speech_lora"):
            lora_cfg = getattr(config, attr, None)
            if lora_cfg is not None:
                options[attr] = lora_cfg if isinstance(lora_cfg, dict) else vars(lora_cfg)

        # Audio config (e.g. Phi4-MM conformer)
        audio_processor = getattr(config, "audio_processor", None)
        if isinstance(audio_processor, dict) and "config" in audio_processor:
            ac = audio_processor["config"]
            nemo = ac.get("nemo_conv_settings", {})
            rel_bias = ac.get("relative_attention_bias_args", {})
            options.update(
                audio_attention_dim=ac.get("attention_dim"),
                audio_attention_heads=ac.get("attention_heads"),
                audio_num_blocks=ac.get("num_blocks"),
                audio_linear_units=ac.get("linear_units"),
                audio_kernel_size=ac.get("kernel_size"),
                audio_input_size=ac.get("input_size"),
                audio_conv_channels=nemo.get("conv_channels", ac.get("attention_dim")),
                audio_t5_bias_max_distance=rel_bias.get("t5_bias_max_distance"),
            )

        # Phi4MM image embedding config
        embd_layer = getattr(config, "embd_layer", None)
        if isinstance(embd_layer, dict):
            img_cfg = embd_layer.get("image_embd_layer", {})
            options["image_crop_size"] = img_cfg.get("crop_size")
            # The audio projection hidden size is the text hidden_size
            options["audio_projection_hidden_size"] = config.hidden_size

        # Phi4MM-specific: SigLIP vision encoder params (hardcoded in HF model)
        if model_type == "phi4mm":
            options.update(
                vision_hidden_size=1152,
                vision_intermediate_size=4304,
                vision_num_hidden_layers=27,
                vision_num_attention_heads=16,
                vision_image_size=options.get("image_crop_size") or 448,
                vision_patch_size=14,
                vision_norm_eps=1e-6,
                image_token_id=getattr(config, "special_image_token_id", 200010),
            )
            # Audio token ID from audio_config
            audio_config = getattr(config, "audio_config", None)
            if audio_config is not None:
                ac = audio_config if isinstance(audio_config, dict) else vars(audio_config)
                options["audio_token_id"] = ac.get("audio_token_id")

        # Model dtype from torch_dtype
        torch_dtype = getattr(config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype != "auto":
            if isinstance(torch_dtype, str):
                torch_dtype = getattr(torch, torch_dtype, None)
            if torch_dtype is not None:
                options["dtype"] = tensor_adapters.from_torch_dtype(torch_dtype)

        return cls(**options)

    @classmethod
    def from_file(cls, path: str, parent_config=None) -> ArchitectureConfig:
        """Create config from a local model directory or config.json file.

        Args:
            path: Path to a directory containing ``config.json``, or a
                direct path to a JSON config file.
            parent_config: Optional parent HF config (for composite models).

        Returns:
            An ``ArchitectureConfig`` instance.
        """
        import transformers

        config = transformers.AutoConfig.from_pretrained(path)
        hf_config = config
        if parent_config is None:
            parent_config = config
        if hasattr(config, "text_config"):
            hf_config = config.text_config
        return cls.from_transformers(hf_config, parent_config=parent_config)

    def validate(self) -> None:
        """Validate config field consistency.

        Raises:
            ValueError: If the config has invalid or inconsistent fields.
        """
        errors: list[str] = []
        if self.hidden_size <= 0:
            errors.append(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_attention_heads <= 0:
            errors.append(
                f"num_attention_heads must be positive, got {self.num_attention_heads}"
            )
        if self.num_hidden_layers <= 0:
            errors.append(f"num_hidden_layers must be positive, got {self.num_hidden_layers}")
        if self.vocab_size <= 0:
            errors.append(f"vocab_size must be positive, got {self.vocab_size}")
        if self.head_dim <= 0:
            errors.append(f"head_dim must be positive, got {self.head_dim}")
        if (
            self.num_key_value_heads > 0
            and self.num_attention_heads % self.num_key_value_heads != 0
        ):
            errors.append(
                f"num_attention_heads ({self.num_attention_heads}) must be "
                f"divisible by num_key_value_heads ({self.num_key_value_heads})"
            )
        if errors:
            raise ValueError(
                "Invalid ArchitectureConfig:\n" + "\n".join(f"  - {e}" for e in errors)
            )


@dataclasses.dataclass
class WhisperConfig(BaseModelConfig):
    """Configuration for Whisper encoder-decoder models."""

    encoder_layers: int = DEFAULT_INT
    encoder_attention_heads: int = DEFAULT_INT
    encoder_ffn_dim: int = DEFAULT_INT
    num_mel_bins: int = 80
    max_source_positions: int = 1500
    max_target_positions: int = 448
    scale_embedding: bool = False
    decoder_start_token_id: int | None = None
    layer_norm_eps: float = 1e-5

    @classmethod
    def from_transformers(cls, config) -> WhisperConfig:
        if config.model_type != "whisper":
            raise ValueError(
                f"WhisperConfig expects model_type='whisper', got '{config.model_type}'"
            )

        d_model = getattr(config, "d_model", config.hidden_size)
        decoder_heads = getattr(config, "decoder_attention_heads", config.num_attention_heads)

        options = dict(
            vocab_size=config.vocab_size,
            hidden_size=d_model,
            intermediate_size=getattr(config, "decoder_ffn_dim", 4 * d_model),
            num_hidden_layers=config.decoder_layers,
            num_attention_heads=decoder_heads,
            num_key_value_heads=decoder_heads,
            head_dim=d_model // decoder_heads,
            hidden_act=getattr(config, "activation_function", "gelu"),
            pad_token_id=getattr(config, "pad_token_id", 0),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", True),
            attn_qkv_bias=True,
            attn_o_bias=True,
            encoder_layers=config.encoder_layers,
            encoder_attention_heads=getattr(config, "encoder_attention_heads", decoder_heads),
            encoder_ffn_dim=getattr(config, "encoder_ffn_dim", 4 * d_model),
            num_mel_bins=getattr(config, "num_mel_bins", 80),
            max_source_positions=getattr(config, "max_source_positions", 1500),
            max_target_positions=getattr(config, "max_target_positions", 448),
            scale_embedding=getattr(config, "scale_embedding", False),
            decoder_start_token_id=getattr(config, "decoder_start_token_id", None),
        )

        # Model dtype from torch_dtype
        torch_dtype = getattr(config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype != "auto":
            if isinstance(torch_dtype, str):
                torch_dtype = getattr(torch, torch_dtype, None)
            if torch_dtype is not None:
                options["dtype"] = tensor_adapters.from_torch_dtype(torch_dtype)

        return cls(**options)
