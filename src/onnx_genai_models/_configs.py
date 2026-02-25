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
    "deepseek_vl_v2",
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
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_text",
    "qwen3_next",
    "Qwen3NextForCausalLM",
    "qwen2_5_vl",
    "qwen2_5_vl_text",
    "qwen3_5_vl",
    "qwen3_5_vl_text",
    "qwen3_asr",
    "qwen3_forced_aligner",
    "Qwen3ASRForConditionalGeneration",
    "qwen3_tts",
    "qwen3_tts_talker",
    "qwen3_tts_talker_code_predictor",
    "qwen3_tts_tokenizer_12hz",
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
class VisionConfig:
    """Configuration for the vision encoder in multimodal models.

    This groups all vision-related fields that were previously scattered
    as ``vision_*`` prefixed fields on :class:`ArchitectureConfig`.
    """

    hidden_size: int | None = None
    intermediate_size: int | None = None
    num_hidden_layers: int | None = None
    num_attention_heads: int | None = None
    image_size: int | None = None
    patch_size: int | None = None
    norm_eps: float = 1e-6
    mm_tokens_per_image: int | None = None
    image_token_id: int | None = None
    # Qwen VL-specific
    out_hidden_size: int | None = None
    in_channels: int = 3
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_position_embeddings: int | None = None
    deepstack_visual_indexes: list[int] | None = None
    fullatt_block_indexes: list[int] | None = None
    window_size: int | None = None
    # MRoPE section (for multimodal position encoding)
    mrope_section: list[int] | None = None
    # Phi4MM image embedding
    image_crop_size: int | None = None
    # LoRA config
    lora: dict | None = None


@dataclasses.dataclass
class CodecDecoderConfig:
    """Configuration for the codec decoder (codes → waveform)."""

    codebook_dim: int = 512
    codebook_size: int = 2048
    latent_dim: int = 1024
    hidden_size: int = 512
    intermediate_size: int = 1024
    num_hidden_layers: int = 8
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 64
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 8000
    decoder_dim: int = 1536
    num_quantizers: int = 16
    upsample_rates: list[int] = dataclasses.field(default_factory=lambda: [8, 5, 4, 3])
    upsampling_ratios: list[int] = dataclasses.field(default_factory=lambda: [2, 2])


@dataclasses.dataclass
class CodecEncoderConfig:
    """Configuration for the codec encoder (waveform → codes)."""

    codebook_dim: int = 256
    codebook_size: int = 2048
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    head_dim: int = 64
    rope_theta: float = 10000.0
    max_position_embeddings: int = 8000
    num_quantizers: int = 32
    num_semantic_quantizers: int = 1


@dataclasses.dataclass
class SpeakerEncoderConfig:
    """Configuration for the ECAPA-TDNN speaker encoder in TTS models."""

    mel_dim: int = 128
    enc_dim: int = 1024
    enc_channels: list[int] = dataclasses.field(
        default_factory=lambda: [512, 512, 512, 512, 1536]
    )
    enc_kernel_sizes: list[int] = dataclasses.field(default_factory=lambda: [5, 3, 3, 3, 1])
    enc_dilations: list[int] = dataclasses.field(default_factory=lambda: [1, 2, 3, 4, 1])
    enc_attention_channels: int = 128
    enc_res2net_scale: int = 8
    enc_se_channels: int = 128


@dataclasses.dataclass
class CodePredictorConfig:
    """Configuration for the TTS code predictor sub-model."""

    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 2048
    num_code_groups: int = 16
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    hidden_act: str = "silu"
    layer_types: list[str] | None = None


@dataclasses.dataclass
class TTSConfig:
    """Configuration for Qwen3-TTS models.

    Groups TTS-specific fields: talker parameters, code predictor config,
    and speaker encoder config.
    """

    # Talker parameters
    text_hidden_size: int = 2048
    text_vocab_size: int = 151936
    num_code_groups: int = 16
    # Special token IDs
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_pad_id: int = 2148
    codec_think_id: int = 2154
    codec_nothink_id: int = 2155
    # Sub-configs
    code_predictor: CodePredictorConfig | None = None
    speaker_encoder: SpeakerEncoderConfig | None = None


@dataclasses.dataclass
class AudioConfig:
    """Configuration for the audio encoder in multimodal models.

    This groups all audio-related fields that were previously scattered
    as ``audio_*`` prefixed fields on :class:`ArchitectureConfig`.
    """

    attention_dim: int | None = None
    attention_heads: int | None = None
    num_blocks: int | None = None
    linear_units: int | None = None
    kernel_size: int | None = None
    input_size: int | None = None
    conv_channels: int | None = None
    t5_bias_max_distance: int | None = None
    projection_hidden_size: int | None = None
    token_id: int | None = None
    # Qwen3-ASR encoder config
    d_model: int | None = None
    encoder_layers: int | None = None
    encoder_attention_heads: int | None = None
    encoder_ffn_dim: int | None = None
    num_mel_bins: int | None = None
    max_source_positions: int | None = None
    downsample_hidden_size: int | None = None
    output_dim: int | None = None
    activation_function: str = "gelu"
    audio_token_id: int | None = None
    audio_start_token_id: int | None = None
    audio_end_token_id: int | None = None
    classify_num: int | None = None
    # LoRA config
    lora: dict | None = None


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

    # Model dtype (from HF config dtype)
    dtype: ir.DataType = ir.DataType.FLOAT


@dataclasses.dataclass
class ArchitectureConfig(BaseModelConfig):
    """Configuration for decoder-only model architectures."""

    max_position_embeddings: int = DEFAULT_INT

    # attention config
    layer_types: list[str] | None = None
    full_attention_interval: int | None = None
    sliding_window: int | None = None
    attn_output_gate: bool = False

    # Linear attention (DeltaNet) config
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None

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
    moe_intermediate_size: int | None = None
    shared_expert_intermediate_size: int | None = None
    norm_topk_prob: bool = True
    decoder_sparse_step: int | None = None
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 1.0
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    first_k_dense_replace: int = 0
    n_shared_experts: int | None = None

    # Multi-head Latent Attention (MLA) config — DeepSeek-V2/V3
    q_lora_rank: int | None = None
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None
    rope_interleave: bool = False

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
    fullatt_block_indexes: list[int] | None = None
    window_size: int = 112

    # MRoPE config (for multimodal position encoding)
    mrope_section: list[int] | None = None
    mrope_interleaved: bool = False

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

    # Composed sub-configs (new API — preferred over flat fields)
    vision: VisionConfig | None = None
    audio: AudioConfig | None = None
    tts: TTSConfig | None = None
    codec_decoder: CodecDecoderConfig | None = None
    codec_encoder: CodecEncoderConfig | None = None

    @classmethod
    def from_transformers(cls, config, parent_config=None) -> ArchitectureConfig:
        model_type = config.model_type
        if model_type not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Model type '{config.model_type}' not supported. "
                f"Supported architectures: {SUPPORTED_ARCHITECTURES}"
            )

        rope_scaling = getattr(config, "rope_scaling", None) or {}
        rope_parameters = getattr(config, "rope_parameters", None) or {}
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
            full_attention_interval=(getattr(config, "full_attention_interval", None)),
            sliding_window=(getattr(config, "sliding_window", None)),
            attn_output_gate=(getattr(config, "attn_output_gate", False)),
            # Linear attention (DeltaNet) parameters
            linear_conv_kernel_dim=(getattr(config, "linear_conv_kernel_dim", 4)),
            linear_key_head_dim=(getattr(config, "linear_key_head_dim", None)),
            linear_value_head_dim=(getattr(config, "linear_value_head_dim", None)),
            linear_num_key_heads=(getattr(config, "linear_num_key_heads", None)),
            linear_num_value_heads=(getattr(config, "linear_num_value_heads", None)),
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
                in (
                    "gemma3_text",
                    "olmo2",
                    "olmo3",
                    "qwen3",
                    "qwen3_tts_talker",
                    "qwen3_5_vl",
                    "qwen3_5_vl_text",
                    "qwen3_vl",
                    "qwen3_vl_text",
                )
                or getattr(config, "use_qk_norm", False)
            ),
            attn_qk_norm_full=(model_type in ("olmo2", "olmo3")),
            mlp_bias=(getattr(config, "use_mlp_bias", False)),
            rope_type=(
                rope_scaling.get("rope_type", None)
                or rope_scaling.get("type", None)
                or rope_parameters.get("rope_type", None)
                or _nested_rope_type(rope_scaling, "full_attention")
                or "default"
            ),
            rope_theta=(
                getattr(config, "rope_theta", None)
                or rope_scaling.get("rope_theta", None)
                or rope_parameters.get("rope_theta", None)
                or _nested_rope_theta(rope_scaling, "full_attention")
                or 10_000.0
            ),
            rope_scaling=(_normalize_rope_scaling(rope_scaling) or None),
            partial_rotary_factor=(
                getattr(config, "partial_rotary_factor", None)
                or rope_scaling.get("partial_rotary_factor", None)
                or rope_parameters.get("partial_rotary_factor", None)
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
                or getattr(config, "n_routed_experts", None)
            ),
            num_experts_per_tok=(getattr(config, "num_experts_per_tok", None)),
            moe_intermediate_size=(getattr(config, "moe_intermediate_size", None)),
            shared_expert_intermediate_size=(
                getattr(config, "shared_expert_intermediate_size", None)
            ),
            norm_topk_prob=(getattr(config, "norm_topk_prob", True)),
            decoder_sparse_step=(getattr(config, "decoder_sparse_step", None)),
            n_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
            scoring_func=getattr(config, "scoring_func", "softmax"),
            topk_method=getattr(config, "topk_method", "greedy"),
            first_k_dense_replace=getattr(config, "first_k_dense_replace", 0),
            n_shared_experts=getattr(config, "n_shared_experts", None),
            # Multi-head Latent Attention (MLA)
            q_lora_rank=getattr(config, "q_lora_rank", None),
            kv_lora_rank=getattr(config, "kv_lora_rank", None),
            qk_nope_head_dim=getattr(config, "qk_nope_head_dim", None),
            qk_rope_head_dim=getattr(config, "qk_rope_head_dim", None),
            v_head_dim=getattr(config, "v_head_dim", None),
            rope_interleave=getattr(
                config,
                "rope_interleave",
                # DeepSeek MLA models use interleaved RoPE by default
                # (only when qk_rope_head_dim > 0, i.e. actual MLA)
                (getattr(config, "qk_rope_head_dim", None) or 0) > 0,
            ),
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

        # Compute layer_types from full_attention_interval if not provided
        if options.get("layer_types") is None:
            full_attention_interval = options.get("full_attention_interval")
            if full_attention_interval is not None:
                num_hidden_layers = options["num_hidden_layers"]
                layer_types = []
                for i in range(num_hidden_layers):
                    if (i + 1) % full_attention_interval == 0:
                        layer_types.append("full_attention")
                    else:
                        layer_types.append("linear_attention")
                options["layer_types"] = layer_types

        # Vision config (from multimodal models)
        # Use parent_config (composite config) when available for vision fields
        vision_source = parent_config or config
        hf_vision_config = getattr(vision_source, "vision_config", None)
        if hf_vision_config is None:
            hf_vision_config = getattr(config, "vision_config", None)

        vision_fields: dict = {}
        if hf_vision_config is not None:
            vc = (
                hf_vision_config
                if not isinstance(hf_vision_config, dict)
                else type("VC", (), hf_vision_config)()
            )
            vision_fields.update(
                hidden_size=getattr(vc, "hidden_size", None),
                intermediate_size=getattr(vc, "intermediate_size", None),
                num_hidden_layers=(
                    getattr(vc, "num_hidden_layers", None) or getattr(vc, "depth", None)
                ),
                num_attention_heads=(
                    getattr(vc, "num_attention_heads", None) or getattr(vc, "num_heads", None)
                ),
                image_size=getattr(vc, "image_size", None),
                patch_size=getattr(vc, "patch_size", None),
                norm_eps=getattr(vc, "layer_norm_eps", 1e-6),
                # Qwen VL-specific vision fields
                out_hidden_size=getattr(vc, "out_hidden_size", None),
                in_channels=getattr(vc, "in_channels", 3),
                spatial_merge_size=getattr(vc, "spatial_merge_size", 2),
                temporal_patch_size=getattr(vc, "temporal_patch_size", 2),
                num_position_embeddings=getattr(vc, "num_position_embeddings", None),
                deepstack_visual_indexes=getattr(vc, "deepstack_visual_indexes", None),
                fullatt_block_indexes=getattr(vc, "fullatt_block_indexes", None),
                window_size=getattr(vc, "window_size", None),
            )
        vision_fields["mm_tokens_per_image"] = getattr(
            vision_source, "mm_tokens_per_image", None
        )
        vision_fields["image_token_id"] = getattr(vision_source, "image_token_id", None)

        # MRoPE section — only for composite VL models (parent_config != config)
        if parent_config is not None and parent_config is not config:
            mrope_section = rope_scaling.get("mrope_section", None) or rope_parameters.get(
                "mrope_section", None
            )
            if mrope_section is not None:
                vision_fields["mrope_section"] = mrope_section

        # MRoPE interleaved (e.g. Qwen3.5 via rope_parameters, Qwen3-ASR via rope_scaling)
        mrope_interleaved = rope_scaling.get(
            "mrope_interleaved", False
        ) or rope_parameters.get("mrope_interleaved", False)
        if mrope_interleaved:
            options["mrope_interleaved"] = True
            # Also extract mrope_section for non-VL models
            rp_mrope_section = rope_scaling.get("mrope_section", None) or rope_parameters.get(
                "mrope_section", None
            )
            if rp_mrope_section is not None and "mrope_section" not in options:
                options["mrope_section"] = rp_mrope_section

        # LoRA config (e.g. Phi4-MM)
        vision_lora = getattr(config, "vision_lora", None)
        if vision_lora is not None:
            vision_fields["lora"] = (
                vision_lora if isinstance(vision_lora, dict) else vars(vision_lora)
            )

        # Phi4MM image embedding config
        embd_layer = getattr(config, "embd_layer", None)
        if isinstance(embd_layer, dict):
            img_cfg = embd_layer.get("image_embd_layer", {})
            vision_fields["image_crop_size"] = img_cfg.get("crop_size")

        # Phi4MM-specific: SigLIP vision encoder params (hardcoded in HF model)
        if model_type == "phi4mm":
            vision_fields.update(
                hidden_size=1152,
                intermediate_size=4304,
                num_hidden_layers=27,
                num_attention_heads=16,
                image_size=vision_fields.get("image_crop_size") or 448,
                patch_size=14,
                norm_eps=1e-6,
                image_token_id=getattr(config, "special_image_token_id", 200010),
            )

        # Build VisionConfig sub-config if any vision fields are set
        has_vision = any(
            v is not None
            for k, v in vision_fields.items()
            if k
            not in ("norm_eps", "in_channels", "spatial_merge_size", "temporal_patch_size")
        )
        if has_vision:
            options["vision"] = VisionConfig(**vision_fields)

        # Populate flat vision fields for backward compatibility
        if has_vision:
            flat = vision_fields
            options.update(
                vision_hidden_size=flat.get("hidden_size"),
                vision_intermediate_size=flat.get("intermediate_size"),
                vision_num_hidden_layers=flat.get("num_hidden_layers"),
                vision_num_attention_heads=flat.get("num_attention_heads"),
                vision_image_size=flat.get("image_size"),
                vision_patch_size=flat.get("patch_size"),
                vision_norm_eps=flat.get("norm_eps", 1e-6),
                vision_out_hidden_size=flat.get("out_hidden_size"),
                vision_in_channels=flat.get("in_channels", 3),
                spatial_merge_size=flat.get("spatial_merge_size", 2),
                temporal_patch_size=flat.get("temporal_patch_size", 2),
                vision_num_position_embeddings=flat.get("num_position_embeddings"),
                deepstack_visual_indexes=flat.get("deepstack_visual_indexes"),
                fullatt_block_indexes=flat.get("fullatt_block_indexes"),
                window_size=flat.get("window_size", 112),
                mm_tokens_per_image=flat.get("mm_tokens_per_image"),
                image_token_id=flat.get("image_token_id"),
                image_crop_size=flat.get("image_crop_size"),
                vision_lora=flat.get("lora"),
            )
            mrope = flat.get("mrope_section")
            if mrope is not None:
                options["mrope_section"] = mrope

        # Audio config (e.g. Phi4-MM conformer)
        audio_fields: dict = {}
        audio_processor = getattr(config, "audio_processor", None)
        if isinstance(audio_processor, dict) and "config" in audio_processor:
            ac = audio_processor["config"]
            nemo = ac.get("nemo_conv_settings", {})
            rel_bias = ac.get("relative_attention_bias_args", {})
            audio_fields.update(
                attention_dim=ac.get("attention_dim"),
                attention_heads=ac.get("attention_heads"),
                num_blocks=ac.get("num_blocks"),
                linear_units=ac.get("linear_units"),
                kernel_size=ac.get("kernel_size"),
                input_size=ac.get("input_size"),
                conv_channels=nemo.get("conv_channels", ac.get("attention_dim")),
                t5_bias_max_distance=rel_bias.get("t5_bias_max_distance"),
            )

        if isinstance(embd_layer, dict):
            audio_fields["projection_hidden_size"] = config.hidden_size

        # Phi4MM audio token ID
        if model_type == "phi4mm":
            audio_config_dict = getattr(config, "audio_config", None)
            if audio_config_dict is not None:
                ac_dict = (
                    audio_config_dict
                    if isinstance(audio_config_dict, dict)
                    else vars(audio_config_dict)
                )
                audio_fields["token_id"] = ac_dict.get("audio_token_id")

        speech_lora = getattr(config, "speech_lora", None)
        if speech_lora is not None:
            audio_fields["lora"] = (
                speech_lora if isinstance(speech_lora, dict) else vars(speech_lora)
            )

        # Qwen3-ASR audio config (from thinker_config)
        thinker_config_source = parent_config or config
        hf_thinker_config = getattr(thinker_config_source, "thinker_config", None)
        if hf_thinker_config is not None:
            tc = (
                hf_thinker_config
                if not isinstance(hf_thinker_config, dict)
                else type("TC", (), hf_thinker_config)()
            )
            hf_audio_config = getattr(tc, "audio_config", None)
            if hf_audio_config is not None:
                ac = (
                    hf_audio_config
                    if not isinstance(hf_audio_config, dict)
                    else type("AC", (), hf_audio_config)()
                )
                audio_fields.update(
                    d_model=getattr(ac, "d_model", None),
                    encoder_layers=getattr(ac, "encoder_layers", None),
                    encoder_attention_heads=getattr(ac, "encoder_attention_heads", None),
                    encoder_ffn_dim=getattr(ac, "encoder_ffn_dim", None),
                    num_mel_bins=getattr(ac, "num_mel_bins", None),
                    max_source_positions=getattr(ac, "max_source_positions", None),
                    downsample_hidden_size=getattr(ac, "downsample_hidden_size", None),
                    output_dim=getattr(ac, "output_dim", None),
                    activation_function=getattr(ac, "activation_function", "gelu"),
                )
            # Special tokens from thinker config
            audio_fields["audio_token_id"] = getattr(tc, "audio_token_id", None)
            audio_fields["audio_start_token_id"] = getattr(tc, "audio_start_token_id", None)
            audio_fields["audio_end_token_id"] = getattr(tc, "audio_end_token_id", None)
            audio_fields["classify_num"] = getattr(tc, "classify_num", None)

        # Build AudioConfig sub-config if any audio fields are set
        has_audio = any(v is not None for v in audio_fields.values())
        if has_audio:
            options["audio"] = AudioConfig(**audio_fields)

        # Populate flat audio fields for backward compatibility
        if has_audio:
            flat = audio_fields
            options.update(
                audio_attention_dim=flat.get("attention_dim"),
                audio_attention_heads=flat.get("attention_heads"),
                audio_num_blocks=flat.get("num_blocks"),
                audio_linear_units=flat.get("linear_units"),
                audio_kernel_size=flat.get("kernel_size"),
                audio_input_size=flat.get("input_size"),
                audio_conv_channels=flat.get("conv_channels"),
                audio_t5_bias_max_distance=flat.get("t5_bias_max_distance"),
                audio_projection_hidden_size=flat.get("projection_hidden_size"),
                audio_token_id=flat.get("token_id"),
                speech_lora=flat.get("lora"),
            )

        # TTS config (Qwen3-TTS talker + code predictor + speaker encoder)
        tts_source = parent_config or config
        talker_cfg = getattr(tts_source, "talker_config", None)
        if talker_cfg is not None:
            tc = (
                talker_cfg
                if not isinstance(talker_cfg, dict)
                else type("TC", (), talker_cfg)()
            )
            tts_fields: dict = {}
            tts_fields["text_hidden_size"] = getattr(tc, "text_hidden_size", 2048)
            tts_fields["text_vocab_size"] = getattr(tc, "text_vocab_size", 151936)
            tts_fields["num_code_groups"] = getattr(tc, "num_code_groups", 16)
            tts_fields["codec_bos_id"] = getattr(tc, "codec_bos_id", 2149)
            tts_fields["codec_eos_token_id"] = getattr(tc, "codec_eos_token_id", 2150)
            tts_fields["codec_pad_id"] = getattr(tc, "codec_pad_id", 2148)
            tts_fields["codec_think_id"] = getattr(tc, "codec_think_id", 2154)
            tts_fields["codec_nothink_id"] = getattr(tc, "codec_nothink_id", 2155)

            # Code predictor config
            cp_cfg = getattr(tc, "code_predictor_config", None)
            if cp_cfg is not None:
                cp = cp_cfg if not isinstance(cp_cfg, dict) else type("CP", (), cp_cfg)()
                tts_fields["code_predictor"] = CodePredictorConfig(
                    hidden_size=getattr(cp, "hidden_size", 1024),
                    intermediate_size=getattr(cp, "intermediate_size", 3072),
                    num_hidden_layers=getattr(cp, "num_hidden_layers", 5),
                    num_attention_heads=getattr(cp, "num_attention_heads", 16),
                    num_key_value_heads=getattr(cp, "num_key_value_heads", 8),
                    head_dim=getattr(cp, "head_dim", 128),
                    vocab_size=getattr(cp, "vocab_size", 2048),
                    num_code_groups=getattr(cp, "num_code_groups", 16),
                    rms_norm_eps=getattr(cp, "rms_norm_eps", 1e-6),
                    rope_theta=getattr(cp, "rope_theta", 1_000_000.0),
                    hidden_act=getattr(cp, "hidden_act", "silu"),
                    layer_types=getattr(cp, "layer_types", None),
                )

            # Speaker encoder config
            se_cfg = getattr(tts_source, "speaker_encoder_config", None)
            if se_cfg is not None:
                se = se_cfg if not isinstance(se_cfg, dict) else type("SE", (), se_cfg)()
                tts_fields["speaker_encoder"] = SpeakerEncoderConfig(
                    mel_dim=getattr(se, "mel_dim", 128),
                    enc_dim=getattr(se, "enc_dim", 1024),
                    enc_channels=getattr(se, "enc_channels", [512, 512, 512, 512, 1536]),
                    enc_kernel_sizes=getattr(se, "enc_kernel_sizes", [5, 3, 3, 3, 1]),
                    enc_dilations=getattr(se, "enc_dilations", [1, 2, 3, 4, 1]),
                    enc_attention_channels=getattr(se, "enc_attention_channels", 128),
                    enc_res2net_scale=getattr(se, "enc_res2net_scale", 8),
                    enc_se_channels=getattr(se, "enc_se_channels", 128),
                )

            options["tts"] = TTSConfig(**tts_fields)

        # Codec tokenizer config (Qwen3-TTS-Tokenizer-12Hz)
        codec_source = parent_config or config
        hf_decoder_cfg = getattr(codec_source, "decoder_config", None)
        hf_encoder_cfg = getattr(codec_source, "encoder_config", None)
        if hf_decoder_cfg is not None and model_type == "qwen3_tts_tokenizer_12hz":
            dc = (
                hf_decoder_cfg
                if not isinstance(hf_decoder_cfg, dict)
                else type("DC", (), hf_decoder_cfg)()
            )
            options["codec_decoder"] = CodecDecoderConfig(
                codebook_dim=getattr(dc, "codebook_dim", 512),
                codebook_size=getattr(dc, "codebook_size", 2048),
                latent_dim=getattr(dc, "latent_dim", 1024),
                hidden_size=getattr(dc, "hidden_size", 512),
                intermediate_size=getattr(dc, "intermediate_size", 1024),
                num_hidden_layers=getattr(dc, "num_hidden_layers", 8),
                num_attention_heads=getattr(dc, "num_attention_heads", 16),
                num_key_value_heads=getattr(dc, "num_key_value_heads", 16),
                head_dim=getattr(dc, "head_dim", 64),
                rms_norm_eps=getattr(dc, "rms_norm_eps", 1e-5),
                rope_theta=getattr(dc, "rope_theta", 10000.0),
                max_position_embeddings=getattr(dc, "max_position_embeddings", 8000),
                decoder_dim=getattr(dc, "decoder_dim", 1536),
                num_quantizers=getattr(dc, "num_quantizers", 16),
                upsample_rates=getattr(dc, "upsample_rates", [8, 5, 4, 3]),
                upsampling_ratios=getattr(dc, "upsampling_ratios", [2, 2]),
            )
        if hf_encoder_cfg is not None and model_type == "qwen3_tts_tokenizer_12hz":
            ec = (
                hf_encoder_cfg
                if not isinstance(hf_encoder_cfg, dict)
                else type("EC", (), hf_encoder_cfg)()
            )
            options["codec_encoder"] = CodecEncoderConfig(
                codebook_dim=getattr(ec, "codebook_dim", 256),
                codebook_size=getattr(ec, "codebook_size", 2048),
                hidden_size=getattr(ec, "hidden_size", 512),
                intermediate_size=getattr(ec, "intermediate_size", 2048),
                num_hidden_layers=getattr(ec, "num_hidden_layers", 8),
                num_attention_heads=getattr(ec, "num_attention_heads", 8),
                num_key_value_heads=getattr(ec, "num_key_value_heads", 8),
                head_dim=getattr(ec, "head_dim", 64),
                rope_theta=getattr(ec, "rope_theta", 10000.0),
                max_position_embeddings=getattr(ec, "max_position_embeddings", 8000),
                num_quantizers=getattr(ec, "num_quantizers", 32),
                num_semantic_quantizers=getattr(ec, "num_semantic_quantizers", 1),
            )

        # Model dtype
        torch_dtype = getattr(config, "dtype", None)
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
        elif hasattr(config, "language_config"):
            hf_config = config.language_config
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

        # Model dtype
        torch_dtype = getattr(config, "dtype", None)
        if torch_dtype is not None and torch_dtype != "auto":
            if isinstance(torch_dtype, str):
                torch_dtype = getattr(torch, torch_dtype, None)
            if torch_dtype is not None:
                options["dtype"] = tensor_adapters.from_torch_dtype(torch_dtype)

        return cls(**options)
