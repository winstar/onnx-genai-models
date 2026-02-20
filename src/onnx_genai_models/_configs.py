from __future__ import annotations

import dataclasses

# https://github.com/huggingface/transformers/blob/3e975acc8bf6d029ec0a54b1c5d0691489dfb051/src/transformers/models/auto/configuration_auto.py#L36
SUPPORTED_ARCHITECTURES = {
    "chatglm",
    "ernie4_5",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "gptoss",
    "granite",
    "internlm2",
    "llama",
    "mistral",
    "nemotron",
    "olmo",
    "phi",
    "phi3",
    "phi3small",
    "phi3v",
    "phi4mm",
    "phimoe",
    "qwen",
    "qwen2",
    "qwen3",
    "qwen2_5_vl",
    "smollm3",
}


DEFAULT_INT = -42


@dataclasses.dataclass
class ArchitectureConfig:
    """Configuration for model architecture."""

    # Config from transformers
    vocab_size: int = DEFAULT_INT
    max_position_embeddings: int = DEFAULT_INT
    hidden_size: int = DEFAULT_INT
    intermediate_size: int = DEFAULT_INT
    num_hidden_layers: int = DEFAULT_INT
    num_attention_heads: int = DEFAULT_INT
    num_key_value_heads: int = DEFAULT_INT
    hidden_act: str | None = None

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

    # Bias config
    attn_qkv_bias: bool = False
    attn_o_bias: bool = False
    attn_qk_norm: bool = False
    mlp_bias: bool = False

    head_dim: int = DEFAULT_INT

    pad_token_id: int = DEFAULT_INT
    tie_word_embeddings: bool = False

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

    @classmethod
    def from_transformers(cls, config) -> ArchitectureConfig:
        if config.model_type not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Model type '{config.model_type}' not supported. "
                f"Supported architectures: {SUPPORTED_ARCHITECTURES}"
            )

        rope_scaling = getattr(config, "rope_scaling", None) or {}
        options = dict(
            head_dim=(
                config.head_dim
                if (hasattr(config, "head_dim") and config.head_dim is not None)
                else config.hidden_size // config.num_attention_heads
            ),
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=(
                getattr(config, "num_key_value_heads", config.num_attention_heads)
            ),
            num_hidden_layers=config.num_hidden_layers,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=(
                getattr(config, "intermediate_size", 4 * config.hidden_size)
            ),
            hidden_act=(
                getattr(config, "hidden_act", None)
                or getattr(config, "hidden_activation", None)
            ),
            layer_types=(getattr(config, "layer_types", None)),
            sliding_window=(getattr(config, "sliding_window", None)),
            pad_token_id=(getattr(config, "pad_token_id", 0)),
            rms_norm_eps=(getattr(config, "rms_norm_eps", 1e-6)),
            attn_qkv_bias=(
                getattr(
                    config,
                    "attention_bias",
                    config.model_type == "qwen2",
                )
            ),
            attn_o_bias=(getattr(config, "attention_bias", False)),
            attn_qk_norm=(config.model_type in ("gemma3_text", "qwen3")),
            mlp_bias=(getattr(config, "use_mlp_bias", False)),
            rope_type=rope_scaling.get(
                "rope_type", rope_scaling.get("type", "default")
            ),
            rope_theta=(getattr(config, "rope_theta", 10_000.0)),
            rope_scaling=(rope_scaling or None),
            partial_rotary_factor=(
                getattr(config, "partial_rotary_factor", 1.0)
            ),
            rope_local_base_freq=(
                getattr(config, "rope_local_base_freq", None)
            ),
            original_max_position_embeddings=(
                getattr(
                    config,
                    "original_max_position_embeddings",
                    rope_scaling.get("original_max_position_embeddings", None),
                )
            ),
            max_position_embeddings=config.max_position_embeddings,
            tie_word_embeddings=(
                getattr(config, "tie_word_embeddings", False)
            ),
            # MoE
            num_local_experts=(
                getattr(config, "num_local_experts", None)
            ),
            num_experts_per_tok=(
                getattr(config, "num_experts_per_tok", None)
            ),
        )

        # Vision config (from multimodal models)
        vision_config = getattr(config, "vision_config", None)
        if vision_config is not None:
            vc = vision_config if not isinstance(vision_config, dict) else type("VC", (), vision_config)()
            options.update(
                vision_hidden_size=getattr(vc, "hidden_size", None),
                vision_intermediate_size=getattr(vc, "intermediate_size", None),
                vision_num_hidden_layers=getattr(vc, "num_hidden_layers", None),
                vision_num_attention_heads=getattr(vc, "num_attention_heads", None),
                vision_image_size=getattr(vc, "image_size", None),
                vision_patch_size=getattr(vc, "patch_size", None),
                vision_norm_eps=getattr(vc, "layer_norm_eps", 1e-6),
            )
        options.update(
            mm_tokens_per_image=getattr(config, "mm_tokens_per_image", None),
            image_token_id=getattr(config, "image_token_id", None),
        )

        return cls(**options)
