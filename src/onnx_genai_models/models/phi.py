# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    ConformerEncoder,
    Embedding,
    InputMixer,
    Linear,
    PatchEmbedding,
    RMSNorm,
    VisionEncoder,
    create_attention_bias,
    initialize_rope,
)
from onnx_genai_models.components._activations import get_activation
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._decoder import DecoderLayer
from onnx_genai_models.components._lora import LoRALinear
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.models.base import TextModel
from onnx_genai_models.models.phi3 import Phi3CausalLMModel


class PhiCausalLMModel(Phi3CausalLMModel):
    """Phi model (original) with FC-style MLP.

    Uses fully-connected MLP style (up + activation + down, no gating)
    instead of the gated projection style. Also uses full LayerNorm
    instead of simplified RMS.
    """


class Phi3VCausalLMModel(Phi3CausalLMModel):
    """Phi-3V vision-language model.

    The text decoder is identical to Phi-3 with LongRoPE.
    Vision encoder and projector would be separate components.

    TODO: Implement 3-model split with vision encoder.
    """

    default_task: str = "vision-language-single"
    category: str = "Multimodal"


def _parse_lora_adapters(
    config: ArchitectureConfig,
) -> list[tuple[str, int, float]]:
    """Extract LoRA adapter specs from the config."""
    adapters = []
    for attr in ("vision_lora", "speech_lora"):
        lora_cfg = getattr(config, attr, None)
        if lora_cfg is None:
            continue
        name = attr.replace("_lora", "")
        rank = lora_cfg["r"]
        alpha = lora_cfg["lora_alpha"]
        scale = alpha / rank
        adapters.append((name, rank, scale))
    return adapters


class _LoRAAttention(Attention):
    """Attention with LoRA adapters on all projections."""

    def __init__(
        self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]
    ):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.rotary_embedding_dim = (
            0
            if math.isclose(config.partial_rotary_factor, 1.0)
            else int(self.head_dim * config.partial_rotary_factor)
        )

        q_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim

        self.q_proj = LoRALinear(
            self.hidden_size, q_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters
        )
        self.k_proj = LoRALinear(
            self.hidden_size, kv_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters
        )
        self.v_proj = LoRALinear(
            self.hidden_size, kv_size, bias=config.attn_qkv_bias, lora_adapters=lora_adapters
        )
        self.o_proj = LoRALinear(
            q_size, self.hidden_size, bias=config.attn_o_bias, lora_adapters=lora_adapters
        )

        self.q_norm = None
        self.k_norm = None


class _LoRAMLP(MLP):
    """MLP with LoRA adapters on all projections."""

    def __init__(
        self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]
    ):
        nn.Module.__init__(self)
        self.gate_proj = LoRALinear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
            lora_adapters=lora_adapters,
        )
        self.up_proj = LoRALinear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
            lora_adapters=lora_adapters,
        )
        self.down_proj = LoRALinear(
            config.intermediate_size,
            config.hidden_size,
            bias=config.mlp_bias,
            lora_adapters=lora_adapters,
        )
        self.act_fn = get_activation(config.hidden_act)


class _LoRADecoderLayer(DecoderLayer):
    """Decoder layer with LoRA adapters."""

    def __init__(
        self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]
    ):
        nn.Module.__init__(self)
        self.self_attn = _LoRAAttention(config, lora_adapters)
        self.mlp = _LoRAMLP(config, lora_adapters)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class _LoRATextModel(TextModel):
    """Text model with LoRA-aware decoder layers."""

    def __init__(
        self, config: ArchitectureConfig, lora_adapters: list[tuple[str, int, float]]
    ):
        nn.Module.__init__(self)
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [_LoRADecoderLayer(config, lora_adapters) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)


def _preprocess_phi4mm_weights(
    config: ArchitectureConfig, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Shared weight preprocessing for Phi4MM models (LoRA + fused weight splitting)."""
    q_size = config.num_attention_heads * config.head_dim
    kv_size = config.num_key_value_heads * config.head_dim
    intermediate_size = config.intermediate_size

    # Strip "base_layer." from LoRA-wrapped weight names
    # HF stores e.g. "qkv_proj.base_layer.weight" → we need "qkv_proj.weight"
    for key in list(state_dict.keys()):
        if ".base_layer." in key:
            new_key = key.replace(".base_layer.", ".")
            state_dict[new_key] = state_dict.pop(key)

    for key in list(state_dict.keys()):
        # Split qkv_proj base weight/bias
        if ("qkv_proj.weight" in key or "qkv_proj.bias" in key) and "lora" not in key:
            w = state_dict.pop(key)
            base = key.split("qkv_proj.")[0]
            suffix = key.split("qkv_proj.")[1]
            state_dict[f"{base}q_proj.{suffix}"] = w[:q_size]
            state_dict[f"{base}k_proj.{suffix}"] = w[q_size : q_size + kv_size]
            state_dict[f"{base}v_proj.{suffix}"] = w[q_size + kv_size :]

        # Split qkv_proj LoRA B weights (output dim split)
        elif "qkv_proj.lora_B." in key:
            w = state_dict.pop(key)
            base = key.split("qkv_proj.")[0]
            suffix = key.split("qkv_proj.")[1]
            state_dict[f"{base}q_proj.{suffix}"] = w[:q_size]
            state_dict[f"{base}k_proj.{suffix}"] = w[q_size : q_size + kv_size]
            state_dict[f"{base}v_proj.{suffix}"] = w[q_size + kv_size :]

        # Split qkv_proj LoRA A weights (same A for q/k/v)
        elif "qkv_proj.lora_A." in key:
            w = state_dict.pop(key)
            base = key.split("qkv_proj.")[0]
            suffix = key.split("qkv_proj.")[1]
            state_dict[f"{base}q_proj.{suffix}"] = w
            state_dict[f"{base}k_proj.{suffix}"] = w.clone()
            state_dict[f"{base}v_proj.{suffix}"] = w.clone()

        # Split gate_up_proj base weight/bias
        elif (
            "gate_up_proj.weight" in key or "gate_up_proj.bias" in key
        ) and "lora" not in key:
            w = state_dict.pop(key)
            base = key.split("gate_up_proj.")[0]
            suffix = key.split("gate_up_proj.")[1]
            state_dict[f"{base}gate_proj.{suffix}"] = w[:intermediate_size]
            state_dict[f"{base}up_proj.{suffix}"] = w[intermediate_size:]

        # Split gate_up_proj LoRA B weights (output dim split)
        elif "gate_up_proj.lora_B." in key:
            w = state_dict.pop(key)
            base = key.split("gate_up_proj.")[0]
            suffix = key.split("gate_up_proj.")[1]
            state_dict[f"{base}gate_proj.{suffix}"] = w[:intermediate_size]
            state_dict[f"{base}up_proj.{suffix}"] = w[intermediate_size:]

        # Split gate_up_proj LoRA A weights (same A for gate/up)
        elif "gate_up_proj.lora_A." in key:
            w = state_dict.pop(key)
            base = key.split("gate_up_proj.")[0]
            suffix = key.split("gate_up_proj.")[1]
            state_dict[f"{base}gate_proj.{suffix}"] = w
            state_dict[f"{base}up_proj.{suffix}"] = w.clone()

    # Weight tying
    if config.tie_word_embeddings:
        embed_key = "model.embed_tokens.weight"
        lm_head_key = "lm_head.weight"
        if lm_head_key not in state_dict and embed_key in state_dict:
            state_dict[lm_head_key] = state_dict[embed_key]

    return state_dict


class Phi4MMCausalLMModel(Phi3CausalLMModel):
    """Phi4-MM text-only model with LoRA adapters.

    LoRA weights are kept as separate parameters in the ONNX model.
    The forward pass computes the LoRA contribution alongside the base linear.
    """

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        lora_adapters = _parse_lora_adapters(config)

        self.model = _LoRATextModel(config, lora_adapters)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return _preprocess_phi4mm_weights(self.config, state_dict)


# -----------------------------------------------------------------------
# Phi4-MM Multimodal Model (Vision + Audio + Text with LoRA)
# -----------------------------------------------------------------------


class _Phi4MMSigLIPEncoder(nn.Module):
    """SigLIP vision encoder for Phi4MM (no post_layernorm)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embeddings = PatchEmbedding(
            image_size=config.vision_image_size,
            patch_size=config.vision_patch_size,
            hidden_size=config.vision_hidden_size,
        )
        self.encoder = VisionEncoder(
            num_layers=config.vision_num_hidden_layers,
            hidden_size=config.vision_hidden_size,
            intermediate_size=config.vision_intermediate_size,
            num_heads=config.vision_num_attention_heads,
            norm_eps=config.vision_norm_eps,
        )

    def forward(self, op: builder.OpBuilder, pixel_values):
        hidden_states = self.embeddings(op, pixel_values)
        return self.encoder(op, hidden_states)


class _GELUModule(nn.Module):
    """GELU activation as an nn.Module (no parameters)."""

    def forward(self, op: builder.OpBuilder, x):
        return op.Gelu(x)


class _Phi4MMProjectionMLP(nn.ModuleList):
    """Sequential MLP: Linear → GELU → Linear.

    Subclasses ModuleList so children are registered at indices 0, 1, 2,
    matching HF Sequential naming convention.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__(
            [
                Linear(in_features, out_features),
                _GELUModule(),
                Linear(out_features, out_features),
            ]
        )

    def forward(self, op: builder.OpBuilder, x):
        for layer in self:
            x = layer(op, x)
        return x


class _Phi4MMImageEmbedding(nn.Module):
    """Phi4MM image embedding: SigLIP + projection + HD transform params."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        vision_hidden_size = config.vision_hidden_size
        text_hidden_size = config.hidden_size

        self.img_processor = _Phi4MMSigLIPEncoder(config)
        self.img_projection = _Phi4MMProjectionMLP(vision_hidden_size, text_hidden_size)
        self.glb_GN = nn.Parameter([1, 1, vision_hidden_size])
        self.sub_GN = nn.Parameter([1, 1, 1, vision_hidden_size])

    def forward(self, op: builder.OpBuilder, pixel_values):
        vision_features = self.img_processor(op, pixel_values)
        return self.img_projection(op, vision_features)


class _Phi4MMAudioEmbedding(nn.Module):
    """Phi4MM audio embedding: Conformer encoder + speech/vision projections."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        audio_dim = config.audio_attention_dim
        text_hidden_size = config.hidden_size

        self.encoder = ConformerEncoder(
            input_size=config.audio_input_size or 80,
            attention_dim=audio_dim,
            attention_heads=config.audio_attention_heads,
            num_blocks=config.audio_num_blocks,
            linear_units=config.audio_linear_units,
            kernel_size=config.audio_kernel_size or 3,
            conv_channels=config.audio_conv_channels or audio_dim,
            t5_bias_max_distance=config.audio_t5_bias_max_distance or 500,
        )

        # Audio projection ModuleDict: "speech" and "vision" branches
        setattr(
            self, "audio_projection.speech", _Phi4MMProjectionMLP(audio_dim, text_hidden_size)
        )
        setattr(
            self, "audio_projection.vision", _Phi4MMProjectionMLP(audio_dim, text_hidden_size)
        )
        self._projections = (
            getattr(self, "audio_projection.speech"),
            getattr(self, "audio_projection.vision"),
        )

    def forward(self, op: builder.OpBuilder, audio_features):
        audio_hidden = self.encoder(op, audio_features)
        return self._projections[0](op, audio_hidden)


class _Phi4MMImageAudioEmbedding(nn.Module):
    """Combined image + audio embedding (embed_tokens_extend)."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.image_embed = _Phi4MMImageEmbedding(config)
        self.audio_embed = _Phi4MMAudioEmbedding(config)

    def forward(self, op: builder.OpBuilder, pixel_values=None, audio_features=None):
        image_embeddings = None
        if pixel_values is not None:
            image_embeddings = self.image_embed(op, pixel_values)
        audio_embeddings = None
        if audio_features is not None:
            audio_embeddings = self.audio_embed(op, audio_features)
        return image_embeddings, audio_embeddings


class _Phi4MMMultiModalTextModel(nn.Module):
    """Phi4MM inner model: text embeddings + multimodal mixing + LoRA decoder."""

    def __init__(
        self,
        config: ArchitectureConfig,
        lora_adapters: list[tuple[str, int, float]],
    ):
        super().__init__()
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.embed_tokens_extend = _Phi4MMImageAudioEmbedding(config)
        self.layers = nn.ModuleList(
            [_LoRADecoderLayer(config, lora_adapters) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)
        self._image_mixer = InputMixer(image_token_id=config.image_token_id or 200010)
        self._audio_mixer = InputMixer(image_token_id=config.audio_token_id or 200011)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values=None,
        pixel_values=None,
        audio_features=None,
    ):
        has_multimodal = pixel_values is not None or audio_features is not None
        if has_multimodal:
            text_embeddings = self.embed_tokens(op, input_ids)
            image_embeddings, audio_embeddings = self.embed_tokens_extend(
                op, pixel_values=pixel_values, audio_features=audio_features
            )
            hidden_states = text_embeddings
            if image_embeddings is not None:
                hidden_states = self._image_mixer(
                    op, hidden_states, image_embeddings, input_ids
                )
            if audio_embeddings is not None:
                hidden_states = self._audio_mixer(
                    op, hidden_states, audio_embeddings, input_ids
                )
        else:
            hidden_states = self.embed_tokens(op, input_ids)

        position_embeddings = self.rotary_emb(op, position_ids)
        attention_bias = create_attention_bias(
            op, input_ids=input_ids, attention_mask=attention_mask
        )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class Phi4MMMultiModalModel(nn.Module):
    """Phi-4 Multimodal model with vision encoder, audio encoder, and LoRA text decoder.

    Combines SigLIP vision encoder, Conformer audio encoder, and a text decoder
    with LoRA adapters. For ``multimodal`` task, processes pixel_values and
    audio_features through their respective encoders and mixes into text
    embeddings. For ``text-generation`` task, uses text decoder only.
    """

    default_task: str = "multimodal"
    category: str = "Multimodal"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        lora_adapters = _parse_lora_adapters(config)
        self.model = _Phi4MMMultiModalTextModel(config, lora_adapters)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        pixel_values=None,
        audio_features=None,
        past_key_values=None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            pixel_values=pixel_values,
            audio_features=audio_features,
        )
        logits = self.lm_head(op, hidden_states)
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Preprocess weights for the full multimodal model."""
        state_dict = _preprocess_phi4mm_weights(self.config, state_dict)

        # Fix vision position embedding shape: [num_patches, hidden] → [1, num_patches, hidden]
        for key in list(state_dict.keys()):
            if "img_processor.embeddings.position_embedding.weight" in key:
                if state_dict[key].dim() == 2:
                    state_dict[key] = state_dict[key].unsqueeze(0)

        return state_dict


class Phi3SmallCausalLMModel(Phi3CausalLMModel):
    """Phi3-Small model with block-sparse attention.

    Uses block-sparse attention with alternating dense/sparse layers,
    MuP (maximal update parameterization) scaling, and GeGELU activation
    with clamping.
    """

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = super().preprocess_weights(state_dict)
        q_size = self.config.num_attention_heads * self.config.head_dim
        kv_size = self.config.num_key_value_heads * self.config.head_dim
        num_kv_groups = self.config.num_attention_heads // self.config.num_key_value_heads
        group_size = num_kv_groups + 2

        for key in list(state_dict.keys()):
            # Handle combined query_key_value projection
            if "query_key_value.weight" in key:
                weight = state_dict.pop(key)
                wqkv = weight.t().reshape(
                    self.config.hidden_size,
                    self.config.num_key_value_heads,
                    group_size,
                    self.config.head_dim,
                )
                q_weight = (
                    wqkv[:, :, :num_kv_groups, :].reshape(self.config.hidden_size, q_size).t()
                )
                k_weight = wqkv[:, :, [-2], :].reshape(self.config.hidden_size, kv_size).t()
                v_weight = wqkv[:, :, [-1], :].reshape(self.config.hidden_size, kv_size).t()

                prefix = key.replace("query_key_value.weight", "")
                state_dict[f"{prefix}q_proj.weight"] = q_weight
                state_dict[f"{prefix}k_proj.weight"] = k_weight
                state_dict[f"{prefix}v_proj.weight"] = v_weight

            elif "query_key_value.bias" in key:
                bias = state_dict.pop(key)
                bias_grouped = bias.reshape(
                    self.config.num_key_value_heads,
                    group_size,
                    self.config.head_dim,
                )
                q_bias = bias_grouped[:, :num_kv_groups, :].reshape(q_size)
                k_bias = bias_grouped[:, [-2], :].reshape(kv_size)
                v_bias = bias_grouped[:, [-1], :].reshape(kv_size)

                prefix = key.replace("query_key_value.bias", "")
                state_dict[f"{prefix}q_proj.bias"] = q_bias
                state_dict[f"{prefix}k_proj.bias"] = k_bias
                state_dict[f"{prefix}v_proj.bias"] = v_bias

        return state_dict
