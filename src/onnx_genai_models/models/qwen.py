# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    InputMixer,
    Qwen3VLVisionModel,
)
from onnx_genai_models.components._common import (
    Embedding,
    Linear,
    create_attention_bias,
)
from onnx_genai_models.components._decoder import DecoderLayer
from onnx_genai_models.components._rms_norm import RMSNorm
from onnx_genai_models.components._rotary_embedding import InterleavedMRope, initialize_rope
from onnx_genai_models.models.base import CausalLMModel


class QwenCausalLMModel(CausalLMModel):
    """Qwen (v1) model. Identical architecture to the standard CausalLMModel."""


class Qwen3CausalLMModel(CausalLMModel):
    """Qwen3 model with Q/K normalization.

    Uses RMSNorm on query and key projections before attention,
    configured via attn_qk_norm=True in ArchitectureConfig.
    """


# Text-only decoders — extract the language model from multimodal weights.
# These strip ``language_model.`` prefixes and drop ``visual.`` keys.


class _QwenVLTextMixin:
    """Shared weight preprocessing for Qwen VL text decoders."""

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        for key in list(state_dict.keys()):
            if "language_model." in key:
                new_key = key.replace("language_model.", "")
                state_dict[new_key] = state_dict.pop(key)
            elif "visual." in key:
                state_dict.pop(key)
        return super().preprocess_weights(state_dict)


class Qwen25VLTextModel(_QwenVLTextMixin, CausalLMModel):
    """Qwen2.5-VL text-only decoder.

    Extracts the text backbone from the Qwen2.5-VL multimodal model.
    Strips ``language_model.`` weight prefixes and drops ``visual.`` keys.
    For text-only inference the standard 1D RoPE is equivalent to MRoPE
    (all three dimensions are identical for text tokens).
    """


class Qwen3VLTextModel(_QwenVLTextMixin, CausalLMModel):
    """Qwen3-VL text-only decoder.

    Extends Qwen2.5-VL text decoder with Q/K normalization (RMSNorm on
    query and key projections), configured via ``attn_qk_norm=True``.
    """


# Full VL models — multimodal (text + vision).


class Qwen25VLCausalLMModel(Qwen25VLTextModel):
    """Qwen2.5-VL vision-language model.

    Currently exports the text decoder component only.
    """

    category: str = "Multimodal"


class _Qwen3VLTextModel(nn.Module):
    """Qwen3-VL text model with DeepStack injection and MRoPE.

    After specific decoder layers, adds visual features from DeepStack at
    positions corresponding to image tokens.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.image_token_id = config.image_token_id or 0
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)
        self.input_mixer = InputMixer(
            image_token_id=config.image_token_id or 0,
        )

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
        inputs_embeds=None,
        vision_embeddings=None,
        deepstack_visual_embeds: list | None = None,
    ):
        if vision_embeddings is not None and inputs_embeds is None:
            text_embeddings = self.embed_tokens(op, input_ids)
            hidden_states = self.input_mixer(
                op, text_embeddings, vision_embeddings, input_ids,
            )
        elif inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

        attention_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Visual position mask for DeepStack injection
        if deepstack_visual_embeds is not None:
            visual_mask = op.Equal(
                input_ids,
                op.Constant(value_int=self.image_token_id),
            )
            # Expand to [batch, seq, 1] for broadcasting
            visual_mask_3d = op.Unsqueeze(visual_mask, [-1])

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer_idx, (layer, past_kv) in enumerate(zip(self.layers, past_kvs)):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

            # DeepStack: add intermediate vision features at image positions
            if (
                deepstack_visual_embeds is not None
                and layer_idx < len(deepstack_visual_embeds)
            ):
                ds_embeds = deepstack_visual_embeds[layer_idx]
                # Scatter vision features at visual token positions
                # ds_embeds: (num_visual_tokens, hidden_size)
                # Use cumsum of mask to index into ds_embeds
                mask_int = op.Cast(visual_mask, to=7)  # INT64
                cumsum = op.CumSum(mask_int, op.Constant(value_int=1))
                indices = op.Sub(cumsum, op.Constant(value_int=1))
                indices = op.Clip(indices, op.Constant(value_int=0))
                # Expand ds_embeds with batch dim: (1, num_visual_tokens, hidden_size)
                ds_embeds_3d = op.Unsqueeze(ds_embeds, [0])
                # Gather at computed indices
                indices_3d = op.Unsqueeze(indices, [-1])
                hidden_dim = op.Shape(ds_embeds_3d, start=2, end=3)
                ones_shape = op.Concat(
                    op.Constant(value_ints=[1, 1]),
                    hidden_dim,
                    axis=0,
                )
                gather_idx = op.Expand(indices_3d, ones_shape)
                scattered_ds = op.GatherElements(ds_embeds_3d, gather_idx, axis=1)
                # Add at visual positions only
                hidden_states = op.Add(
                    hidden_states,
                    op.Where(visual_mask_3d, scattered_ds, op.Constant(value_float=0.0)),
                )

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class _Qwen3VLForMultimodalLM(nn.Module):
    """Qwen3-VL causal LM with DeepStack-aware text decoder.

    Accepts ``vision_embeddings`` for input mixing and
    ``deepstack_visual_embeds`` for intermediate layer injection.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = _Qwen3VLTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
        vision_embeddings=None,
        deepstack_visual_embeds: list | None = None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            vision_embeddings=vision_embeddings,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        logits = self.lm_head(op, hidden_states)
        return logits, present_key_values


class Qwen3VLCausalLMModel(nn.Module):
    """Qwen3-VL vision-language model with packed-attention vision encoder.

    Combines a Qwen3-VL ViT vision encoder with a Qwen3-VL text decoder.
    The vision encoder processes packed image/video patches through Conv3d
    embedding, rotary-embedded transformer blocks with packed attention,
    spatial merge, and DeepStack intermediate feature extraction.

    The text decoder uses interleaved MRoPE for 3D positional encoding
    (temporal, height, width) and injects DeepStack vision features into
    early decoder layers at image token positions.

    Weight names match HuggingFace convention:
    ``visual.*`` for vision encoder, ``language_model.*`` for text decoder.
    """

    default_task: str = "qwen3-vl-vision-language"
    category: str = "Multimodal"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config

        # Vision encoder — uses ``visual.*`` weight prefix
        assert config.vision_hidden_size is not None
        assert config.vision_num_hidden_layers is not None
        assert config.vision_num_attention_heads is not None
        self.visual = Qwen3VLVisionModel(
            depth=config.vision_num_hidden_layers,
            hidden_size=config.vision_hidden_size,
            intermediate_size=config.vision_intermediate_size or config.vision_hidden_size * 4,
            num_heads=config.vision_num_attention_heads,
            patch_size=config.vision_patch_size or 16,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.vision_in_channels,
            out_hidden_size=config.vision_out_hidden_size or config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            deepstack_visual_indexes=config.deepstack_visual_indexes or [],
        )

        # Text decoder — uses ``language_model.*`` weight prefix
        self.language_model = _Qwen3VLForMultimodalLM(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        pixel_values,
        cu_seqlens,
        rotary_pos_ids,
        vision_pos_embeds,
        past_key_values: list | None = None,
    ):
        """Full vision-language forward pass.

        Args:
            op: OpBuilder instance.
            input_ids: Text input token IDs ``(batch, seq_len)``.
            attention_mask: ``(batch, past_seq_len + seq_len)``.
            position_ids: MRoPE 3D positions ``(3, batch, seq_len)``.
            pixel_values: Flattened image patches
                ``(total_patches, C * T_p * P * P)``.
            cu_seqlens: Cumulative sequence lengths for vision packed
                attention ``(num_sub_seqs + 1,)``.
            rotary_pos_ids: 2D vision rotary position IDs
                ``(total_patches, 2)`` with ``[h_pos, w_pos]``.
            vision_pos_embeds: Precomputed interpolated position embeddings
                ``(total_patches, vision_hidden_size)``.
            past_key_values: Optional KV cache.

        Returns:
            Tuple of ``(logits, present_key_values)``.
        """
        # Vision encoding
        vision_outputs = self.visual(
            op,
            hidden_states=pixel_values,
            cu_seqlens=cu_seqlens,
            rotary_pos_ids=rotary_pos_ids,
            vision_pos_embeds=vision_pos_embeds,
        )

        # Separate merged features from deepstack features
        if isinstance(vision_outputs, tuple):
            vision_embeddings = vision_outputs[0]
            deepstack_features = list(vision_outputs[1:]) if len(vision_outputs) > 1 else None
        else:
            vision_embeddings = vision_outputs
            deepstack_features = None

        # Add batch dim to vision embeddings for InputMixer:
        # (num_merged_tokens, hidden) → (1, num_merged_tokens, hidden)
        vision_embeddings = op.Unsqueeze(vision_embeddings, [0])

        logits, present_key_values = self.language_model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            vision_embeddings=vision_embeddings,
            deepstack_visual_embeds=deepstack_features,
        )
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map HuggingFace weight names to the ONNX model's parameter names.

        HF keys use ``model.`` prefix and flatten the language model:
        ``model.language_model.layers.*``, ``model.visual.*``.
        Our model uses ``language_model.model.layers.*``, ``visual.*``.
        """
        renamed: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            new_key = key
            # Strip outer ``model.`` prefix
            if new_key.startswith("model."):
                new_key = new_key[len("model."):]
            # Skip pos_embed — interpolated on the host, not in the graph
            if "pos_embed" in new_key and "visual" in key:
                continue
            # HF flattens language_model.model → language_model; restore it
            if new_key.startswith("language_model.") and not new_key.startswith(
                "language_model.lm_head"
            ):
                new_key = new_key.replace(
                    "language_model.", "language_model.model.", 1
                )
            renamed[new_key] = value

        # Handle weight tying
        config = self.config
        if config.tie_word_embeddings:
            embed_key = "language_model.model.embed_tokens.weight"
            head_key = "language_model.lm_head.weight"
            if head_key not in renamed and embed_key in renamed:
                renamed[head_key] = renamed[embed_key]
            elif embed_key not in renamed and head_key in renamed:
                renamed[embed_key] = renamed[head_key]
        return renamed
