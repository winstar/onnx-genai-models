# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""LLaVA multimodal model (vision + text).

Combines a CLIP/SigLIP vision encoder with a Llama-family text model via a
two-layer MLP projector and input mixer. Used by: llava, llava_next,
llava_onevision, and other models with the same CLIP+MLP+LLM pattern.

Parameter names match HuggingFace's convention directly:
- vision_tower.vision_model.* (VisionModel wraps with inner vision_model)
- multi_modal_projector.linear_1/2.*
- language_model.model.* / language_model.lm_head.*
"""

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    InputMixer,
    MLPMultiModalProjector,
    VisionModel,
)
from onnx_genai_models.models.base import CausalLMModel, TextModel


class _LLaVATextModelForMultimodal(TextModel):
    """Text model with vision embedding mixing via InputMixer."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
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
    ):
        if vision_embeddings is not None and inputs_embeds is None:
            text_embeddings = self.embed_tokens(op, input_ids)
            inputs_embeds = self.input_mixer(op, text_embeddings, vision_embeddings, input_ids)
        return super().forward(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
        )


class _LLaVACausalLM(CausalLMModel):
    """CausalLM extended with vision embedding mixing."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        self.model = _LLaVATextModelForMultimodal(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
        inputs_embeds=None,
        vision_embeddings=None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            vision_embeddings=vision_embeddings,
        )
        logits = self.lm_head(op, hidden_states)
        return logits, present_key_values


class LLaVAModel(nn.Module):
    """LLaVA vision-language model: CLIP vision tower + MLP projector + LLM.

    Architecture:
    1. Vision tower encodes images into patch embeddings
    2. MLP projector maps vision embeddings to text hidden dim
    3. InputMixer replaces image placeholder tokens with vision embeddings
    4. LLM processes the combined sequence

    Used by: llava, llava_next, llava_onevision
    """

    default_task: str = "vision-language"
    category: str = "Multimodal"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.vision_tower = VisionModel(config)
        self.multi_modal_projector = MLPMultiModalProjector(
            vision_hidden_size=config.vision_hidden_size,
            text_hidden_size=config.hidden_size,
        )
        self.language_model = _LLaVACausalLM(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        pixel_values,
        past_key_values: list | None = None,
    ):
        vision_features = self.vision_tower(op, pixel_values)
        vision_embeddings = self.multi_modal_projector(op, vision_features)

        logits, present_key_values = self.language_model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            vision_embeddings=vision_embeddings,
        )
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Preprocess weights, handling weight tying.

        Parameter names in the module tree match HuggingFace's naming
        convention (``vision_tower.vision_model.*``, ``multi_modal_projector.*``,
        ``language_model.*``), so no renaming is needed.
        """
        # Handle weight tying
        if self.config.tie_word_embeddings:
            embed_key = "language_model.model.embed_tokens.weight"
            head_key = "language_model.lm_head.weight"
            if head_key not in state_dict and embed_key in state_dict:
                state_dict[head_key] = state_dict[embed_key]

        return state_dict
