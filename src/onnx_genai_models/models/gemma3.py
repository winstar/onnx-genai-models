# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma3 multimodal model (vision + text).

Combines a SigLIP vision encoder with the Gemma3 text model via a
multimodal projector and input mixer. Produces a ModelPackage with
separate vision_encoder and text_decoder components.
"""

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Gemma3MultiModalProjector,
    InputMixer,
    VisionModel,
)
from onnx_genai_models.models.gemma3_text import (
    Gemma3CausalLMModel,
    Gemma3RMSNorm,
    Gemma3TextModel,
)


class _Gemma3ForMultimodalLM(Gemma3CausalLMModel):
    """Gemma3 causal LM extended with vision embedding mixing.

    Accepts ``vision_embeddings`` in ``forward()``.  When provided, text
    embeddings are computed first, then vision embeddings replace image-
    placeholder tokens via :class:`InputMixer` before the decoder runs.
    This keeps the mixing inside the ``__call__`` chain so that all
    parameter names receive the correct hierarchical prefix.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        # Override model with the multimodal-aware text model
        self.model = _Gemma3TextModelForMultimodal(config)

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


class _Gemma3TextModelForMultimodal(Gemma3TextModel):
    """Gemma3 text model that mixes vision embeddings into text embeddings.

    When ``vision_embeddings`` is passed to ``forward()``, text embeddings
    are computed, then image-placeholder tokens are replaced with the
    projected vision features before the decoder layers run.
    """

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


class Gemma3MultiModalModel(nn.Module):
    """Gemma 3 vision-language model with SigLIP vision tower, multimodal projector, and text decoder.

    The vision tower (SigLIP) encodes images into patch embeddings.
    The multimodal projector maps vision embeddings to text hidden dim.
    The input mixer replaces image placeholder tokens with vision embeddings.
    The text model then processes the combined sequence.

    For ModelPackage export, this can be split into:
    - vision_encoder: VisionModel + projector
    - text_decoder: Gemma3CausalLMModel
    """

    default_task: str = "vision-language"
    category: str = "Multimodal"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.vision_tower = VisionModel(config)
        patches_per_image = config.vision_image_size // config.vision_patch_size
        self.multi_modal_projector = Gemma3MultiModalProjector(
            vision_hidden_size=config.vision_hidden_size,
            text_hidden_size=config.hidden_size,
            patches_per_image=patches_per_image,
            tokens_per_image=config.mm_tokens_per_image or patches_per_image**2,
            norm=Gemma3RMSNorm(
                config.vision_hidden_size,
                eps=getattr(config, "vision_norm_eps", config.rms_norm_eps),
            ),
        )
        # Store as language_model so weight names become
        # language_model.model.* and language_model.lm_head.*
        self.language_model = _Gemma3ForMultimodalLM(config)

    def forward(
        self,
        op: builder.OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        pixel_values,
        past_key_values: list | None = None,
    ):
        # Encode vision
        vision_features = self.vision_tower(op, pixel_values)
        vision_embeddings = self.multi_modal_projector(op, vision_features)

        # Run the language model, passing vision embeddings for mixing.
        # The language model's __call__ pushes the correct naming context
        # so all parameters get their full hierarchical names.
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

        Parameter names in the module tree now match HuggingFace's naming
        convention (``language_model.model.*``, ``vision_tower.vision_model.*``,
        ``multi_modal_projector.mm_*``), so no renaming is needed.
        """
        # Handle weight tying
        if self.config.tie_word_embeddings:
            embed_key = "language_model.model.embed_tokens.weight"
            head_key = "language_model.lm_head.weight"
            if head_key not in state_dict and embed_key in state_dict:
                state_dict[head_key] = state_dict[embed_key]
        return state_dict
