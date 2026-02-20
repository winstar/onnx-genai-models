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
    create_attention_bias,
)
from onnx_genai_models.models.gemma3_text import Gemma3CausalLMModel, Gemma3RMSNorm


class Gemma3MultiModalModel(nn.Module):
    """Gemma3 multimodal model with vision tower + projector + text model.

    The vision tower (SigLIP) encodes images into patch embeddings.
    The multimodal projector maps vision embeddings to text hidden dim.
    The input mixer replaces image placeholder tokens with vision embeddings.
    The text model then processes the combined sequence.

    For ModelPackage export, this can be split into:
    - vision_encoder: VisionModel + projector
    - text_decoder: Gemma3CausalLMModel
    """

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
        self.language_model = Gemma3CausalLMModel(config)
        self.input_mixer = InputMixer(
            image_token_id=config.image_token_id or 0,
        )
        # Convenience aliases (not stored as sub-modules)
        self._text_model = self.language_model.model
        self._lm_head = self.language_model.lm_head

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

        # Get text embeddings
        text_embeddings = self._text_model.embed_tokens(op, input_ids)

        # Mix vision into text at placeholder positions
        mixed_embeddings = self.input_mixer(op, text_embeddings, vision_embeddings, input_ids)

        # Run text model from embeddings (bypass embed_tokens)
        position_embeddings_dict = {
            "full_attention": self._text_model.rotary_emb(op, position_ids),
            "sliding_attention": self._text_model.rotary_emb_local(op, position_ids),
        }

        attention_bias_dict = {
            "full_attention": create_attention_bias(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
            ),
            "sliding_attention": create_attention_bias(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
                sliding_window=self._text_model.sliding_window,
            ),
        }

        hidden_states = mixed_embeddings
        present_key_values = []
        past_kvs = past_key_values or [None] * len(self._text_model.layers)
        for layer, layer_type, past_kv in zip(
            self._text_model.layers,
            self._text_model.layer_types,
            past_kvs,
        ):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias_dict[layer_type],
                position_embeddings=position_embeddings_dict[layer_type],
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self._text_model.norm(op, hidden_states)
        logits = self._lm_head(op, hidden_states)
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
