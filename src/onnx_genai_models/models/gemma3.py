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
        self.language_model = Gemma3CausalLMModel(config)
        self.input_mixer = InputMixer(
            image_token_id=config.image_token_id or 0,
        )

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
        text_embeddings = self.language_model.model.embed_tokens(op, input_ids)

        # Mix vision into text at placeholder positions
        mixed_embeddings = self.input_mixer(op, text_embeddings, vision_embeddings, input_ids)

        # Run text model from embeddings (bypass embed_tokens)
        position_embeddings_dict = {
            "full_attention": self.language_model.model.rotary_emb(op, position_ids),
            "sliding_attention": self.language_model.model.rotary_emb_local(op, position_ids),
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
                sliding_window=self.language_model.model.sliding_window,
            ),
        }

        hidden_states = mixed_embeddings
        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.language_model.model.layers)
        for layer, layer_type, past_kv in zip(
            self.language_model.model.layers,
            self.language_model.model.layer_types,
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

        hidden_states = self.language_model.model.norm(op, hidden_states)
        logits = self.language_model.lm_head(op, hidden_states)
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Rename HuggingFace weight keys to match our model's naming.

        Mappings:
        - ``language_model.model.X`` → ``X``
        - ``vision_tower.vision_model.X`` → ``vision_tower.X``
        - ``multi_modal_projector.mm_input_projection_weight`` →
          ``multi_modal_projector.weight``
        - ``multi_modal_projector.mm_soft_emb_norm.X`` →
          ``multi_modal_projector.norm.X``
        """
        renamed: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            new_key = key
            if new_key.startswith("language_model.model."):
                new_key = new_key[len("language_model.model."):]
            elif new_key.startswith("vision_tower.vision_model."):
                new_key = "vision_tower." + new_key[len("vision_tower.vision_model."):]
            if new_key == "multi_modal_projector.mm_input_projection_weight":
                new_key = "multi_modal_projector.weight"
            elif new_key.startswith("multi_modal_projector.mm_soft_emb_norm."):
                new_key = new_key.replace(
                    "multi_modal_projector.mm_soft_emb_norm.",
                    "multi_modal_projector.norm.",
                )
            renamed[new_key] = value
        # Handle weight tying
        if self.config.tie_word_embeddings:
            if "lm_head.weight" not in renamed and "embed_tokens.weight" in renamed:
                renamed["lm_head.weight"] = renamed["embed_tokens.weight"]
        return renamed
