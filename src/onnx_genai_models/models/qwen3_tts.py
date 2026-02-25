# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS: Text-to-speech with Qwen3-like talker and code predictor.

Architecture:
  - Talker: Qwen3 transformer with dual embeddings (text + audio codes),
    interleaved MRoPE, QK norm, and multi-head output (16 code groups).
  - Code Predictor: Small Qwen3-like transformer predicting remaining
    audio code groups from talker hidden states.

The talker generates audio codes autoregressively. Each step produces
16 code groups: the first from the talker's first lm_head, the rest
from the code predictor.

Reference: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
HuggingFace class: Qwen3TTSForConditionalGeneration
"""

from __future__ import annotations

import torch

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.models.base import CausalLMModel


class Qwen3TTSTalkerCausalLMModel(CausalLMModel):
    """Qwen3-TTS talker causal language model.

    Generates audio codes autoregressively using dual embeddings
    (text tokens + audio codes). Uses interleaved MRoPE for position
    encoding and produces output from the first code group head.

    For full multi-head TTS inference, a custom task is needed.

    HuggingFace class: ``Qwen3TTSTalkerForConditionalGeneration``
    """

    default_task: str = "text-generation"
    category: str = "Audio"
    config_class: type = ArchitectureConfig

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map HuggingFace talker weights.

        HF naming: ``model.*``, ``lm_heads.0.*``
        ONNX naming: ``model.*``, ``lm_head.*``

        Drops code predictor weights (separate model) and
        extra lm_heads beyond the first.
        """
        cleaned: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            # Map first lm_head
            if key.startswith("lm_heads.0."):
                new_key = key.replace("lm_heads.0.", "lm_head.")
                cleaned[new_key] = value
                continue

            # Drop remaining lm_heads (for now — full multi-head
            # support needs a custom task)
            if key.startswith("lm_heads."):
                continue

            # Drop code predictor weights (separate model)
            if key.startswith("code_predictor."):
                continue

            # Drop text embedding weights (used for combined embedding
            # in full TTS pipeline, not needed for decoder-only export)
            if key.startswith(
                "text_embed_tokens."
            ) or key.startswith("text_projection."):
                continue

            cleaned[key] = value

        # Weight tying
        if self.config.tie_word_embeddings:
            embed_key = "model.embed_tokens.weight"
            lm_key = "lm_head.weight"
            if embed_key in cleaned and lm_key not in cleaned:
                cleaned[lm_key] = cleaned[embed_key]
            elif lm_key in cleaned and embed_key not in cleaned:
                cleaned[embed_key] = cleaned[lm_key]

        return cleaned


class Qwen3TTSForConditionalGeneration(Qwen3TTSTalkerCausalLMModel):
    """Qwen3-TTS top-level composite model.

    Contains the talker model. The speaker encoder and full
    multi-head code prediction pipeline require custom tasks
    and are not yet supported in the single-model export.

    For basic export, this wraps the talker as a standard causal LM.
    HF weights arrive with a ``talker.`` prefix that is stripped
    before delegating to ``Qwen3TTSTalkerCausalLMModel``.

    HuggingFace class: ``Qwen3TTSForConditionalGeneration``
    """

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Route weights to talker sub-model.

        HF weights have ``talker.`` prefix. Strip it and delegate
        to the talker's preprocessing.
        """
        stripped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith("talker."):
                stripped[key[len("talker.") :]] = value
            # Drop non-talker weights (speaker encoder, etc.)

        return super().preprocess_weights(stripped)
