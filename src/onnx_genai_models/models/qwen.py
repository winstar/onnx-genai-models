# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from onnx_genai_models.models.base import CausalLMModel


class QwenCausalLMModel(CausalLMModel):
    """Qwen (v1) model. Identical architecture to the standard CausalLMModel."""


class Qwen3CausalLMModel(CausalLMModel):
    """Qwen3 model with Q/K normalization.

    Uses RMSNorm on query and key projections before attention,
    configured via attn_qk_norm=True in ArchitectureConfig.
    """


class Qwen25VLCausalLMModel(CausalLMModel):
    """Qwen2.5-VL text decoder for vision-language generation.

    Extracts the text backbone from the Qwen2.5-VL multimodal model.
    Strips ``language_model.`` weight prefixes and drops ``visual.`` keys.
    For text-only inference the standard 1D RoPE is equivalent to MRoPE
    (all three dimensions are identical for text tokens).
    """

    default_task: str = "vision-language"
    category: str = "Multimodal"

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        # Handle language_model prefix from multimodal model
        for key in list(state_dict.keys()):
            if "language_model." in key:
                new_key = key.replace("language_model.", "")
                state_dict[new_key] = state_dict.pop(key)
            elif "visual." in key:
                state_dict.pop(key)
        return super().preprocess_weights(state_dict)


class Qwen3VLCausalLMModel(Qwen25VLCausalLMModel):
    """Qwen3-VL text decoder for vision-language generation.

    Extends Qwen2.5-VL with Q/K normalization (RMSNorm on query and key
    projections), configured via ``attn_qk_norm=True``.  Inherits MRoPE-
    compatible weight preprocessing from :class:`Qwen25VLCausalLMModel`.
    """
