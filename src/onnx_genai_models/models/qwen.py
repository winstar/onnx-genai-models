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

    Currently exports only the text decoder component.
    """

    default_task: str = "vision-language"
    category: str = "Multimodal"


class Qwen3VLCausalLMModel(Qwen3VLTextModel):
    """Qwen3-VL vision-language model.

    Currently exports only the text decoder component.
    Extends Qwen3-VL text decoder with Q/K normalization.
    """

    default_task: str = "vision-language"
    category: str = "Multimodal"
