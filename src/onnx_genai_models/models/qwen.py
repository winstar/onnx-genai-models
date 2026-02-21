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
    """Qwen2.5-VL text model with 3D multi-dimensional RoPE (MRoPE).

    Features:
    - 3D position_ids (temporal, height, width)
    - Dynamic MRoPE cache generation at runtime
    - FP32 forced computation for LayerNorm and RoPE
    - Manual RoPE rotation before attention

    MRoPE splits the head dimension into 3 sections corresponding to
    temporal, height, and width, applying separate rotary embeddings
    to each section.
    """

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
