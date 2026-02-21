# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from onnx_genai_models.models.base import CausalLMModel


class Phi3CausalLMModel(CausalLMModel):
    """Phi-3 model with weight preprocessing for split qkv and gate_up projections."""

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        state_dict = super().preprocess_weights(state_dict)
        q_size = self.config.num_attention_heads * self.config.head_dim
        kv_size = self.config.num_key_value_heads * self.config.head_dim
        for key in list(state_dict.keys()):
            if "qkv_proj" in key:
                state_dict[key.replace("qkv_proj", "q_proj")] = state_dict[key][:q_size]
                state_dict[key.replace("qkv_proj", "k_proj")] = state_dict[key][
                    q_size : q_size + kv_size
                ]
                state_dict[key.replace("qkv_proj", "v_proj")] = state_dict[key][
                    q_size + kv_size :
                ]
                del state_dict[key]
            elif "gate_up_proj" in key:
                state_dict[key.replace("gate_up_proj", "gate_proj")] = state_dict[key][
                    : self.config.intermediate_size
                ]
                state_dict[key.replace("gate_up_proj", "up_proj")] = state_dict[key][
                    self.config.intermediate_size :
                ]
                del state_dict[key]
        return state_dict
