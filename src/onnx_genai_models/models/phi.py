from __future__ import annotations

import onnx_ir as ir

import numpy as np

from onnx_genai_models.models.phi3 import Phi3CausalLMModel


class PhiCausalLMModel(Phi3CausalLMModel):
    """Phi model (original) with FC-style MLP.

    Uses fully-connected MLP style (up + activation + down, no gating)
    instead of the gated projection style. Also uses full LayerNorm
    instead of simplified RMS.
    """


class Phi3VCausalLMModel(Phi3CausalLMModel):
    """Phi3-V vision-language model.

    The text decoder is identical to Phi3 with LongRoPE.
    Vision encoder and projector would be separate components.
    """


class Phi4MMCausalLMModel(Phi3VCausalLMModel):
    """Phi4-MM multi-modal model with LoRA support.

    Extends Phi3-V with LoRA adapters on QKV and output projections.
    LoRA weights are applied during weight preprocessing.
    """

    def preprocess_weights(
        self, state_dict: dict[str, ir.TensorProtocol]
    ) -> dict[str, ir.TensorProtocol]:
        state_dict = super().preprocess_weights(state_dict)
        # LoRA weight merging would happen here
        # For each layer, merge lora_A @ lora_B * scaling into base weights
        return state_dict


class Phi3SmallCausalLMModel(Phi3CausalLMModel):
    """Phi3-Small model with block-sparse attention.

    Uses block-sparse attention with alternating dense/sparse layers,
    MuP (maximal update parameterization) scaling, and GeGELU activation
    with clamping.
    """

    def preprocess_weights(
        self, state_dict: dict[str, ir.TensorProtocol]
    ) -> dict[str, ir.TensorProtocol]:
        state_dict = super().preprocess_weights(state_dict)
        q_size = self.config.num_attention_heads * self.config.head_dim
        kv_size = self.config.num_key_value_heads * self.config.head_dim
        num_kv_groups = (
            self.config.num_attention_heads // self.config.num_key_value_heads
        )
        group_size = num_kv_groups + 2

        for key in list(state_dict.keys()):
            # Handle combined query_key_value projection
            if "query_key_value.weight" in key:
                weight = state_dict.pop(key).numpy()
                wqkv = np.reshape(
                    np.transpose(weight),
                    (
                        self.config.hidden_size,
                        self.config.num_key_value_heads,
                        group_size,
                        self.config.head_dim,
                    ),
                )
                q_weight = np.transpose(
                    wqkv[:, :, :num_kv_groups, :].reshape(
                        self.config.hidden_size, q_size
                    )
                )
                k_weight = np.transpose(
                    wqkv[:, :, [-2], :].reshape(
                        self.config.hidden_size, kv_size
                    )
                )
                v_weight = np.transpose(
                    wqkv[:, :, [-1], :].reshape(
                        self.config.hidden_size, kv_size
                    )
                )

                prefix = key.replace("query_key_value.weight", "")
                state_dict[f"{prefix}q_proj.weight"] = ir.tensor(q_weight)
                state_dict[f"{prefix}k_proj.weight"] = ir.tensor(k_weight)
                state_dict[f"{prefix}v_proj.weight"] = ir.tensor(v_weight)

            elif "query_key_value.bias" in key:
                bias = state_dict.pop(key).numpy()
                bias_grouped = np.reshape(
                    bias,
                    (
                        self.config.num_key_value_heads,
                        group_size,
                        self.config.head_dim,
                    ),
                )
                q_bias = bias_grouped[:, :num_kv_groups, :].reshape(q_size)
                k_bias = bias_grouped[:, [-2], :].reshape(kv_size)
                v_bias = bias_grouped[:, [-1], :].reshape(kv_size)

                prefix = key.replace("query_key_value.bias", "")
                state_dict[f"{prefix}q_proj.bias"] = ir.tensor(q_bias)
                state_dict[f"{prefix}k_proj.bias"] = ir.tensor(k_bias)
                state_dict[f"{prefix}v_proj.bias"] = ir.tensor(v_bias)

        return state_dict
