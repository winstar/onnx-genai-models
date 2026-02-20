from __future__ import annotations

import onnx_ir as ir

import numpy as np

from onnx_genai_models.models.base import CausalLMModel


class InternLM2CausalLMModel(CausalLMModel):
    """InternLM2 model with complex weight preprocessing.

    InternLM2 uses non-standard naming:
    - attention_norm → input_layernorm
    - ffn_norm → post_attention_layernorm
    - feed_forward → mlp (w1→gate_proj, w2→down_proj, w3→up_proj)
    - attention → self_attn (wqkv → q_proj/k_proj/v_proj, wo → o_proj)

    The wqkv weight has a grouped/interleaved layout:
    [num_kv_heads, (num_q_per_kv_group + 2), head_dim, hidden_size]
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
            new_key = key
            # Layer name remapping
            new_key = new_key.replace("attention_norm", "input_layernorm")
            new_key = new_key.replace("ffn_norm", "post_attention_layernorm")
            new_key = new_key.replace("feed_forward.", "mlp.")
            new_key = new_key.replace("attention.", "self_attn.")

            # MLP projection remapping
            new_key = new_key.replace("mlp.w1.", "mlp.gate_proj.")
            new_key = new_key.replace("mlp.w2.", "mlp.down_proj.")
            new_key = new_key.replace("mlp.w3.", "mlp.up_proj.")

            # Output projection remapping
            new_key = new_key.replace("self_attn.wo.", "self_attn.o_proj.")

            if new_key != key:
                state_dict[new_key] = state_dict.pop(key)
                key = new_key

            # Handle combined wqkv projection
            if "self_attn.wqkv.weight" in key:
                weight = state_dict.pop(key).numpy()
                wqkv_grouped = np.reshape(
                    weight,
                    (
                        self.config.num_key_value_heads,
                        group_size,
                        self.config.head_dim,
                        self.config.hidden_size,
                    ),
                )
                q_weight = wqkv_grouped[:, :num_kv_groups, :, :].reshape(
                    q_size, self.config.hidden_size
                )
                k_weight = wqkv_grouped[:, -2, :, :].reshape(
                    kv_size, self.config.hidden_size
                )
                v_weight = wqkv_grouped[:, -1, :, :].reshape(
                    kv_size, self.config.hidden_size
                )

                prefix = key.replace("wqkv.weight", "")
                state_dict[f"{prefix}q_proj.weight"] = ir.tensor(q_weight)
                state_dict[f"{prefix}k_proj.weight"] = ir.tensor(k_weight)
                state_dict[f"{prefix}v_proj.weight"] = ir.tensor(v_weight)

            elif "self_attn.wqkv.bias" in key:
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
                k_bias = bias_grouped[:, -2, :].reshape(kv_size)
                v_bias = bias_grouped[:, -1, :].reshape(kv_size)

                prefix = key.replace("wqkv.bias", "")
                state_dict[f"{prefix}q_proj.bias"] = ir.tensor(q_bias)
                state_dict[f"{prefix}k_proj.bias"] = ir.tensor(k_bias)
                state_dict[f"{prefix}v_proj.bias"] = ir.tensor(v_bias)

        return state_dict
