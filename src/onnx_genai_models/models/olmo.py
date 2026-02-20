from __future__ import annotations

import onnx_ir as ir

import numpy as np

from onnx_genai_models.models.base import CausalLMModel


class OLMoCausalLMModel(CausalLMModel):
    """OLMo model with weight initialization preprocessing.

    OLMo models may have missing LayerNorm weights/biases that need to
    be initialized to ones/zeros respectively.
    """

    def preprocess_weights(
        self, state_dict: dict[str, ir.TensorProtocol]
    ) -> dict[str, ir.TensorProtocol]:
        state_dict = super().preprocess_weights(state_dict)

        # Initialize missing layernorm weights to ones and biases to zeros
        for name, param in self.named_parameters():
            if name not in state_dict:
                if "layernorm" in name or "norm" in name:
                    if "weight" in name:
                        state_dict[name] = ir.tensor(
                            np.ones(list(param.shape), dtype=np.float32)
                        )
                    elif "bias" in name:
                        state_dict[name] = ir.tensor(
                            np.zeros(list(param.shape), dtype=np.float32)
                        )
        return state_dict
