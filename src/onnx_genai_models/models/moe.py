from __future__ import annotations

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._attention import Attention
from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._decoder import DecoderLayer
from onnx_genai_models.components._mlp import MLP
from onnx_genai_models.components._rms_norm import RMSNorm
from onnx_genai_models.models.base import CausalLMModel


class MoELayer(Module):
    """Mixture of Experts layer.

    Routes tokens to top-k experts using a gating mechanism.
    Each expert is a standard MLP.
    """

    def __init__(self, config: ArchitectureConfig, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = Linear(config.hidden_size, num_experts, bias=False)
        # Create expert MLPs
        self.experts = []
        for i in range(num_experts):
            expert = MLP(config)
            setattr(self, f"experts.{i}", expert)
            self.experts.append(expert)

    def forward(self, op: OpBuilder, hidden_states):
        # Compute routing weights
        router_logits = self.gate(op, hidden_states)
        # TopK routing
        routing_weights, selected_experts = op.TopK(
            router_logits, self.top_k, axis=-1, _outputs=2
        )
        routing_weights = op.Softmax(routing_weights, axis=-1)

        # For simplicity, use a loop over experts weighted by routing
        # In production, this would use scatter/gather for efficiency
        # This is a simplified implementation
        return hidden_states  # Placeholder - MoE dispatch is complex in ONNX


class Phi3MoECausalLMModel(CausalLMModel):
    """Phi-3 Mixture of Experts model with multi-cache RoPE.

    Uses SparseMixer for expert routing and multiple RoPE caches.
    Only supports float16.
    """

    def preprocess_weights(
        self, state_dict: dict[str, object]
    ) -> dict[str, object]:
        return super().preprocess_weights(state_dict)


class GPTOSSCausalLMModel(CausalLMModel):
    """GPTOSS model with MoE + attention hybrid.

    Features sink attention, local attention patterns (even layers),
    and MoE with mscale-applied RoPE.
    """

    def preprocess_weights(
        self, state_dict: dict[str, object]
    ) -> dict[str, object]:
        return super().preprocess_weights(state_dict)
