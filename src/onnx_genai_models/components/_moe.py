"""Mixture of Experts (MoE) components."""
from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._mlp import MLP


class MoEGate(nn.Module):
    """Top-k expert routing gate.

    Projects hidden states to expert logits, selects top-k experts per token,
    and returns normalized routing weights.
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter([num_experts, hidden_size], name="weight")

    def forward(self, op: builder.OpBuilder, hidden_states):
        # router_logits: [batch, seq, num_experts]
        weight_t = op.Transpose(self.weight, perm=[1, 0])
        router_logits = op.MatMul(hidden_states, weight_t)
        # Select top-k experts
        routing_weights, selected_experts = op.TopK(
            router_logits, self.top_k, axis=-1, _outputs=2
        )
        routing_weights = op.Softmax(routing_weights, axis=-1)
        return routing_weights, selected_experts, router_logits


class MoELayer(nn.Module):
    """Mixture of Experts layer.

    Routes each token to top-k experts via a gating mechanism, applies
    each expert MLP, and accumulates weighted results.

    Uses loop-over-experts dispatch: each expert processes all tokens,
    then results are masked and weighted. This produces a correct ONNX
    graph with proper weight names for all experts.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        assert config.num_local_experts is not None
        assert config.num_experts_per_tok is not None
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.gate = MoEGate(config.hidden_size, self.num_experts, self.top_k)
        self.experts: list[MLP] = []
        for i in range(self.num_experts):
            expert = MLP(config)
            setattr(self, f"experts.{i}", expert)
            self.experts.append(expert)

    def forward(self, op: builder.OpBuilder, hidden_states):
        # Route tokens to experts
        # routing_weights: [batch, seq, top_k]
        # selected_experts: [batch, seq, top_k] (expert indices)
        routing_weights, selected_experts, _ = self.gate(op, hidden_states)

        # Loop-over-experts dispatch:
        # For each expert, compute its MLP output for all tokens, then
        # accumulate weighted by the routing weight where this expert
        # was selected.
        result = None
        for expert_idx, expert in enumerate(self.experts):
            expert_output = expert(op, hidden_states)
            # Build a mask: 1 where selected_experts == expert_idx, 0 otherwise
            expert_id = op.Constant(value_int=expert_idx)
            # match: [batch, seq, top_k] bool
            match = op.Equal(selected_experts, expert_id)
            match_float = op.Cast(match, to=1)  # FLOAT
            # weight for this expert: sum of routing_weights where matched
            # [batch, seq, top_k] * [batch, seq, top_k] → sum → [batch, seq]
            weighted = op.Mul(routing_weights, match_float)
            weight = op.ReduceSum(weighted, [-1], keepdims=False)
            # [batch, seq, 1] for broadcast
            weight = op.Unsqueeze(weight, [-1])
            contribution = op.Mul(expert_output, weight)
            if result is None:
                result = contribution
            else:
                result = op.Add(result, contribution)

        return result
