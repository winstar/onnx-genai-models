from __future__ import annotations

import onnx_ir as ir

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module, Parameter


class RMSNorm(Module):
    """RMS Layer Normalization using ONNX ops."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = Parameter([hidden_size])
        self.variance_epsilon = eps
        self.eps_param = Parameter(
            [], name="eps", data=ir.tensor(eps)
        )

    def forward(self, op: OpBuilder, hidden_states):
        return apply_rms_norm(
            op, hidden_states, self.weight, self.eps_param
        )


def apply_rms_norm(op: OpBuilder, x, weight, eps):
    """Apply RMS normalization using decomposed ONNX ops.

    Args:
        op: The OpBuilder for creating ONNX ops.
        x: Input tensor of shape (batch_size, seq_length, hidden_size).
        weight: Learnable weight tensor of shape (hidden_size,).
        eps: Epsilon value (ir.Value scalar tensor).

    Returns:
        Normalized tensor with the same shape as input.
    """
    # x^2
    x_sq = op.Mul(x, x)
    # mean(x^2, axis=-1, keepdims=True)
    variance = op.ReduceMean(x_sq, [-1], keepdims=True)
    # rsqrt(variance + eps)
    rsqrt = op.Reciprocal(op.Sqrt(op.Add(variance, eps)))
    # normalize
    normed = op.Mul(x, rsqrt)
    return op.Mul(weight, normed)
