# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections import OrderedDict

from onnxscript import nn
from onnxscript._internal import builder


def silu(op: builder.OpBuilder, x):
    """SiLU (Swish) activation: x * sigmoid(x)."""
    return op.Mul(x, op.Sigmoid(x))


def gelu(op: builder.OpBuilder, x):
    """GELU activation using the 'none' approximation."""
    return op.Gelu(x)


def gelu_tanh(op: builder.OpBuilder, x):
    """GELU activation using the tanh approximation."""
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    coeff = math.sqrt(2.0 / math.pi)
    x3 = op.Pow(x, 3)
    inner = op.Mul(coeff, op.Add(x, op.Mul(0.044715, x3)))
    return op.Mul(0.5, op.Mul(x, op.Add(1.0, op.Tanh(inner))))


def relu(op: builder.OpBuilder, x):
    """ReLU activation."""
    return op.Relu(x)


def relu2(op: builder.OpBuilder, x):
    """Squared ReLU activation: relu(x)^2."""
    r = op.Relu(x)
    return op.Mul(r, r)


def quick_gelu(op: builder.OpBuilder, x):
    """QuickGELU activation: x * sigmoid(1.702 * x)."""
    return op.Mul(x, op.Sigmoid(op.Mul(1.702, x)))


def mish(op: builder.OpBuilder, x):
    """Mish activation: x * tanh(softplus(x))."""
    softplus = op.Softplus(x)
    return op.Mul(x, op.Tanh(softplus))


def sigmoid(op: builder.OpBuilder, x):
    """Sigmoid activation."""
    return op.Sigmoid(x)


def tanh(op: builder.OpBuilder, x):
    """Tanh activation."""
    return op.Tanh(x)


def linear(op: builder.OpBuilder, x):
    """Linear (identity) activation."""
    return x


# Mapping from activation string names to functions.
# Each function takes (op: builder.OpBuilder, x) and returns the activated tensor.
ACT2FN: OrderedDict[str, callable] = OrderedDict(
    {
        "gelu": gelu,
        "gelu_fast": gelu_tanh,
        "gelu_new": gelu_tanh,
        "gelu_pytorch_tanh": gelu_tanh,
        "linear": linear,
        "mish": mish,
        "quick_gelu": quick_gelu,
        "relu": relu,
        "relu2": relu2,
        "sigmoid": sigmoid,
        "silu": silu,
        "swish": silu,
        "tanh": tanh,
    }
)


def get_activation(activation_string: str):
    """Get an activation function by name.

    Returns a callable with signature (op: builder.OpBuilder, x) -> result.
    """
    if activation_string in ACT2FN:
        return ACT2FN[activation_string]
    raise KeyError(
        f"function {activation_string} not found in ACT2FN mapping {list(ACT2FN.keys())}"
    )


class SiLU(nn.Module):
    """SiLU (Swish) activation as an nn.Module.

    Useful as a child in ``nn.Sequential`` where a Module is needed.
    """

    def forward(self, op: builder.OpBuilder, x):
        return op.Mul(x, op.Sigmoid(x))
