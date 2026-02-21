# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal import builder


class Linear(nn.Module):
    """Linear (fully-connected) layer using ONNX ops."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ):
        super().__init__()
        self.weight = nn.Parameter([out_features, in_features])
        self.bias = nn.Parameter([out_features]) if bias else None

    def forward(self, op: builder.OpBuilder, x):
        w_t = op.Transpose(self.weight, perm=[1, 0])
        result = op.MatMul(x, w_t)
        if self.bias is not None:
            result = op.Add(result, self.bias)
        return result


class Embedding(nn.Module):
    """Embedding layer using ONNX Gather op."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
    ):
        super().__init__()
        self.weight = nn.Parameter([num_embeddings, embedding_dim])
        self.padding_idx = padding_idx

    def forward(self, op: builder.OpBuilder, input_ids):
        return op.Gather(self.weight, input_ids)


class LayerNorm(nn.Module):
    """Layer Normalization using ONNX LayerNormalization op."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter([hidden_size])
        self.bias = nn.Parameter([hidden_size])
        self.eps = eps

    def forward(self, op: builder.OpBuilder, hidden_states):
        return op.LayerNormalization(
            hidden_states,
            self.weight,
            self.bias,
            epsilon=self.eps,
            axis=-1,
        )


def create_attention_bias(
    op: builder.OpBuilder,
    input_ids,
    attention_mask,
    sliding_window: int | None = None,
):
    """Create causal attention bias for use in attention mechanisms.

    Args:
        op: The OpBuilder.
        input_ids: Input tensor of shape (batch_size, query_length).
        attention_mask: Attention mask of shape (batch_size, total_length).
        sliding_window: Optional sliding window size for local attention.

    Returns:
        Attention bias tensor of shape (batch_size, 1, query_length, total_length).
    """
    # cumsum on attention_mask gives indices
    all_indices = op.CumSum(attention_mask, 1)  # axis=1

    # kv_indices: (batch_size, 1, total_length)
    kv_indices = op.Unsqueeze(all_indices, [1])

    # q_indices: take last query_length elements
    # We use Gather with negative indices via dynamic slicing
    # For simplicity, use the full indices and let the Attention op handle masking
    # Actually we need to implement this with shape ops

    # Get query_length from input_ids shape
    input_shape = op.Shape(input_ids)
    query_length = op.Gather(input_shape, 1)  # scalar

    # Slice all_indices to get the last query_length elements
    total_length = op.Gather(op.Shape(attention_mask), 1)  # scalar
    start = op.Sub(total_length, query_length)
    # q_indices_2d: (batch_size, query_length)
    q_indices_2d = op.Slice(
        all_indices, op.Reshape(start, [1]), op.Reshape(total_length, [1]), [1]
    )
    # q_indices: (batch_size, query_length, 1)
    q_indices = op.Unsqueeze(q_indices_2d, [2])

    # Causal mask: q_indices >= kv_indices
    full_mask = op.GreaterOrEqual(q_indices, kv_indices)

    if sliding_window is not None:
        # Also mask out positions too far away
        dist = op.Sub(q_indices, kv_indices)
        within_window = op.Less(dist, sliding_window)
        full_mask = op.And(full_mask, within_window)

    # Combine with attention_mask
    attn_mask_bool = op.Cast(op.Unsqueeze(attention_mask, [1]), to=ir.DataType.BOOL)
    full_mask = op.And(attn_mask_bool, full_mask)

    # Convert to float: 0 where True, -inf where False
    mask_float = op.Cast(full_mask, to=ir.DataType.FLOAT)
    # Where mask is 0, fill with large negative
    neg_inf = op.Mul(
        op.Sub(1.0, mask_float),
        -10000.0,
    )

    # Unsqueeze to (batch_size, 1, query_length, total_length)
    return op.Unsqueeze(neg_inf, [1])
