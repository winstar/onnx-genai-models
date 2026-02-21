# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite rules for replacing block-diagonal packed attention with custom ops.

The Qwen3-VL vision encoder uses a block-diagonal attention mask to prevent
cross-image attention in packed sequences. This module provides rewrite rules
that match the block-diagonal attention pattern and replace it with a
``com.microsoft::PackedMultiHeadAttention`` custom op for better runtime
performance.

These rules are **not applied by default**. Apply them post-export::

    from onnx_genai_models.rewrite_rules import packed_attention_rules
    from onnxscript.rewriter import rewrite

    model = build("Qwen/Qwen3-VL-2B-Instruct")
    rewrite(model, rules=packed_attention_rules())
"""

from __future__ import annotations


def packed_attention_rules() -> list:
    """Return rewrite rules for packed attention optimisation.

    The rules match the block-diagonal attention pattern used in the
    Qwen3-VL vision encoder (segment-based masking via cu_seqlens) and
    replace it with a ``com.microsoft::PackedMultiHeadAttention`` custom op.

    Returns:
        List of onnxscript rewriter rules (currently empty — placeholder
        for future implementation).

    .. note::

        This is a placeholder. The actual rewrite rule implementation
        requires matching the specific ONNX subgraph pattern for
        block-diagonal attention (segment_ids computation + Where mask +
        Attention op) and replacing it with the custom op.
    """
    # TODO: Implement the actual rewrite rule.
    # The pattern to match:
    #   1. Range → Unsqueeze → GreaterOrEqual(positions, cu_seqlens)
    #   2. ReduceSum → Sub → segment_ids
    #   3. Equal(segment_ids_row, segment_ids_col) → Where(same_segment, 0, -10000)
    #   4. Attention(q, k, v, attn_bias, ...)
    #
    # Replace with:
    #   PackedMultiHeadAttention(q, k, v, cu_seqlens, ...)
    return []
