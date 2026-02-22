# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite rules for replacing ONNX Attention with GroupQueryAttention.

The standard ONNX ``Attention`` op (opset 23) uses an additive attention bias
for causal masking.  The ``com.microsoft::GroupQueryAttention`` custom op used
by ONNX Runtime GenAI replaces this with sequence-length inputs
(``seqlens_k``, ``total_sequence_length``) derived from the attention mask,
and manages the KV cache internally.

These rules are **not applied by default**.  Apply them post-export::

    from onnx_genai_models.rewrite_rules import group_query_attention_rules
    from onnxscript.rewriter import rewrite

    model = build("Qwen/Qwen3-0.6B")
    rewrite(model, pattern_rewrite_rules=group_query_attention_rules())
"""

from __future__ import annotations

import onnx_ir as ir

from onnxscript.rewriter._basics import MatchResult
from onnxscript.rewriter._rewrite_rule import RewriteRuleClassBase, RewriteRuleSet


def _find_attention_mask(attn_bias: ir.Value) -> ir.Value | None:
    """Walk backward from the attention bias to find the ``attention_mask`` graph input.

    Expected chain::

        attention_mask → CumSum → ... → Unsqueeze → attn_bias

    The ``attention_mask`` is the first graph input (no producer) of type
    INT64 found in the ``CumSum`` or ``Unsqueeze(attention_mask)`` branch.
    """
    # attn_bias shape: (batch, 1, q_len, total_len)
    # Walk: Unsqueeze → Mul → Sub → Cast → And → Cast → Unsqueeze → attention_mask
    #                                                                 ↑ graph input
    visited = set()
    queue = [attn_bias]
    while queue:
        val = queue.pop(0)
        if id(val) in visited:
            continue
        visited.add(id(val))
        producer = val.producer()
        if producer is None:
            # Graph input — check if it looks like attention_mask
            if val.dtype == ir.DataType.INT64 and val.shape is not None and len(val.shape) == 2:
                return val
            continue
        for inp in producer.inputs:
            if inp is not None:
                queue.append(inp)
    return None


class AttentionToGroupQueryAttention(RewriteRuleClassBase):
    """Replace ONNX Attention (opset 23) with com.microsoft.GroupQueryAttention.

    **Matched pattern:**

    ``Attention(Q, K, V, attn_bias, past_key, past_value)`` with attributes
    ``q_num_heads``, ``kv_num_heads``, and ``scale``.  Q, K, V are 3-D
    tensors ``(batch, seq, hidden)``.

    **Replacement:**

    ``com.microsoft::GroupQueryAttention(Q, K, V, past_key, past_value,
    seqlens_k, total_sequence_length)`` where:

    - ``seqlens_k = Cast(ReduceSum(attention_mask, axis=1) - 1, to=INT32)``
    - ``total_sequence_length = Cast(Shape(attention_mask)[1], to=INT32)``
    """

    def pattern(self, op, q, k, v, attn_bias, past_key, past_value):
        attn_out, present_key, present_value = op.Attention(
            q, k, v, attn_bias, past_key, past_value,
            _allow_other_attributes=True,
            _outputs=["attn_out", "present_key", "present_value"],
        )
        return attn_out, present_key, present_value

    def check(self, context, attn_bias, attn_out, **_):
        result = MatchResult()

        attn = attn_out.producer()
        if attn is None or attn.op_type != "Attention":
            return result.fail("Expected Attention op")

        if attn.attributes.get_float("scale", None) is None:
            return result.fail("Missing scale attribute")
        if attn.attributes.get_int("q_num_heads", None) is None:
            return result.fail("Missing q_num_heads attribute")
        if attn.attributes.get_int("kv_num_heads", None) is None:
            return result.fail("Missing kv_num_heads attribute")

        # Verify we can trace back to attention_mask
        mask = _find_attention_mask(attn_bias)
        if mask is None:
            return result.fail("Cannot trace attention_mask from attn_bias")

        return result

    def rewrite(self, op, q, k, v, attn_bias, past_key, past_value, attn_out, **_):
        attn = attn_out.producer()
        scale = attn.attributes.get_float("scale")
        num_heads = attn.attributes.get_int("q_num_heads")
        kv_num_heads = attn.attributes.get_int("kv_num_heads")

        attention_mask = _find_attention_mask(attn_bias)

        # seqlens_k = ReduceSum(attention_mask, axis=1) - 1  (INT32)
        axes_1 = op.Constant(value_ints=[1])
        one_1d = op.Constant(value_ints=[1])
        seqlens_k = op.Cast(
            op.Sub(op.ReduceSum(attention_mask, axes_1), one_1d),
            to=6,  # INT32
        )

        # total_sequence_length = Shape(attention_mask)[1]  (INT32)
        idx_1 = op.Constant(value_int=1)
        total_seq_len = op.Cast(
            op.Gather(op.Shape(attention_mask), idx_1, axis=0),
            to=6,  # INT32
        )

        return op.op_multi_out(
            "GroupQueryAttention",
            inputs=[q, k, v, past_key, past_value, seqlens_k, total_seq_len, None, None],
            domain="com.microsoft",
            attributes={
                "num_heads": num_heads,
                "kv_num_heads": kv_num_heads,
                "scale": scale,
                "softcap": 0.0,
                "do_rotary": 0,
                "rotary_interleaved": 0,
            },
            num_outputs=3,
        )


def group_query_attention_rules() -> RewriteRuleSet:
    """Return rules that replace ONNX Attention with GroupQueryAttention.

    These rules match the standard ONNX ``Attention`` op (opset 23) with
    causal attention bias and KV cache inputs, and replace it with the
    Microsoft ``GroupQueryAttention`` custom op used by ONNX Runtime GenAI.

    Returns:
        :class:`RewriteRuleSet` containing the Attention → GQA rule.
    """
    return RewriteRuleSet([AttentionToGroupQueryAttention().rule()])
