# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter

from onnxscript.rewriter import rewrite
from onnxscript.rewriter._rewrite_rule import RewriteRuleSet

from onnx_genai_models import build
from onnx_genai_models.rewrite_rules import group_query_attention_rules


def _count_ops(model) -> Counter:
    return Counter(n.op_type for n in model.graph)


class TestGroupQueryAttentionRules:
    def test_rules_returns_rule_set(self):
        rules = group_query_attention_rules()
        assert isinstance(rules, RewriteRuleSet)

    def test_replaces_attention_with_gqa(self):
        model = build("Qwen/Qwen3-0.6B", load_weights=False)
        counts_before = _count_ops(model)
        assert counts_before["Attention"] == 28

        rewrite(model, pattern_rewrite_rules=group_query_attention_rules())

        counts_after = _count_ops(model)
        assert counts_after.get("Attention", 0) == 0
        assert counts_after["GroupQueryAttention"] == 28

    def test_absorbs_rotary_embedding(self):
        """RotaryEmbedding ops are absorbed into GQA with do_rotary=1."""
        model = build("Qwen/Qwen3-0.6B", load_weights=False)
        counts_before = _count_ops(model)
        assert counts_before["RotaryEmbedding"] == 56

        rewrite(model, pattern_rewrite_rules=group_query_attention_rules())

        counts_after = _count_ops(model)
        assert counts_after.get("RotaryEmbedding", 0) == 0
        assert counts_after["GroupQueryAttention"] == 28

    def test_absorbs_rotary_without_qk_norm(self):
        """Models without QK norm also get rotary absorbed."""
        model = build("HuggingFaceTB/SmolLM2-135M-Instruct", load_weights=False)
        counts_before = _count_ops(model)
        assert counts_before["RotaryEmbedding"] == 60

        rewrite(model, pattern_rewrite_rules=group_query_attention_rules())

        counts_after = _count_ops(model)
        assert counts_after.get("RotaryEmbedding", 0) == 0
        assert counts_after["GroupQueryAttention"] == 30

    def test_preserves_non_matching_model(self):
        """Vision encoder attention (no KV cache) is not replaced."""
        model = build(
            "Qwen/Qwen3-VL-2B-Instruct",
            load_weights=False,
            task="qwen3-vl-vision-language",
        )
        counts_before = _count_ops(model)
        attention_before = counts_before.get("Attention", 0)

        rewrite(model, pattern_rewrite_rules=group_query_attention_rules())

        counts_after = _count_ops(model)
        # Text decoder Attention should be replaced, vision Attention should remain
        gqa_count = counts_after.get("GroupQueryAttention", 0)
        attn_after = counts_after.get("Attention", 0)
        # At least some GQAs should be created (text decoder layers)
        assert gqa_count > 0
        # Vision attention ops should remain (they don't have past_key/value inputs)
        assert attn_after + gqa_count == attention_before
