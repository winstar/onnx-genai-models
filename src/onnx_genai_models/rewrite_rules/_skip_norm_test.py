# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter

from onnxscript.rewriter import rewrite
from onnxscript.rewriter._rewrite_rule import RewriteRuleSet

from onnx_genai_models import build
from onnx_genai_models.rewrite_rules import skip_norm_rules


def _count_ops(model) -> Counter:
    return Counter(n.op_type for n in model.graph)


class TestSkipNormRules:
    def test_rules_returns_rule_set(self):
        rules = skip_norm_rules()
        assert isinstance(rules, RewriteRuleSet)

    def test_fuses_add_rmsnorm(self):
        pkg = build("Qwen/Qwen3-0.6B", load_weights=False)
        model = pkg["model"]
        counts_before = _count_ops(model)
        assert counts_before["RMSNormalization"] == 113
        assert counts_before["Add"] == 56

        rewrite(model, pattern_rewrite_rules=skip_norm_rules())

        counts_after = _count_ops(model)
        assert counts_after["SkipSimplifiedLayerNormalization"] == 55
        # Last layer's Add → final norm has only 1 consumer, not fused
        assert counts_after["Add"] == 1
        # Remaining RMSNorms: first input_layernorm(1) + final norm(1) + QK norms(56)
        assert counts_after["RMSNormalization"] == 58

    def test_preserves_single_consumer_add(self):
        """Add nodes with only one consumer are not fused."""
        pkg = build("Qwen/Qwen3-0.6B", load_weights=False)
        model = pkg["model"]
        _count_ops(model)  # baseline

        rewrite(model, pattern_rewrite_rules=skip_norm_rules())

        counts_after = _count_ops(model)
        # The 1 remaining Add is the last layer's residual → final norm
        assert counts_after["Add"] == 1
