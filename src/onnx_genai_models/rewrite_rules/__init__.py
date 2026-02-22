# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite rules for optional graph transformations.

These rules are **not applied by default**. Users can apply them after
model export to replace standard ONNX patterns with optimised custom ops.

Example::

    from onnx_genai_models.rewrite_rules import group_query_attention_rules, skip_norm_rules
    from onnxscript.rewriter import rewrite

    model = build("Qwen/Qwen3-0.6B")
    rewrite(model, pattern_rewrite_rules=group_query_attention_rules())
    rewrite(model, pattern_rewrite_rules=skip_norm_rules())
"""

__all__ = [
    "group_query_attention_rules",
    "packed_attention_rules",
    "skip_norm_rules",
]

from onnx_genai_models.rewrite_rules._group_query_attention import group_query_attention_rules
from onnx_genai_models.rewrite_rules._packed_attention import packed_attention_rules
from onnx_genai_models.rewrite_rules._skip_norm import skip_norm_rules
