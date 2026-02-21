# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests: numerical accuracy of ONNX models vs HuggingFace PyTorch.

These tests download real model weights and compare single-forward-pass logits.
They require network access and significant memory. Run with::

    pytest tests/integration_test.py -m integration
"""

from __future__ import annotations

import numpy as np
import pytest

from onnx_genai_models._testing.comparison import assert_logits_close
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import load_torch_model, torch_forward

# Small models suitable for CI / local testing
_MODELS = [
    pytest.param(
        "Qwen/Qwen2.5-0.5B",
        id="qwen2.5-0.5b",
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _MODELS)
class TestForwardNumerical:
    """Compare single forward pass logits between ONNX and PyTorch."""

    def test_prefill_logits_match(self, model_id: str):
        """First forward pass (prefill) with a short prompt."""
        from onnx_genai_models import build

        # Build ONNX model with weights
        onnx_model = build(model_id, load_weights=True)

        # Load reference PyTorch model
        torch_model, tokenizer = load_torch_model(model_id)
        config_from_build = _get_config(model_id)

        # Tokenize a test prompt
        prompt = "The capital of France is"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # Run PyTorch forward
        torch_logits, _ = torch_forward(torch_model, input_ids, attention_mask, position_ids)

        # Run ONNX forward
        session = OnnxModelSession(onnx_model)
        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        # Add empty past KV cache
        for i in range(config_from_build.num_hidden_layers):
            feeds[f"past_key_values.{i}.key"] = np.zeros(
                (1, config_from_build.num_key_value_heads, 0, config_from_build.head_dim),
                dtype=np.float32,
            )
            feeds[f"past_key_values.{i}.value"] = np.zeros(
                (1, config_from_build.num_key_value_heads, 0, config_from_build.head_dim),
                dtype=np.float32,
            )
        onnx_outputs = session.run(feeds)
        onnx_logits = onnx_outputs["logits"]
        session.close()

        assert_logits_close(onnx_logits, torch_logits, rtol=1e-3, atol=1e-3)

    def test_decode_step_logits_match(self, model_id: str):
        """Second forward pass (single-token decode with KV cache)."""
        from onnx_genai_models import build

        onnx_model = build(model_id, load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config_from_build = _get_config(model_id)

        prompt = "Hello world"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # Prefill on both models
        torch_logits_1, torch_kv = torch_forward(
            torch_model, input_ids, attention_mask, position_ids
        )

        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        for i in range(config_from_build.num_hidden_layers):
            feeds[f"past_key_values.{i}.key"] = np.zeros(
                (1, config_from_build.num_key_value_heads, 0, config_from_build.head_dim),
                dtype=np.float32,
            )
            feeds[f"past_key_values.{i}.value"] = np.zeros(
                (1, config_from_build.num_key_value_heads, 0, config_from_build.head_dim),
                dtype=np.float32,
            )
        onnx_out_1 = session.run(feeds)

        # Decode step: feed next token from prefill
        next_token = np.argmax(torch_logits_1[:, -1, :], axis=-1, keepdims=True)
        decode_input_ids = next_token.astype(np.int64)
        decode_attention_mask = np.ones((1, seq_len + 1), dtype=np.int64)
        decode_position_ids = np.array([[seq_len]], dtype=np.int64)

        torch_logits_2, _ = torch_forward(
            torch_model,
            decode_input_ids,
            decode_attention_mask,
            decode_position_ids,
            past_key_values=torch_kv,
        )

        decode_feeds: dict[str, np.ndarray] = {
            "input_ids": decode_input_ids,
            "attention_mask": decode_attention_mask,
            "position_ids": decode_position_ids,
        }
        for i in range(config_from_build.num_hidden_layers):
            decode_feeds[f"past_key_values.{i}.key"] = onnx_out_1[f"present.{i}.key"]
            decode_feeds[f"past_key_values.{i}.value"] = onnx_out_1[f"present.{i}.value"]
        onnx_out_2 = session.run(decode_feeds)
        session.close()

        assert_logits_close(onnx_out_2["logits"], torch_logits_2, rtol=1e-3, atol=1e-3)


def _get_config(model_id: str):
    """Load ArchitectureConfig for a model from HuggingFace."""
    import transformers

    from onnx_genai_models._configs import ArchitectureConfig

    hf_config = transformers.AutoConfig.from_pretrained(model_id)
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config
    return ArchitectureConfig.from_transformers(hf_config)
