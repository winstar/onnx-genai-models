# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests: end-to-end greedy text generation ONNX vs PyTorch.

Verifies that the ONNX model generates the exact same token sequence as
the HuggingFace model when using greedy decoding. Run with::

    pytest tests/generation_test.py -m integration
"""

from __future__ import annotations

import numpy as np
import pytest

import onnx_genai_models
from onnx_genai_models._testing.comparison import assert_generation_match
from onnx_genai_models._testing.generation import OnnxGenerator, torch_generate_greedy
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import load_torch_model

_MODELS = [
    pytest.param(
        "Qwen/Qwen2.5-0.5B",
        id="qwen2.5-0.5b",
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _MODELS)
class TestGreedyGeneration:
    """Compare greedy text generation between ONNX and PyTorch."""

    def test_generate_tokens_match(self, model_id: str):
        """Generated token IDs should be identical for greedy decoding."""
        onnx_model = onnx_genai_models.build(model_id, load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config = _get_config(model_id)

        prompt = "Once upon a time"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        max_new = 15

        # ONNX generation
        session = OnnxModelSession(onnx_model)
        generator = OnnxGenerator(session, config)
        onnx_ids = generator.generate(
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )
        session.close()

        # PyTorch generation
        torch_ids = torch_generate_greedy(
            torch_model,
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )

        assert_generation_match(onnx_ids[0].tolist(), torch_ids[0].tolist())

    def test_generate_text_match(self, model_id: str):
        """Decoded text should be identical for greedy decoding."""
        onnx_model = onnx_genai_models.build(model_id, load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config = _get_config(model_id)

        prompt = "The meaning of life is"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        max_new = 10

        # ONNX generation
        session = OnnxModelSession(onnx_model)
        generator = OnnxGenerator(session, config)
        onnx_ids = generator.generate(
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )
        session.close()

        # PyTorch generation
        torch_ids = torch_generate_greedy(
            torch_model,
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )

        onnx_text = tokenizer.decode(onnx_ids[0], skip_special_tokens=True)
        torch_text = tokenizer.decode(torch_ids[0], skip_special_tokens=True)
        print(onnx_text)
        assert onnx_text == torch_text, (
            f"Generated text differs:\n  ONNX:  {onnx_text!r}\n  Torch: {torch_text!r}"
        )


def _get_config(model_id: str):
    """Load ArchitectureConfig for a model from HuggingFace."""
    import transformers

    from onnx_genai_models._configs import ArchitectureConfig

    hf_config = transformers.AutoConfig.from_pretrained(model_id)
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config
    return ArchitectureConfig.from_transformers(hf_config)
