"""Integration tests: multimodal (vision + language) models.

Verifies that multimodal ONNX models produce the same logits as the
HuggingFace PyTorch reference when given both text and image inputs.
Run with::

    pytest tests/multimodal_integration_test.py -m integration -sv

Note: The smallest multimodal Gemma3 model is 4B parameters. These tests
require significant memory and download time.
"""

from __future__ import annotations

import numpy as np
import pytest

from onnx_genai_models._testing.comparison import assert_logits_close
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import (
    load_torch_multimodal_model,
    torch_multimodal_forward,
)

_MODELS = [
    pytest.param(
        "google/gemma-3-4b-pt",
        id="gemma3-4b-multimodal",
    ),
]


def _get_multimodal_config(model_id: str):
    """Load ArchitectureConfig for a multimodal model from HuggingFace.

    Extracts text config fields from text_config and vision config fields
    from the top-level vision_config, since ``from_transformers`` on
    text_config alone would lose vision fields.
    """
    import transformers

    from onnx_genai_models._configs import ArchitectureConfig

    hf_config = transformers.AutoConfig.from_pretrained(model_id)
    text_config = hf_config.text_config
    config = ArchitectureConfig.from_transformers(text_config)

    # Add vision config fields from the top-level config
    vision_config = hf_config.vision_config
    config.vision_hidden_size = vision_config.hidden_size
    config.vision_intermediate_size = vision_config.intermediate_size
    config.vision_num_hidden_layers = vision_config.num_hidden_layers
    config.vision_num_attention_heads = vision_config.num_attention_heads
    config.vision_image_size = vision_config.image_size
    config.vision_patch_size = vision_config.patch_size
    config.vision_norm_eps = getattr(vision_config, "layer_norm_eps", 1e-6)
    config.mm_tokens_per_image = getattr(hf_config, "mm_tokens_per_image", None)
    config.image_token_id = getattr(hf_config, "image_token_id", None)

    return config


def _build_multimodal_onnx(model_id: str):
    """Build a multimodal ONNX model with weights.

    Uses ``build_from_module`` with ``VisionLanguageTask`` since the
    standard ``build()`` does not auto-detect multimodal tasks.
    """
    from onnx_genai_models import apply_weights, build_from_module
    from onnx_genai_models._exporter import _download_weights
    from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel
    from onnx_genai_models.tasks import VisionLanguageTask

    config = _get_multimodal_config(model_id)
    module = Gemma3MultiModalModel(config)
    onnx_model = build_from_module(module, config, task=VisionLanguageTask())
    onnx_model.graph.name = model_id

    # Download and apply weights
    state_dict = _download_weights(model_id)
    state_dict = module.preprocess_weights(state_dict)
    apply_weights(onnx_model, state_dict)

    return onnx_model, config


def _create_dummy_pixel_values(config, batch_size: int = 1) -> np.ndarray:
    """Create random pixel values for testing."""
    image_size = config.vision_image_size or 224
    rng = np.random.default_rng(42)
    return rng.standard_normal((batch_size, 3, image_size, image_size)).astype(
        np.float32
    )


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _MODELS)
class TestMultimodalForwardNumerical:
    """Compare single forward pass logits between multimodal ONNX and PyTorch."""

    def test_prefill_logits_match(self, model_id: str):
        """Prefill forward pass with text + dummy image input."""
        onnx_model, config = _build_multimodal_onnx(model_id)
        torch_model, tokenizer, _processor = load_torch_multimodal_model(model_id)

        # Create text input with an image placeholder token
        image_token_id = config.image_token_id
        # Build a prompt: some text tokens + image token + more text
        prompt = "Describe the image"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)

        # Insert image tokens at position 1 (after BOS).
        # The vision encoder produces mm_tokens_per_image features, so the
        # input must contain exactly that many image_token_id tokens.
        mm_tokens = getattr(config, "mm_tokens_per_image", None) or 1
        if image_token_id is not None:
            img_tokens = np.full((1, mm_tokens), image_token_id, dtype=np.int64)
            input_ids = np.concatenate(
                [input_ids[:, :1], img_tokens, input_ids[:, 1:]], axis=1
            )

        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        pixel_values = _create_dummy_pixel_values(config)

        # PyTorch forward
        torch_logits, _ = torch_multimodal_forward(
            torch_model, input_ids, attention_mask, position_ids, pixel_values
        )

        # ONNX forward
        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
        }
        for i in range(config.num_hidden_layers):
            feeds[f"past_key_values.{i}.key"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )
            feeds[f"past_key_values.{i}.value"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )
        onnx_outputs = session.run(feeds)
        onnx_logits = onnx_outputs["logits"]
        session.close()

        assert_logits_close(onnx_logits, torch_logits, rtol=1e-2, atol=1e-2)

    def test_decode_step_after_multimodal_prefill(self, model_id: str):
        """Decode step after multimodal prefill (text-only, with KV cache)."""
        onnx_model, config = _build_multimodal_onnx(model_id)
        torch_model, tokenizer, _processor = load_torch_multimodal_model(model_id)

        # Prefill with text + image
        prompt = "What is this"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)

        image_token_id = config.image_token_id
        mm_tokens = getattr(config, "mm_tokens_per_image", None) or 1
        if image_token_id is not None:
            img_tokens = np.full((1, mm_tokens), image_token_id, dtype=np.int64)
            input_ids = np.concatenate(
                [input_ids[:, :1], img_tokens, input_ids[:, 1:]], axis=1
            )

        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        pixel_values = _create_dummy_pixel_values(config)

        # Prefill on both models
        torch_logits_1, torch_kv = torch_multimodal_forward(
            torch_model, input_ids, attention_mask, position_ids, pixel_values
        )

        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
        }
        for i in range(config.num_hidden_layers):
            feeds[f"past_key_values.{i}.key"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )
            feeds[f"past_key_values.{i}.value"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim),
                dtype=np.float32,
            )
        onnx_out_1 = session.run(feeds)

        # Decode step (text-only, with dummy pixel_values)
        next_token = np.argmax(torch_logits_1[:, -1, :], axis=-1, keepdims=True)
        decode_input_ids = next_token.astype(np.int64)
        decode_attention_mask = np.ones((1, seq_len + 1), dtype=np.int64)
        decode_position_ids = np.array([[seq_len]], dtype=np.int64)
        # Decode step still needs pixel_values as graph input (can be zeros)
        decode_pixel_values = np.zeros_like(pixel_values)

        from onnx_genai_models._testing.torch_reference import torch_forward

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
            "pixel_values": decode_pixel_values,
        }
        for i in range(config.num_hidden_layers):
            decode_feeds[f"past_key_values.{i}.key"] = onnx_out_1[
                f"present.{i}.key"
            ]
            decode_feeds[f"past_key_values.{i}.value"] = onnx_out_1[
                f"present.{i}.value"
            ]
        onnx_out_2 = session.run(decode_feeds)
        session.close()

        assert_logits_close(
            onnx_out_2["logits"], torch_logits_2, rtol=1e-2, atol=1e-2
        )
