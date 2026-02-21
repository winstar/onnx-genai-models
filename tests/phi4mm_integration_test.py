# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests: Phi4-MM multimodal (vision + audio + language).

Verifies that the Phi4-MM ONNX model produces the same logits as the
HuggingFace PyTorch reference when given text, image, and audio inputs.

Run with::

    pytest tests/phi4mm_integration_test.py -m integration -sv

Note: Uses microsoft/Phi-4-multimodal-instruct with layer counts overridden
to 2 for manageable test size. Still requires downloading the full weight files.
"""

from __future__ import annotations

import numpy as np
import pytest

from onnx_genai_models._testing.comparison import assert_logits_close
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import torch_forward

_MODEL_ID = "microsoft/Phi-4-multimodal-instruct"
# Override layer counts to keep tests fast
_NUM_TEXT_LAYERS = 2
_NUM_VISION_LAYERS = 2
_NUM_AUDIO_BLOCKS = 2


def _load_phi4mm_config():
    """Load ArchitectureConfig for Phi4-MM, overriding layer counts."""
    import transformers

    from onnx_genai_models._configs import ArchitectureConfig

    hf_config = transformers.AutoConfig.from_pretrained(
        _MODEL_ID, trust_remote_code=True
    )
    text_config = hf_config if not hasattr(hf_config, "text_config") else hf_config.text_config
    # Override layer counts
    text_config.num_hidden_layers = _NUM_TEXT_LAYERS
    config = ArchitectureConfig.from_transformers(text_config)
    # Override vision and audio layer counts
    config.vision_num_hidden_layers = _NUM_VISION_LAYERS
    config.audio_num_blocks = _NUM_AUDIO_BLOCKS
    return config


def _build_phi4mm_multimodal(config):
    """Build Phi4-MM ONNX model with MultiModalTask and weights."""
    from onnx_genai_models import apply_weights, build_from_module
    from onnx_genai_models._exporter import _download_weights
    from onnx_genai_models.models.phi import Phi4MMMultiModalModel
    from onnx_genai_models.tasks import MultiModalTask

    module = Phi4MMMultiModalModel(config)
    onnx_model = build_from_module(module, config, task=MultiModalTask())
    onnx_model.graph.name = _MODEL_ID

    state_dict = _download_weights(_MODEL_ID)
    state_dict = module.preprocess_weights(state_dict)
    apply_weights(onnx_model, state_dict)

    return onnx_model


def _load_torch_phi4mm():
    """Load HuggingFace Phi4-MM model with layer counts overridden to 2."""
    import torch
    import transformers

    hf_config = transformers.AutoConfig.from_pretrained(
        _MODEL_ID, trust_remote_code=True
    )
    text_config = hf_config if not hasattr(hf_config, "text_config") else hf_config.text_config
    text_config.num_hidden_layers = _NUM_TEXT_LAYERS

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        _MODEL_ID, trust_remote_code=True
    )
    model = transformers.AutoModelForCausalLM.from_config(
        text_config, trust_remote_code=True
    )

    # Load matching weights from full checkpoint
    from onnx_genai_models._exporter import _download_weights

    full_state_dict = _download_weights(_MODEL_ID)
    model_state = model.state_dict()
    filtered = {k: v for k, v in full_state_dict.items() if k in model_state}
    model.load_state_dict(filtered, strict=False)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def _create_dummy_pixel_values(config, batch_size: int = 1) -> np.ndarray:
    """Create random pixel values for testing."""
    image_size = config.vision_image_size or 448
    rng = np.random.default_rng(42)
    return rng.standard_normal((batch_size, 3, image_size, image_size)).astype(np.float32)


def _create_dummy_audio_features(config, batch_size: int = 1) -> np.ndarray:
    """Create random audio features for testing."""
    audio_input_size = config.audio_input_size or 80
    rng = np.random.default_rng(123)
    # Audio features: [batch, audio_seq_len, input_size]
    return rng.standard_normal((batch_size, 100, audio_input_size)).astype(np.float32)


@pytest.mark.integration
class TestPhi4MMMultiModalForward:
    """Compare Phi4-MM multimodal forward between ONNX and PyTorch."""

    def test_text_only_prefill_logits_match(self):
        """Text-only forward pass (no vision/audio) should match PyTorch."""
        config = _load_phi4mm_config()
        onnx_model = _build_phi4mm_multimodal(config)
        torch_model, tokenizer = _load_torch_phi4mm()

        prompt = "The capital of France is"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # PyTorch (text-only)
        torch_logits, _ = torch_forward(
            torch_model, input_ids, attention_mask, position_ids
        )

        # ONNX
        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": np.zeros((1, 3, 448, 448), dtype=np.float32),
            "audio_features": np.zeros((1, 1, config.audio_input_size or 80), dtype=np.float32),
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
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-2, atol=1e-2)

    def test_vision_prefill_logits_match(self):
        """Prefill with text + image tokens should match PyTorch."""
        config = _load_phi4mm_config()
        onnx_model = _build_phi4mm_multimodal(config)
        torch_model, tokenizer = _load_torch_phi4mm()

        # Build prompt with image token placeholders
        prompt = "Describe the image"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)

        image_token_id = config.image_token_id
        mm_tokens = config.mm_tokens_per_image or 1
        if image_token_id is not None:
            img_tokens = np.full((1, mm_tokens), image_token_id, dtype=np.int64)
            input_ids = np.concatenate(
                [input_ids[:, :1], img_tokens, input_ids[:, 1:]], axis=1
            )

        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        pixel_values = _create_dummy_pixel_values(config)

        # PyTorch: use the model's own forward which handles image mixing
        import torch

        device = next(torch_model.parameters()).device
        dtype = next(torch_model.parameters()).dtype
        with torch.no_grad():
            torch_out = torch_model(
                input_ids=torch.from_numpy(input_ids).to(device),
                attention_mask=torch.from_numpy(attention_mask).to(device),
                position_ids=torch.from_numpy(position_ids).to(device),
                pixel_values=torch.from_numpy(pixel_values).to(device=device, dtype=dtype),
                use_cache=True,
            )
        torch_logits = torch_out.logits.cpu().numpy()

        # ONNX
        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "audio_features": np.zeros((1, 1, config.audio_input_size or 80), dtype=np.float32),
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
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-2, atol=1e-2)

    def test_audio_prefill_logits_match(self):
        """Prefill with text + audio tokens should match PyTorch."""
        config = _load_phi4mm_config()
        onnx_model = _build_phi4mm_multimodal(config)
        torch_model, tokenizer = _load_torch_phi4mm()

        # Build prompt with audio token placeholders
        prompt = "Transcribe the audio"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)

        audio_token_id = config.audio_token_id
        if audio_token_id is not None:
            # Insert a few audio tokens after BOS
            audio_placeholder = np.full((1, 10), audio_token_id, dtype=np.int64)
            input_ids = np.concatenate(
                [input_ids[:, :1], audio_placeholder, input_ids[:, 1:]], axis=1
            )

        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        audio_features = _create_dummy_audio_features(config)

        # PyTorch forward with audio
        import torch

        device = next(torch_model.parameters()).device
        dtype = next(torch_model.parameters()).dtype
        with torch.no_grad():
            torch_out = torch_model(
                input_ids=torch.from_numpy(input_ids).to(device),
                attention_mask=torch.from_numpy(attention_mask).to(device),
                position_ids=torch.from_numpy(position_ids).to(device),
                audio_features=torch.from_numpy(audio_features).to(device=device, dtype=dtype),
                use_cache=True,
            )
        torch_logits = torch_out.logits.cpu().numpy()

        # ONNX
        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": np.zeros((1, 3, 448, 448), dtype=np.float32),
            "audio_features": audio_features,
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
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-2, atol=1e-2)

    def test_vision_and_audio_prefill_logits_match(self):
        """Prefill with text + image + audio tokens should match PyTorch."""
        config = _load_phi4mm_config()
        onnx_model = _build_phi4mm_multimodal(config)
        torch_model, tokenizer = _load_torch_phi4mm()

        # Build prompt with both image and audio token placeholders
        prompt = "Describe the scene"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)

        image_token_id = config.image_token_id
        audio_token_id = config.audio_token_id
        mm_tokens = config.mm_tokens_per_image or 1

        parts = [input_ids[:, :1]]
        if image_token_id is not None:
            parts.append(np.full((1, mm_tokens), image_token_id, dtype=np.int64))
        if audio_token_id is not None:
            parts.append(np.full((1, 10), audio_token_id, dtype=np.int64))
        parts.append(input_ids[:, 1:])
        input_ids = np.concatenate(parts, axis=1)

        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        pixel_values = _create_dummy_pixel_values(config)
        audio_features = _create_dummy_audio_features(config)

        # PyTorch forward with both vision and audio
        import torch

        device = next(torch_model.parameters()).device
        dtype = next(torch_model.parameters()).dtype
        with torch.no_grad():
            torch_out = torch_model(
                input_ids=torch.from_numpy(input_ids).to(device),
                attention_mask=torch.from_numpy(attention_mask).to(device),
                position_ids=torch.from_numpy(position_ids).to(device),
                pixel_values=torch.from_numpy(pixel_values).to(device=device, dtype=dtype),
                audio_features=torch.from_numpy(audio_features).to(device=device, dtype=dtype),
                use_cache=True,
            )
        torch_logits = torch_out.logits.cpu().numpy()

        # ONNX
        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "audio_features": audio_features,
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
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-2, atol=1e-2)
