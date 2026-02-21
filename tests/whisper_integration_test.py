# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests: Whisper encoder-decoder speech-to-text.

Verifies that the Whisper ONNX encoder and decoder produce the same outputs
as the HuggingFace PyTorch reference model.

Run with::

    pytest tests/whisper_integration_test.py -m integration -sv
"""

from __future__ import annotations

import numpy as np
import pytest

from onnx_genai_models._testing.comparison import assert_logits_close
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import (
    load_torch_whisper_model,
    torch_whisper_decoder_forward,
    torch_whisper_encoder_forward,
)

_MODEL_ID = "openai/whisper-tiny"


def _load_whisper_config():
    """Load WhisperConfig from HuggingFace, overriding layer counts to 2."""
    import transformers

    from onnx_genai_models._configs import WhisperConfig

    hf_config = transformers.AutoConfig.from_pretrained(_MODEL_ID)
    # Override layer counts for faster tests
    hf_config.encoder_layers = 2
    hf_config.decoder_layers = 2
    return WhisperConfig.from_transformers(hf_config)


def _build_whisper_package(config):
    """Build Whisper ONNX package (encoder + decoder) with weights."""
    from onnx_genai_models import apply_weights, build_package_from_module
    from onnx_genai_models._exporter import _download_weights
    from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
    from onnx_genai_models.tasks import SpeechToTextTask

    module = WhisperForConditionalGeneration(config)
    pkg = build_package_from_module(module, config, task=SpeechToTextTask())

    state_dict = _download_weights(_MODEL_ID)
    state_dict = module.preprocess_weights(state_dict)
    pkg.apply_weights(state_dict)

    return pkg


def _load_torch_whisper():
    """Load HuggingFace Whisper model with layer counts overridden to 2."""
    import transformers

    processor = transformers.AutoProcessor.from_pretrained(_MODEL_ID)
    hf_config = transformers.AutoConfig.from_pretrained(_MODEL_ID)
    hf_config.encoder_layers = 2
    hf_config.decoder_layers = 2
    model = transformers.WhisperForConditionalGeneration(hf_config)

    # Load weights from the full model (only first 2 layers used)
    import torch
    from huggingface_hub import hf_hub_download

    import safetensors.torch

    model_path = hf_hub_download(repo_id=_MODEL_ID, filename="model.safetensors")
    full_state_dict = safetensors.torch.load_file(model_path)

    # Filter to matching keys (2-layer model won't have layer 2+ weights)
    model_state = model.state_dict()
    filtered = {k: v for k, v in full_state_dict.items() if k in model_state}
    model.load_state_dict(filtered, strict=False)
    model.eval()

    return model, processor


@pytest.mark.integration
class TestWhisperEncoderForward:
    """Compare Whisper encoder output between ONNX and PyTorch."""

    def test_encoder_hidden_states_match(self):
        """Encoder forward: random mel features → encoder_hidden_states."""
        config = _load_whisper_config()
        pkg = _build_whisper_package(config)
        torch_model, _processor = _load_torch_whisper()

        # Random mel features: [batch=1, num_mel_bins, audio_seq_len=100]
        rng = np.random.default_rng(42)
        input_features = rng.standard_normal(
            (1, config.num_mel_bins, 100)
        ).astype(np.float32)

        # PyTorch encoder
        torch_enc = torch_whisper_encoder_forward(torch_model, input_features)

        # ONNX encoder
        encoder_session = OnnxModelSession(pkg["encoder"])
        onnx_enc = encoder_session.run({"input_features": input_features})
        encoder_session.close()

        assert_logits_close(
            onnx_enc["encoder_hidden_states"], torch_enc,
            rtol=1e-3, atol=1e-3,
        )


@pytest.mark.integration
class TestWhisperDecoderForward:
    """Compare Whisper decoder output between ONNX and PyTorch."""

    def test_decoder_prefill_logits_match(self):
        """Decoder prefill: decoder_input_ids + encoder output → logits."""
        config = _load_whisper_config()
        pkg = _build_whisper_package(config)
        torch_model, _processor = _load_torch_whisper()

        # Get encoder hidden states from PyTorch (shared reference)
        rng = np.random.default_rng(42)
        input_features = rng.standard_normal(
            (1, config.num_mel_bins, 100)
        ).astype(np.float32)
        encoder_hidden_states = torch_whisper_encoder_forward(
            torch_model, input_features
        )

        # Decoder inputs
        decoder_input_ids = np.array([[50258, 50259, 50360]], dtype=np.int64)
        seq_len = decoder_input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # PyTorch decoder
        torch_logits, _ = torch_whisper_decoder_forward(
            torch_model, decoder_input_ids, encoder_hidden_states,
        )

        # ONNX decoder
        decoder_session = OnnxModelSession(pkg["decoder"])
        feeds: dict[str, np.ndarray] = {
            "decoder_input_ids": decoder_input_ids,
            "encoder_hidden_states": encoder_hidden_states,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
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
        onnx_out = decoder_session.run(feeds)
        decoder_session.close()

        assert_logits_close(
            onnx_out["logits"], torch_logits,
            rtol=1e-3, atol=1e-3,
        )

    def test_decoder_decode_step_logits_match(self):
        """Decoder decode step: single token + KV cache → logits."""
        config = _load_whisper_config()
        pkg = _build_whisper_package(config)
        torch_model, _processor = _load_torch_whisper()

        # Encoder hidden states
        rng = np.random.default_rng(42)
        input_features = rng.standard_normal(
            (1, config.num_mel_bins, 100)
        ).astype(np.float32)
        encoder_hidden_states = torch_whisper_encoder_forward(
            torch_model, input_features
        )

        # Prefill
        decoder_input_ids = np.array([[50258, 50259, 50360]], dtype=np.int64)
        seq_len = decoder_input_ids.shape[1]

        torch_logits_1, torch_kv = torch_whisper_decoder_forward(
            torch_model, decoder_input_ids, encoder_hidden_states,
        )

        decoder_session = OnnxModelSession(pkg["decoder"])
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        feeds: dict[str, np.ndarray] = {
            "decoder_input_ids": decoder_input_ids,
            "encoder_hidden_states": encoder_hidden_states,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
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
        onnx_out_1 = decoder_session.run(feeds)

        # Decode step
        next_token = np.argmax(torch_logits_1[:, -1, :], axis=-1, keepdims=True)
        decode_ids = next_token.astype(np.int64)
        decode_mask = np.ones((1, seq_len + 1), dtype=np.int64)
        decode_pos = np.array([[seq_len]], dtype=np.int64)

        torch_logits_2, _ = torch_whisper_decoder_forward(
            torch_model, decode_ids, encoder_hidden_states,
            past_key_values=torch_kv,
        )

        decode_feeds: dict[str, np.ndarray] = {
            "decoder_input_ids": decode_ids,
            "encoder_hidden_states": encoder_hidden_states,
            "attention_mask": decode_mask,
            "position_ids": decode_pos,
        }
        for i in range(config.num_hidden_layers):
            decode_feeds[f"past_key_values.{i}.key"] = onnx_out_1[f"present.{i}.key"]
            decode_feeds[f"past_key_values.{i}.value"] = onnx_out_1[f"present.{i}.value"]
        onnx_out_2 = decoder_session.run(decode_feeds)
        decoder_session.close()

        assert_logits_close(
            onnx_out_2["logits"], torch_logits_2,
            rtol=1e-3, atol=1e-3,
        )
