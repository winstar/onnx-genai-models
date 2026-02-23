# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests: numerical accuracy of ONNX models vs HuggingFace PyTorch.

These tests download real model weights and compare single-forward-pass logits
and greedy generation. They require network access and significant memory.

Run all integration tests::

    pytest tests/integration_test.py -m integration -v

Run a single model::

    pytest tests/integration_test.py -m integration -k "qwen2.5-0.5b"

Run only prefill tests::

    pytest tests/integration_test.py -m integration -k "prefill"
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import transformers
from PIL import Image
from transformers.cache_utils import DynamicCache

from onnx_genai_models import build, models
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._testing.comparison import (
    assert_generation_match,
    assert_logits_close,
)
from onnx_genai_models._testing.generation import OnnxGenerator, torch_generate_greedy
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import (
    load_torch_model,
    load_torch_multimodal_model,
    torch_forward,
)

# ---------------------------------------------------------------------------
# Model catalogue: small models for each supported architecture
#
# Each entry is a pytest.param with:
#   - model_id: HuggingFace model identifier
#   - trust_remote_code: whether to pass trust_remote_code=True
#   - id: short test ID for pytest -k selection
#
# Guidelines for choosing models:
#   - Prefer models ≤ 1B parameters for CI speed
#   - Models must be publicly accessible (no gated/private repos)
#   - One representative model per distinct model class
# ---------------------------------------------------------------------------

_TEXT_MODELS = [
    # CausalLMModel (base: llama/mistral/qwen2 architecture)
    pytest.param("Qwen/Qwen2.5-0.5B", False, id="qwen2.5-0.5b"),
    pytest.param("HuggingFaceTB/SmolLM-135M", False, id="smollm-135m"),
    # Gemma
    pytest.param("google/gemma-3-1b-pt", False, id="gemma3-1b"),
    # Granite
    pytest.param("ibm-granite/granite-3.3-2b-instruct", False, id="granite-3.3-2b"),
    # Phi3 (LongRoPE)
    pytest.param("microsoft/Phi-3.5-mini-instruct", True, id="phi3.5-mini"),
    # Qwen3
    pytest.param("Qwen/Qwen3-0.6B", False, id="qwen3-0.6b"),
    # OLMo
    pytest.param("allenai/OLMo-1B-hf", False, id="olmo-1b"),
    # MoE
    pytest.param("microsoft/Phi-tiny-MoE-instruct", True, id="phi-tiny-moe"),
]

# ---------------------------------------------------------------------------
# Vision-language models tested with text-only forward
#
# These use AutoModelForImageTextToText + text-only forward (no pixel_values)
# and build the ONNX text-only variant with an explicit module_class override.
# ---------------------------------------------------------------------------

_VL_TEXT_MODELS = [
    # (model_id, module_class_name, trust_remote_code)
    pytest.param(
        "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen25VLCausalLMModel", False, id="qwen2.5-vl-3b-text"
    ),
    pytest.param(
        "Qwen/Qwen3-VL-2B-Instruct", "Qwen3VLTextModel", False, id="qwen3-vl-2b-text"
    ),
]


def _get_config(model_id: str, trust_remote_code: bool = False):
    """Load ArchitectureConfig for a model from HuggingFace."""
    hf_config = transformers.AutoConfig.from_pretrained(
        model_id, trust_remote_code=trust_remote_code
    )
    parent_config = hf_config
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config
    return ArchitectureConfig.from_transformers(hf_config, parent_config=parent_config)


def _make_prefill_feeds(config, input_ids, attention_mask, position_ids):
    """Create ONNX session feeds for a prefill step."""
    feeds = {
        "input_ids": input_ids,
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
    return feeds


def _make_decode_feeds(
    config, decode_input_ids, decode_attention_mask, decode_position_ids, onnx_prefill_out
):
    """Create ONNX session feeds for a decode step using prior KV cache."""
    feeds = {
        "input_ids": decode_input_ids,
        "attention_mask": decode_attention_mask,
        "position_ids": decode_position_ids,
    }
    for i in range(config.num_hidden_layers):
        feeds[f"past_key_values.{i}.key"] = onnx_prefill_out[f"present.{i}.key"]
        feeds[f"past_key_values.{i}.value"] = onnx_prefill_out[f"present.{i}.value"]
    return feeds


# ---------------------------------------------------------------------------
# Forward pass tests (prefill + decode)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _TEXT_MODELS)
class TestForwardNumerical:
    """Compare single forward pass logits between ONNX and PyTorch."""

    def test_prefill_logits_match(self, model_id: str, trust_remote_code: bool):
        """First forward pass (prefill) with a short prompt."""
        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "The capital of France is"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        torch_logits, _ = torch_forward(torch_model, input_ids, attention_mask, position_ids)

        session = OnnxModelSession(onnx_model)
        feeds = _make_prefill_feeds(config, input_ids, attention_mask, position_ids)
        onnx_outputs = session.run(feeds)
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-3, atol=1e-3)

    def test_decode_step_logits_match(self, model_id: str, trust_remote_code: bool):
        """Second forward pass (single-token decode with KV cache)."""
        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "Hello world"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # Prefill
        torch_logits_1, torch_kv = torch_forward(
            torch_model, input_ids, attention_mask, position_ids
        )

        session = OnnxModelSession(onnx_model)
        feeds = _make_prefill_feeds(config, input_ids, attention_mask, position_ids)
        onnx_out_1 = session.run(feeds)

        # Decode step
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

        decode_feeds = _make_decode_feeds(
            config, decode_input_ids, decode_attention_mask, decode_position_ids, onnx_out_1
        )
        onnx_out_2 = session.run(decode_feeds)
        session.close()

        assert_logits_close(onnx_out_2["logits"], torch_logits_2, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Generation tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _TEXT_MODELS)
class TestGreedyGeneration:
    """Compare greedy text generation between ONNX and PyTorch."""

    def test_generate_tokens_match(self, model_id: str, trust_remote_code: bool):
        """Generated token IDs should be identical for greedy decoding."""
        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "Once upon a time"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        max_new = 20

        session = OnnxModelSession(onnx_model)
        generator = OnnxGenerator(session, config)
        onnx_ids = generator.generate(
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )
        session.close()

        torch_ids = torch_generate_greedy(
            torch_model,
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )

        onnx_text = tokenizer.decode(onnx_ids[0], skip_special_tokens=True)
        torch_text = tokenizer.decode(torch_ids[0], skip_special_tokens=True)
        print(f"\n[{model_id}] ONNX:  {onnx_text!r}")
        print(f"[{model_id}] Torch: {torch_text!r}")

        assert_generation_match(onnx_ids[0].tolist(), torch_ids[0].tolist())


# ---------------------------------------------------------------------------
# Vision-language text-only forward tests
# ---------------------------------------------------------------------------


def _vl_text_forward(model, input_ids, attention_mask, position_ids, past_key_values=None):
    """Text-only forward pass on a HuggingFace VL model (no pixel_values).

    Calls the model without visual inputs so only the text decoder runs.
    """
    device = next(model.parameters()).device

    ids_t = torch.from_numpy(input_ids).to(device)
    mask_t = torch.from_numpy(attention_mask).to(device)
    pos_t = torch.from_numpy(position_ids).to(device)

    kwargs: dict = {
        "input_ids": ids_t,
        "attention_mask": mask_t,
        "position_ids": pos_t,
        "use_cache": True,
    }

    if past_key_values is not None:
        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(past_key_values):
            cache.update(
                torch.from_numpy(k).to(device),
                torch.from_numpy(v).to(device),
                layer_idx,
            )
        kwargs["past_key_values"] = cache

    with torch.no_grad():
        outputs = model(**kwargs)

    logits = outputs.logits.cpu().numpy()

    present_kv = []
    cache = outputs.past_key_values
    for layer_idx in range(len(cache.layers)):
        k = cache.layers[layer_idx].keys.cpu().numpy()
        v = cache.layers[layer_idx].values.cpu().numpy()
        present_kv.append((k, v))

    return logits, present_kv


@pytest.mark.integration
@pytest.mark.parametrize("model_id,module_class_name,trust_remote_code", _VL_TEXT_MODELS)
class TestVLTextForward:
    """Text-only forward pass parity for VL models.

    Builds the ONNX text-only variant (stripping visual weights) and
    compares against the HuggingFace VL model called without pixel_values.
    """

    def test_prefill_logits_match(
        self,
        model_id: str,
        module_class_name: str,
        trust_remote_code: bool,
    ):
        """Prefill with a short prompt, no image inputs."""
        module_class = getattr(models, module_class_name)
        onnx_model = build(
            model_id,
            module_class=module_class,
            task="text-generation",
            dtype="f32",
            load_weights=True,
        )

        torch_model, _, _ = load_torch_multimodal_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "The capital of France is"
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        torch_logits, _ = _vl_text_forward(
            torch_model,
            input_ids,
            attention_mask,
            position_ids,
        )

        session = OnnxModelSession(onnx_model)
        feeds = _make_prefill_feeds(config, input_ids, attention_mask, position_ids)
        onnx_outputs = session.run(feeds)
        session.close()

        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-3, atol=1e-3)

    def test_decode_step_logits_match(
        self,
        model_id: str,
        module_class_name: str,
        trust_remote_code: bool,
    ):
        """Single-token decode step with KV cache, no image inputs."""
        module_class = getattr(models, module_class_name)
        onnx_model = build(
            model_id,
            module_class=module_class,
            task="text-generation",
            dtype="f32",
            load_weights=True,
        )

        torch_model, _, _ = load_torch_multimodal_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "Hello world"
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # Prefill
        torch_logits_1, torch_kv = _vl_text_forward(
            torch_model,
            input_ids,
            attention_mask,
            position_ids,
        )

        session = OnnxModelSession(onnx_model)
        feeds = _make_prefill_feeds(config, input_ids, attention_mask, position_ids)
        onnx_out_1 = session.run(feeds)

        # Decode step
        next_token = np.argmax(torch_logits_1[:, -1, :], axis=-1, keepdims=True)
        decode_input_ids = next_token.astype(np.int64)
        decode_attention_mask = np.ones((1, seq_len + 1), dtype=np.int64)
        decode_position_ids = np.array([[seq_len]], dtype=np.int64)

        torch_logits_2, _ = _vl_text_forward(
            torch_model,
            decode_input_ids,
            decode_attention_mask,
            decode_position_ids,
            past_key_values=torch_kv,
        )

        decode_feeds = _make_decode_feeds(
            config,
            decode_input_ids,
            decode_attention_mask,
            decode_position_ids,
            onnx_out_1,
        )
        onnx_out_2 = session.run(decode_feeds)
        session.close()

        assert_logits_close(onnx_out_2["logits"], torch_logits_2, rtol=1e-3, atol=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize("model_id,module_class_name,trust_remote_code", _VL_TEXT_MODELS)
class TestVLTextGeneration:
    """Compare greedy text generation between ONNX (text-only VL) and PyTorch."""

    def test_generate_tokens_match(
        self,
        model_id: str,
        module_class_name: str,
        trust_remote_code: bool,
    ):
        """Generated token IDs should be identical for greedy decoding."""
        module_class = getattr(models, module_class_name)
        onnx_model = build(
            model_id,
            module_class=module_class,
            task="text-generation",
            dtype="f32",
            load_weights=True,
        )

        torch_model, _, _ = load_torch_multimodal_model(model_id)
        config = _get_config(model_id, trust_remote_code)

        prompt = "Once upon a time"
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        max_new = 20

        session = OnnxModelSession(onnx_model)
        generator = OnnxGenerator(session, config)
        onnx_ids = generator.generate(
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )
        session.close()

        torch_ids = torch_generate_greedy(
            torch_model,
            input_ids,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
        )

        onnx_text = tokenizer.decode(onnx_ids[0], skip_special_tokens=True)
        torch_text = tokenizer.decode(torch_ids[0], skip_special_tokens=True)
        print(f"\n[{model_id} text-only] ONNX:  {onnx_text!r}")
        print(f"[{model_id} text-only] Torch: {torch_text!r}")

        assert_generation_match(onnx_ids[0].tolist(), torch_ids[0].tolist())


# ---------------------------------------------------------------------------
# Full VL model integration tests (with image input)
# ---------------------------------------------------------------------------


def _compute_vision_inputs(grid_thw: np.ndarray, spatial_merge_size: int = 2):
    """Compute cu_seqlens and rotary_pos_ids from grid_thw.

    Replicates the preprocessing done internally by HuggingFace's
    Qwen3VLVisionModel to produce the explicit inputs needed by the ONNX model.

    Args:
        grid_thw: (num_images, 3) int64 array with [T, H, W] per image.
        spatial_merge_size: Spatial merge factor (default 2).

    Returns:
        Tuple of (cu_seqlens, rotary_pos_ids) as numpy arrays.
    """
    cu_lens = []
    pos_ids_list = []
    total = 0
    for t, h, w in grid_thw:
        patch_count = h * w
        for _ in range(t):
            total += patch_count
            cu_lens.append(total)

        # Compute 2D rotary position IDs (row, col) for each patch
        merged_h, merged_w = h // spatial_merge_size, w // spatial_merge_size
        for _ in range(t):
            for bh in range(merged_h):
                for bw in range(merged_w):
                    for ih in range(spatial_merge_size):
                        for iw in range(spatial_merge_size):
                            row = bh * spatial_merge_size + ih
                            col = bw * spatial_merge_size + iw
                            pos_ids_list.append([row, col])

    cu_seqlens = np.array([0] + cu_lens, dtype=np.int64)
    rotary_pos_ids = np.array(pos_ids_list, dtype=np.int64)

    return cu_seqlens, rotary_pos_ids


_VL_FULL_MODELS = [
    pytest.param(
        "Qwen/Qwen3-VL-2B-Instruct",
        "Qwen3VLCausalLMModel",
        "Qwen3VLTextModel",
        id="qwen3-vl-2b-full",
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id,module_class_name,text_module_class_name", _VL_FULL_MODELS)
class TestVLFullForward:
    """Full VL forward pass parity (with image pixels).

    Builds the ONNX VL model with vision encoder and text decoder,
    processes an image, and compares logits against HuggingFace.
    """

    def test_prefill_logits_match(
        self, model_id: str, module_class_name: str, text_module_class_name: str
    ):
        """Prefill with image + text prompt."""
        module_class = getattr(models, module_class_name)

        # HF reference
        torch_model, _, _ = load_torch_multimodal_model(model_id)

        processor = transformers.AutoProcessor.from_pretrained(model_id)

        image = Image.open("testdata/pipeline-cat-chonk.jpeg")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]
        hf_inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            hf_out = torch_model(**hf_inputs, use_cache=False)
        hf_logits = hf_out.logits.cpu().numpy()

        # Build ONNX model
        onnx_model = build(
            model_id,
            module_class=module_class,
            dtype="f32",
            load_weights=True,
        )

        config = _get_config(model_id)

        # Prepare ONNX feeds
        input_ids = hf_inputs["input_ids"].numpy().astype(np.int64)
        attention_mask = hf_inputs["attention_mask"].numpy().astype(np.int64)
        pixel_values = hf_inputs["pixel_values"].numpy().astype(np.float32)
        grid_thw = hf_inputs["image_grid_thw"].numpy().astype(np.int64)

        # Compute 3D position_ids using HF model helper
        with torch.no_grad():
            embed = torch_model.model.language_model.get_input_embeddings()
            inputs_embeds = embed(hf_inputs["input_ids"])
            position_ids_3d = torch_model.model.compute_3d_position_ids(
                input_ids=hf_inputs["input_ids"],
                image_grid_thw=hf_inputs["image_grid_thw"],
                attention_mask=hf_inputs["attention_mask"],
                inputs_embeds=inputs_embeds,
            )
        position_ids = position_ids_3d.numpy().astype(np.int64)

        # Compute vision inputs from grid_thw
        spatial_merge_size = config.spatial_merge_size
        cu_seqlens, rotary_pos_ids = _compute_vision_inputs(
            grid_thw,
            spatial_merge_size,
        )

        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "cu_seqlens": cu_seqlens,
            "rotary_pos_ids": rotary_pos_ids,
            "grid_thw": grid_thw,
        }
        for i in range(config.num_hidden_layers):
            kv_shape = (1, config.num_key_value_heads, 0, config.head_dim)
            feeds[f"past_key_values.{i}.key"] = np.zeros(kv_shape, dtype=np.float32)
            feeds[f"past_key_values.{i}.value"] = np.zeros(kv_shape, dtype=np.float32)

        session = OnnxModelSession(onnx_model)
        onnx_out = session.run(feeds)
        session.close()

        assert_logits_close(
            onnx_out["logits"],
            hf_logits,
            rtol=2e-2,
            atol=2e-1,
        )

    def test_generate_tokens_match(
        self, model_id: str, module_class_name: str, text_module_class_name: str
    ):
        """Full greedy generation using VL prefill + text-only decode.

        Prefills with the full VL model (vision + text), then continues
        autoregressive generation with the text-only model using the KV
        cache from prefill.
        """
        vl_module_class = getattr(models, module_class_name)
        text_module_class = getattr(models, text_module_class_name)

        torch_model, _, _ = load_torch_multimodal_model(model_id)

        processor = transformers.AutoProcessor.from_pretrained(model_id)

        image = Image.open("testdata/pipeline-cat-chonk.jpeg")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Describe the image briefly."},
                ],
            }
        ]
        hf_inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # HF greedy generation
        max_new = 20
        with torch.no_grad():
            hf_generated = torch_model.generate(
                **hf_inputs,
                max_new_tokens=max_new,
                do_sample=False,
            )
        prompt_len = hf_inputs["input_ids"].shape[1]
        hf_new_tokens = hf_generated[0, prompt_len:].tolist()

        # Build both ONNX models: full VL for prefill, text-only for decode
        onnx_vl_model = build(
            model_id,
            module_class=vl_module_class,
            dtype="f32",
            load_weights=True,
        )
        onnx_text_model = build(
            model_id,
            module_class=text_module_class,
            task="text-generation",
            dtype="f32",
            load_weights=True,
        )

        config = _get_config(model_id)

        input_ids = hf_inputs["input_ids"].numpy().astype(np.int64)
        attention_mask = hf_inputs["attention_mask"].numpy().astype(np.int64)
        pixel_values = hf_inputs["pixel_values"].numpy().astype(np.float32)
        grid_thw = hf_inputs["image_grid_thw"].numpy().astype(np.int64)

        with torch.no_grad():
            embed = torch_model.model.language_model.get_input_embeddings()
            inputs_embeds = embed(hf_inputs["input_ids"])
            position_ids_3d = torch_model.model.compute_3d_position_ids(
                input_ids=hf_inputs["input_ids"],
                image_grid_thw=hf_inputs["image_grid_thw"],
                attention_mask=hf_inputs["attention_mask"],
                inputs_embeds=inputs_embeds,
            )
        position_ids = position_ids_3d.numpy().astype(np.int64)

        spatial_merge_size = config.spatial_merge_size
        cu_seqlens, rotary_pos_ids = _compute_vision_inputs(
            grid_thw,
            spatial_merge_size,
        )

        # Step 1: VL prefill — process image + text, get logits + KV cache
        vl_feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "cu_seqlens": cu_seqlens,
            "rotary_pos_ids": rotary_pos_ids,
            "grid_thw": grid_thw,
        }
        for i in range(config.num_hidden_layers):
            kv_shape = (1, config.num_key_value_heads, 0, config.head_dim)
            vl_feeds[f"past_key_values.{i}.key"] = np.zeros(kv_shape, dtype=np.float32)
            vl_feeds[f"past_key_values.{i}.value"] = np.zeros(kv_shape, dtype=np.float32)

        vl_session = OnnxModelSession(onnx_vl_model)
        prefill_out = vl_session.run(vl_feeds)
        vl_session.close()

        # Step 2: Autoregressive decode using text-only model with KV cache
        # For MRoPE models, text positions after image tokens don't equal
        # the raw sequence position — use the last MRoPE position + offset.
        # All 3 MRoPE dims are equal for text tokens, so 1D RoPE works.
        last_mrope_pos = int(position_ids[0, 0, -1])  # position_ids: (3, 1, seq)
        text_session = OnnxModelSession(onnx_text_model)
        generated_tokens = []
        seq_len = input_ids.shape[1]
        past_kv = {}
        for i in range(config.num_hidden_layers):
            past_kv[f"past_key_values.{i}.key"] = prefill_out[f"present.{i}.key"]
            past_kv[f"past_key_values.{i}.value"] = prefill_out[f"present.{i}.value"]

        next_token = int(np.argmax(prefill_out["logits"][0, -1, :]))
        generated_tokens.append(next_token)

        eos_token_id = processor.tokenizer.eos_token_id
        for step in range(max_new - 1):
            if next_token == eos_token_id:
                break

            decode_ids = np.array([[next_token]], dtype=np.int64)
            total_len = seq_len + len(generated_tokens)
            decode_mask = np.ones((1, total_len), dtype=np.int64)
            decode_pos = np.array([[last_mrope_pos + step + 1]], dtype=np.int64)

            decode_feeds = {
                "input_ids": decode_ids,
                "attention_mask": decode_mask,
                "position_ids": decode_pos,
                **past_kv,
            }
            decode_out = text_session.run(decode_feeds)

            next_token = int(np.argmax(decode_out["logits"][0, -1, :]))
            generated_tokens.append(next_token)

            for i in range(config.num_hidden_layers):
                past_kv[f"past_key_values.{i}.key"] = decode_out[f"present.{i}.key"]
                past_kv[f"past_key_values.{i}.value"] = decode_out[f"present.{i}.value"]

        text_session.close()

        all_ids = list(input_ids[0]) + generated_tokens
        onnx_text = processor.decode(all_ids, skip_special_tokens=True)
        hf_text = processor.decode(hf_generated[0].tolist(), skip_special_tokens=True)

        print(f"\n[{model_id} VL] ONNX: {onnx_text!r}")
        print(f"[{model_id} VL] HF:   {hf_text!r}")

        assert_generation_match(generated_tokens, hf_new_tokens)
