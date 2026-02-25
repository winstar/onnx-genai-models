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
    # OLMo (post-norm)
    pytest.param("allenai/OLMo-1B-hf", False, id="olmo-1b"),
    # MoE (PhiMoE — Phi3MoECausalLMModel)
    pytest.param("microsoft/Phi-tiny-MoE-instruct", True, id="phi-tiny-moe"),
    # MoE (GraniteMoE — MoECausalLMModel with TopKGate)
    pytest.param("ibm-granite/granite-3.0-1b-a400m-instruct", False, id="granitemoe-1b"),
    # MoE (OLMoE — MoECausalLMModel with TopKGate, different expert count)
    pytest.param("allenai/OLMoE-1B-7B-0924", False, id="olmoe-1b"),
    # MoE (Qwen2-MoE — MoECausalLMModel with TopKGate, shared experts)
    pytest.param("Qwen/Qwen1.5-MoE-A2.7B-Chat", False, id="qwen-moe-2.7b"),
    # GPT-2 (absolute positional embeddings, no RoPE)
    pytest.param("openai-community/gpt2", False, id="gpt2"),
    # OPT (learned positional embeddings)
    pytest.param("facebook/opt-125m", False, id="opt-125m"),
    # Bloom (ALiBi attention)
    pytest.param("bigscience/bloom-560m", False, id="bloom-560m"),
    # Falcon (ALiBi attention, multi-query)
    pytest.param("tiiuae/falcon-rw-1b", False, id="falcon-rw-1b"),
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
        "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen25VLTextModel", False, id="qwen2.5-vl-3b-text"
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


_VL_FULL_MODELS = [
    pytest.param(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "Qwen25VLCausalLMModel",
        "Qwen25VLTextModel",
        id="qwen2.5-vl-3b-full",
    ),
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

        # Compute vision inputs from grid_thw (now computed inside ONNX)

        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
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

        # Step 1: VL prefill — process image + text, get logits + KV cache
        vl_feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values": pixel_values,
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


# ---------------------------------------------------------------------------
# Qwen2.5-VL 3-model split integration tests
# ---------------------------------------------------------------------------

_VL_3MODEL_MODELS = [
    pytest.param(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        id="qwen2.5-vl-3b-3model",
    ),
]


def _build_qwen25vl_3model(model_id: str):
    """Build Qwen2.5-VL 3-model package with real weights."""
    pkg = build(model_id, dtype="f32", load_weights=True)
    return pkg


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _VL_3MODEL_MODELS)
class TestQwen25VL3Model:
    """Integration tests for Qwen2.5-VL 3-model split (decoder, vision, embedding).

    Verifies:
    - All 3 models build with correct weights
    - Decoder produces correct logits compared to HF text-only forward
    - Embedding model correctly fuses text + image features
    """

    def test_all_weights_assigned(self, model_id: str):
        """Verify every ONNX initializer has weights (no missing weights)."""
        pkg = _build_qwen25vl_3model(model_id)

        assert "decoder" in pkg, "Package should contain 'decoder' (decoder)"
        assert "vision" in pkg, "Package should contain 'vision'"
        assert "embedding" in pkg, "Package should contain 'embedding'"

        for name, model in pkg.items():
            for init_name, init in model.graph.initializers.items():
                if init_name.startswith("const_"):
                    continue
                assert init.const_value is not None, (
                    f"[{name}] Initializer '{init_name}' has no weights"
                )

    def test_decoder_prefill_logits_match(self, model_id: str):
        """Decoder produces logits matching HF text-only forward.

        Runs the embedding model to get inputs_embeds, then the decoder.
        Compares combined result vs HF text-only forward.
        """
        pkg = _build_qwen25vl_3model(model_id)
        config = _get_config(model_id)

        torch_model, _, _ = load_torch_multimodal_model(model_id)

        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        prompt = "The capital of France is"
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        seq_len = input_ids.shape[1]
        # For text-only, all 3 MRoPE dims are equal
        pos_1d = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
        position_ids_3d = np.stack([pos_1d, pos_1d, pos_1d], axis=0)  # (3, 1, seq)

        # HF reference (text-only forward, no image)
        torch_logits, _ = _vl_text_forward(
            torch_model,
            input_ids,
            attention_mask,
            pos_1d,
        )

        # ONNX: embedding → dummy image features (no images in text-only)
        # Pass at least 1 dummy row since Gather runs eagerly
        embedding_session = OnnxModelSession(pkg["embedding"])
        embed_feeds = {
            "input_ids": input_ids,
            "image_features": np.zeros((1, config.hidden_size), dtype=np.float32),
        }
        embed_out = embedding_session.run(embed_feeds)
        embedding_session.close()
        inputs_embeds = embed_out["inputs_embeds"]

        # ONNX: decoder
        decoder_session = OnnxModelSession(pkg["decoder"])
        decoder_feeds: dict[str, np.ndarray] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids_3d,
        }
        for i in range(config.num_hidden_layers):
            kv_shape = (1, config.num_key_value_heads, 0, config.head_dim)
            decoder_feeds[f"past_key_values.{i}.key"] = np.zeros(kv_shape, dtype=np.float32)
            decoder_feeds[f"past_key_values.{i}.value"] = np.zeros(kv_shape, dtype=np.float32)

        decoder_out = decoder_session.run(decoder_feeds)
        decoder_session.close()

        assert_logits_close(
            decoder_out["logits"],
            torch_logits,
            rtol=1e-3,
            atol=1e-3,
        )

    def test_3model_vision_pipeline(self, model_id: str):
        """Run full 3-model pipeline (vision→embedding→decoder) with image.

        Processes a real image through all 3 ONNX models and compares
        the decoder logits against the HuggingFace single-model forward.
        This guards against regressions in vision encoding, embedding
        fusion, and the genai_config fields needed for correct MRoPE.
        """
        pkg = _build_qwen25vl_3model(model_id)
        config = _get_config(model_id)

        # HF reference: full VL forward with image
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

        # Step 1: ONNX vision model — process pixel_values + grid_thw
        pixel_values = hf_inputs["pixel_values"].numpy().astype(np.float32)
        grid_thw = hf_inputs["image_grid_thw"].numpy().astype(np.int64)

        vision_session = OnnxModelSession(pkg["vision"])
        vision_out = vision_session.run(
            {
                "pixel_values": pixel_values,
                "grid_thw": grid_thw,
            }
        )
        vision_session.close()
        image_features = vision_out["image_features"]

        # Verify vision model output has expected shape
        # Each image produces (t * h/merge * w/merge) patches
        merge_size = config.spatial_merge_size or 2
        t, h, w = grid_thw[0]
        expected_patches = int(t * (h // merge_size) * (w // merge_size))
        assert image_features.shape[0] == expected_patches, (
            f"Vision output patches {image_features.shape[0]} != "
            f"expected {expected_patches} for grid_thw={grid_thw[0]}"
        )

        # Step 2: ONNX embedding model — fuse text + image features
        input_ids = hf_inputs["input_ids"].numpy().astype(np.int64)

        embedding_session = OnnxModelSession(pkg["embedding"])
        embed_out = embedding_session.run(
            {
                "input_ids": input_ids,
                "image_features": image_features,
            }
        )
        embedding_session.close()
        inputs_embeds = embed_out["inputs_embeds"]

        assert inputs_embeds.shape == (
            1,
            input_ids.shape[1],
            config.hidden_size,
        )

        # Step 3: ONNX decoder — run with embedded inputs
        # Compute 3D MRoPE position_ids from HF (ground truth)
        with torch.no_grad():
            embed = torch_model.model.language_model.get_input_embeddings()
            hf_embeds = embed(hf_inputs["input_ids"])
            position_ids_3d = torch_model.model.compute_3d_position_ids(
                input_ids=hf_inputs["input_ids"],
                image_grid_thw=hf_inputs["image_grid_thw"],
                attention_mask=hf_inputs["attention_mask"],
                inputs_embeds=hf_embeds,
            )
        position_ids = position_ids_3d.numpy().astype(np.int64)
        attention_mask = hf_inputs["attention_mask"].numpy().astype(np.int64)

        decoder_session = OnnxModelSession(pkg["decoder"])
        decoder_feeds: dict[str, np.ndarray] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        for i in range(config.num_hidden_layers):
            kv_shape = (1, config.num_key_value_heads, 0, config.head_dim)
            decoder_feeds[f"past_key_values.{i}.key"] = np.zeros(kv_shape, dtype=np.float32)
            decoder_feeds[f"past_key_values.{i}.value"] = np.zeros(kv_shape, dtype=np.float32)

        decoder_out = decoder_session.run(decoder_feeds)
        decoder_session.close()

        # 3-model pipeline should match HF with slightly looser tolerance
        # (vision + embedding + decoder accumulate small numerical differences)
        assert_logits_close(
            decoder_out["logits"],
            hf_logits,
            rtol=2e-2,
            atol=2e-1,
        )

    def test_vision_features_match_hf(self, model_id: str):
        """ONNX vision encoder features match HuggingFace with cos > 0.999.

        This is a targeted regression guard for:
        - Rotary embedding dimension (must be head_dim//2, not head_dim)
        - fullatt_block_indexes config extraction (windowed vs full attn)
        Both bugs produce cos < 0.3 when broken.
        """
        pkg = _build_qwen25vl_3model(model_id)

        # HF reference: run vision encoder on a real image
        torch_model, _, _ = load_torch_multimodal_model(model_id)
        processor = transformers.AutoProcessor.from_pretrained(model_id)

        image = Image.open("testdata/pipeline-cat-chonk.jpeg")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Describe"},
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

        # HF vision forward
        with torch.no_grad():
            hf_visual = torch_model.model.visual(
                hf_inputs["pixel_values"],
                grid_thw=hf_inputs["image_grid_thw"],
            )
        hf_features = hf_visual.cpu().numpy()

        # ONNX vision forward
        pixel_values = hf_inputs["pixel_values"].numpy().astype(np.float32)
        grid_thw = hf_inputs["image_grid_thw"].numpy().astype(np.int64)

        vision_session = OnnxModelSession(pkg["vision"])
        vision_out = vision_session.run({"pixel_values": pixel_values, "grid_thw": grid_thw})
        vision_session.close()
        onnx_features = vision_out["image_features"]

        # Shape must match
        assert onnx_features.shape == hf_features.shape, (
            f"Shape mismatch: ONNX {onnx_features.shape} vs HF {hf_features.shape}"
        )

        # Cosine similarity — must be nearly identical
        dot = np.sum(onnx_features * hf_features)
        norm_a = np.sqrt(np.sum(onnx_features**2))
        norm_b = np.sqrt(np.sum(hf_features**2))
        cos_sim = dot / (norm_a * norm_b + 1e-12)
        max_diff = np.max(np.abs(onnx_features - hf_features))

        print(f"\n[vision features] cos={cos_sim:.6f} max_diff={max_diff:.6f}")

        # cos > 0.999 is tight; before fix it was 0.247
        assert cos_sim > 0.999, (
            f"Vision features diverged: cos={cos_sim:.6f} "
            f"(expected > 0.999). Check rotary dim and "
            f"fullatt_block_indexes config extraction."
        )
        assert max_diff < 0.01, f"Vision features max_diff={max_diff:.6f} (expected < 0.01)"

    def test_package_save_load(self, model_id: str, tmp_path):
        """Verify ModelPackage.save() creates correct directory structure."""
        pkg = _build_qwen25vl_3model(model_id)
        import os

        pkg.save(str(tmp_path))

        # 3-model package saves each component in its own subdirectory
        assert os.path.isfile(tmp_path / "model" / "model.onnx")
        assert os.path.isfile(tmp_path / "vision" / "model.onnx")
        assert os.path.isfile(tmp_path / "embedding" / "model.onnx")


# ---------------------------------------------------------------------------
# Qwen3-VL 3-model split
# ---------------------------------------------------------------------------

_VL3_QWEN3_MODELS = [
    pytest.param(
        "Qwen/Qwen3-VL-2B-Instruct",
        id="qwen3-vl-2b-3model",
    ),
]


def _build_qwen3vl_3model(model_id: str):
    """Build Qwen3-VL 3-model package with real weights."""
    pkg = build(model_id, dtype="f32", load_weights=True)
    return pkg


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _VL3_QWEN3_MODELS)
class TestQwen3VL3Model:
    """Integration tests for Qwen3-VL 3-model split."""

    def test_all_weights_assigned(self, model_id: str):
        """Verify every ONNX initializer has weights (no missing weights)."""
        pkg = _build_qwen3vl_3model(model_id)

        assert "decoder" in pkg
        assert "vision" in pkg
        assert "embedding" in pkg

        for name, model in pkg.items():
            for init_name, init in model.graph.initializers.items():
                if init_name.startswith("const_"):
                    continue
                assert init.const_value is not None, (
                    f"[{name}] Initializer '{init_name}' has no weights"
                )

    def test_decoder_prefill_logits_match(self, model_id: str):
        """Decoder + embedding produce logits matching HF text-only forward."""
        import numpy as np

        from onnx_genai_models._testing.ort_inference import OnnxModelSession
        from onnx_genai_models._testing.torch_reference import (
            load_torch_multimodal_model,
        )

        pkg = _build_qwen3vl_3model(model_id)
        config = _get_config(model_id)

        torch_model, _, _ = load_torch_multimodal_model(model_id)
        torch_model.eval()

        # Run HF text-only forward
        input_ids = torch.randint(0, 100, (1, 8), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        # MRoPE: position_ids (3, batch, seq)
        seq_len = input_ids.shape[1]
        pos = torch.arange(seq_len).unsqueeze(0)
        position_ids = pos.unsqueeze(0).expand(3, -1, -1)

        with torch.no_grad():
            hf_out = torch_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        hf_logits = hf_out.logits.numpy()

        # Run ONNX: first embedding, then decoder
        embed_sess = OnnxModelSession(pkg["embedding"])
        image_features = np.zeros((0, config.hidden_size), dtype=np.float32)
        embed_out = embed_sess.run(
            {
                "input_ids": input_ids.numpy(),
                "image_features": image_features,
            }
        )
        inputs_embeds = embed_out["inputs_embeds"]

        decoder_sess = OnnxModelSession(pkg["decoder"])
        past_kv = {}
        for i in range(config.num_hidden_layers):
            past_kv[f"past_key_values.{i}.key"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim), dtype=np.float32
            )
            past_kv[f"past_key_values.{i}.value"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim), dtype=np.float32
            )

        decoder_out = decoder_sess.run(
            {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask.numpy(),
                "position_ids": position_ids.numpy(),
                **past_kv,
            }
        )
        onnx_logits = decoder_out["logits"]

        np.testing.assert_allclose(
            onnx_logits,
            hf_logits,
            rtol=1e-3,
            atol=1e-3,
        )

    def test_3model_vision_pipeline(self, model_id: str):
        """Run full 3-model pipeline (vision→embedding→decoder) with image.

        Processes a real image through all 3 ONNX models and compares
        the decoder logits against the HuggingFace single-model forward.
        """
        pkg = _build_qwen3vl_3model(model_id)
        config = _get_config(model_id)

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

        # Step 1: Vision model
        pixel_values = hf_inputs["pixel_values"].numpy().astype(np.float32)
        grid_thw = hf_inputs["image_grid_thw"].numpy().astype(np.int64)

        vision_session = OnnxModelSession(pkg["vision"])
        vision_out = vision_session.run(
            {
                "pixel_values": pixel_values,
                "grid_thw": grid_thw,
            }
        )
        vision_session.close()
        image_features = vision_out["image_features"]

        # Step 2: Embedding model
        input_ids = hf_inputs["input_ids"].numpy().astype(np.int64)
        embedding_session = OnnxModelSession(pkg["embedding"])
        embed_out = embedding_session.run(
            {
                "input_ids": input_ids,
                "image_features": image_features,
            }
        )
        embedding_session.close()
        inputs_embeds = embed_out["inputs_embeds"]

        # Step 3: Decoder with MRoPE position_ids from HF
        with torch.no_grad():
            embed = torch_model.model.language_model.get_input_embeddings()
            hf_embeds = embed(hf_inputs["input_ids"])
            position_ids_3d = torch_model.model.compute_3d_position_ids(
                input_ids=hf_inputs["input_ids"],
                image_grid_thw=hf_inputs["image_grid_thw"],
                attention_mask=hf_inputs["attention_mask"],
                inputs_embeds=hf_embeds,
            )
        position_ids = position_ids_3d.numpy().astype(np.int64)
        attention_mask = hf_inputs["attention_mask"].numpy().astype(np.int64)

        decoder_sess = OnnxModelSession(pkg["decoder"])
        decoder_feeds: dict[str, np.ndarray] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        for i in range(config.num_hidden_layers):
            kv_shape = (1, config.num_key_value_heads, 0, config.head_dim)
            decoder_feeds[f"past_key_values.{i}.key"] = np.zeros(kv_shape, dtype=np.float32)
            decoder_feeds[f"past_key_values.{i}.value"] = np.zeros(kv_shape, dtype=np.float32)

        decoder_out = decoder_sess.run(decoder_feeds)
        decoder_sess.close()

        assert_logits_close(
            decoder_out["logits"],
            hf_logits,
            rtol=2e-2,
            atol=2e-1,
        )


# ---------------------------------------------------------------------------
# Encoder-only models (BERT, DistilBERT, etc.)
# ---------------------------------------------------------------------------

_ENCODER_MODELS = [
    pytest.param("google-bert/bert-base-uncased", False, id="bert-base"),
    pytest.param("distilbert/distilbert-base-uncased", False, id="distilbert-base"),
    pytest.param("FacebookAI/roberta-base", False, id="roberta-base"),
    pytest.param("albert/albert-base-v2", False, id="albert-base"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _ENCODER_MODELS)
class TestEncoderOnlyForward:
    """Compare encoder-only hidden states between ONNX and PyTorch."""

    def test_hidden_states_match(self, model_id: str, trust_remote_code: bool):
        """Forward pass: input_ids → last_hidden_state."""
        from onnx_genai_models._testing.torch_reference import (
            load_torch_encoder_model,
            torch_encoder_forward,
        )

        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_encoder_model(model_id)

        prompt = "The capital of France is Paris."
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)
        token_type_ids = tokens.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.astype(np.int64)

        torch_hidden = torch_encoder_forward(
            torch_model, input_ids, attention_mask, token_type_ids
        )

        session = OnnxModelSession(onnx_model)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            feeds["token_type_ids"] = token_type_ids
        onnx_outputs = session.run(feeds)
        session.close()

        assert_logits_close(
            onnx_outputs["last_hidden_state"],
            torch_hidden,
            rtol=1e-3,
            atol=1e-3,
        )


# ---------------------------------------------------------------------------
# Seq2seq models (BART, T5)
# ---------------------------------------------------------------------------

_SEQ2SEQ_MODELS = [
    pytest.param("facebook/bart-base", False, id="bart-base"),
    pytest.param("google-t5/t5-small", False, id="t5-small"),
    pytest.param("Helsinki-NLP/opus-mt-en-de", False, id="marian-en-de"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _SEQ2SEQ_MODELS)
class TestSeq2SeqForward:
    """Compare seq2seq encoder/decoder between ONNX and PyTorch."""

    def test_encoder_hidden_states_match(self, model_id: str, trust_remote_code: bool):
        """Encoder forward: input_ids → last_hidden_state."""
        from onnx_genai_models import build
        from onnx_genai_models._testing.torch_reference import (
            load_torch_seq2seq_model,
            torch_seq2seq_encoder_forward,
        )

        pkg = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_seq2seq_model(model_id)

        prompt = "Translate English to French: The house is wonderful."
        tokens = tokenizer(prompt, return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        attention_mask = tokens["attention_mask"].astype(np.int64)

        torch_enc = torch_seq2seq_encoder_forward(torch_model, input_ids, attention_mask)

        encoder_session = OnnxModelSession(pkg["encoder"])
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        onnx_enc = encoder_session.run(feeds)
        encoder_session.close()

        assert_logits_close(
            onnx_enc["last_hidden_state"],
            torch_enc,
            rtol=1e-3,
            atol=1e-3,
        )

    def test_decoder_prefill_logits_match(self, model_id: str, trust_remote_code: bool):
        """Decoder prefill: decoder_input_ids + encoder_hidden_states → logits."""
        from onnx_genai_models import build
        from onnx_genai_models._testing.torch_reference import (
            load_torch_seq2seq_model,
            torch_seq2seq_decoder_forward,
            torch_seq2seq_encoder_forward,
        )

        pkg = build(model_id, dtype="f32", load_weights=True)
        torch_model, tokenizer = load_torch_seq2seq_model(model_id)

        # Encode
        src = "Translate English to French: The house is wonderful."
        src_tokens = tokenizer(src, return_tensors="np")
        input_ids = src_tokens["input_ids"].astype(np.int64)
        attention_mask = src_tokens["attention_mask"].astype(np.int64)
        enc_hidden = torch_seq2seq_encoder_forward(torch_model, input_ids, attention_mask)

        # Decoder input (start token)
        decoder_start_id = torch_model.config.decoder_start_token_id
        if decoder_start_id is None:
            decoder_start_id = tokenizer.pad_token_id
        decoder_input_ids = np.array([[decoder_start_id]], dtype=np.int64)

        torch_logits, _ = torch_seq2seq_decoder_forward(
            torch_model, decoder_input_ids, enc_hidden, attention_mask
        )

        # ONNX decoder
        hf_config = transformers.AutoConfig.from_pretrained(model_id)
        num_decoder_layers = getattr(
            hf_config, "num_decoder_layers", hf_config.num_hidden_layers
        )
        num_heads = hf_config.num_attention_heads
        head_dim = hf_config.d_model // num_heads

        decoder_session = OnnxModelSession(pkg["decoder"])
        feeds: dict[str, np.ndarray] = {
            "input_ids": decoder_input_ids,
            "encoder_hidden_states": enc_hidden,
            "attention_mask": attention_mask,
        }
        for i in range(num_decoder_layers):
            feeds[f"past_key_values.{i}.self.key"] = np.zeros(
                (1, num_heads, 0, head_dim), dtype=np.float32
            )
            feeds[f"past_key_values.{i}.self.value"] = np.zeros(
                (1, num_heads, 0, head_dim), dtype=np.float32
            )
            feeds[f"past_key_values.{i}.cross.key"] = np.zeros(
                (1, num_heads, 0, head_dim), dtype=np.float32
            )
            feeds[f"past_key_values.{i}.cross.value"] = np.zeros(
                (1, num_heads, 0, head_dim), dtype=np.float32
            )
        onnx_out = decoder_session.run(feeds)
        decoder_session.close()

        assert_logits_close(onnx_out["logits"], torch_logits, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Vision models (ViT, CLIP)
# ---------------------------------------------------------------------------

_VISION_MODELS = [
    pytest.param("google/vit-base-patch16-224", False, id="vit-base"),
    pytest.param("facebook/dinov2-small", False, id="dinov2-small"),
    pytest.param("microsoft/beit-base-patch16-224", False, id="beit-base"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _VISION_MODELS)
class TestVisionForward:
    """Compare vision model hidden states between ONNX and PyTorch."""

    def test_hidden_states_match(self, model_id: str, trust_remote_code: bool):
        """Forward pass: pixel_values → last_hidden_state."""
        from onnx_genai_models._testing.torch_reference import (
            load_torch_vision_model,
            torch_vision_forward,
        )

        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, processor = load_torch_vision_model(model_id)

        # Random image input
        rng = np.random.default_rng(42)
        image_size = processor.size.get("height", 224) if hasattr(processor, "size") else 224
        pixel_values = rng.standard_normal((1, 3, image_size, image_size)).astype(np.float32)

        torch_hidden = torch_vision_forward(torch_model, pixel_values)

        session = OnnxModelSession(onnx_model)
        feeds = {"pixel_values": pixel_values}
        onnx_outputs = session.run(feeds)
        session.close()

        assert_logits_close(
            onnx_outputs["last_hidden_state"],
            torch_hidden,
            rtol=1e-3,
            atol=1e-3,
        )


# ---------------------------------------------------------------------------
# Audio models (Wav2Vec2, HuBERT)
# ---------------------------------------------------------------------------

_AUDIO_MODELS = [
    pytest.param("facebook/wav2vec2-base", False, id="wav2vec2-base"),
    pytest.param("facebook/hubert-base-ls960", False, id="hubert-base"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id,trust_remote_code", _AUDIO_MODELS)
class TestAudioForward:
    """Compare audio model hidden states between ONNX and PyTorch."""

    def test_hidden_states_match(self, model_id: str, trust_remote_code: bool):
        """Forward pass: input_values → last_hidden_state."""
        from onnx_genai_models._testing.torch_reference import (
            load_torch_audio_model,
            torch_audio_forward,
        )

        onnx_model = build(model_id, dtype="f32", load_weights=True)
        torch_model, _processor = load_torch_audio_model(model_id)

        # Random audio waveform (1 second at 16kHz)
        rng = np.random.default_rng(42)
        input_values = rng.standard_normal((1, 16000)).astype(np.float32)

        torch_hidden = torch_audio_forward(torch_model, input_values)

        session = OnnxModelSession(onnx_model)
        feeds = {"input_values": input_values}
        onnx_outputs = session.run(feeds)
        session.close()

        assert_logits_close(
            onnx_outputs["last_hidden_state"],
            torch_hidden,
            rtol=1e-3,
            atol=1e-3,
        )


# ---------------------------------------------------------------------------
# Diffusers VAE Tests
# ---------------------------------------------------------------------------


class TestQwenImageVAEDecoder:
    """Compare QwenImage 3D VAE decoder between ONNX and diffusers PyTorch."""

    @pytest.mark.integration
    def test_decoder_matches_diffusers(self):
        """Decode a random latent and compare outputs."""
        import onnx_ir
        import onnxruntime as ort
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import (
            AutoencoderKLQwenImage,
        )

        from onnx_genai_models._diffusers_configs import QwenImageVAEConfig
        from onnx_genai_models._exporter import apply_weights
        from onnx_genai_models.models.qwen_image_vae import AutoencoderKLQwenImageModel
        from onnx_genai_models.tasks._qwen_image_vae import QwenImageVAETask

        # Tiny VAE for fast testing
        hf = AutoencoderKLQwenImage(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 2],
            num_res_blocks=1,
            temperal_downsample=[False],
        )
        hf.eval()

        # Build ONNX decoder
        config = QwenImageVAEConfig(
            base_dim=8,
            z_dim=4,
            dim_mult=(1, 2),
            num_res_blocks=1,
            temperal_downsample=(False,),
        )
        module = AutoencoderKLQwenImageModel(config)
        task = QwenImageVAETask()
        dec_model = task._build_decoder_graph(module, config, 23)
        sd = module.preprocess_weights(dict(hf.state_dict()))
        apply_weights(dec_model, sd)

        # Reference: diffusers decode
        torch.manual_seed(42)
        z = torch.randn(1, 4, 1, 4, 4)
        with torch.no_grad():
            hf_out = hf.decode(z).sample.numpy()

        # ONNX decode
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            onnx_ir.save(dec_model, f.name)
            sess = ort.InferenceSession(f.name)
            onnx_out = sess.run(None, {"latent_sample": z.numpy()})[0]

        np.testing.assert_allclose(onnx_out, hf_out, atol=1e-4, rtol=1e-4)

    @pytest.mark.integration
    def test_encoder_matches_diffusers(self):
        """Encode a random image and compare outputs."""
        import onnx_ir
        import onnxruntime as ort
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import (
            AutoencoderKLQwenImage,
        )

        from onnx_genai_models._diffusers_configs import QwenImageVAEConfig
        from onnx_genai_models._exporter import apply_weights
        from onnx_genai_models.models.qwen_image_vae import AutoencoderKLQwenImageModel
        from onnx_genai_models.tasks._qwen_image_vae import QwenImageVAETask

        hf = AutoencoderKLQwenImage(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 2],
            num_res_blocks=1,
            temperal_downsample=[False],
        )
        hf.eval()

        config = QwenImageVAEConfig(
            base_dim=8,
            z_dim=4,
            dim_mult=(1, 2),
            num_res_blocks=1,
            temperal_downsample=(False,),
        )
        module = AutoencoderKLQwenImageModel(config)
        task = QwenImageVAETask()
        enc_model = task._build_encoder_graph(module, config, 23)
        sd = module.preprocess_weights(dict(hf.state_dict()))
        apply_weights(enc_model, sd)

        torch.manual_seed(42)
        x = torch.randn(1, 3, 1, 16, 16)
        with torch.no_grad():
            hf_out = hf._encode(x).numpy()

        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            onnx_ir.save(enc_model, f.name)
            sess = ort.InferenceSession(f.name)
            onnx_out = sess.run(None, {"sample": x.numpy()})[0]

        np.testing.assert_allclose(onnx_out, hf_out, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Qwen3.5 hybrid (DeltaNet + full attention) — random-weight tests
# ---------------------------------------------------------------------------


def _build_and_compare_qwen35(hf_model, text_config, onnx_module_cls):
    """Shared helper: build ONNX model, load HF weights, compare logits."""
    import onnx_ir as ir

    from onnx_genai_models import build_from_module
    from onnx_genai_models._exporter import apply_weights

    arch_config = ArchitectureConfig.from_transformers(text_config)
    # Force float32 for numerical comparison (HF config may default to bf16)
    arch_config.dtype = ir.DataType.FLOAT
    onnx_module = onnx_module_cls(arch_config)
    pkg = build_from_module(onnx_module, arch_config, task="text-generation")
    onnx_model = pkg["model"]

    # Preprocess and apply HF weights
    state_dict = dict(hf_model.state_dict())
    preprocessed = onnx_module.preprocess_weights(state_dict)
    apply_weights(onnx_model, preprocessed)

    # Build inputs (seq_len=1 because DeltaNet layers only support
    # single-token decode in the ONNX implementation)
    rng = np.random.default_rng(42)
    seq_len = 1
    input_ids = rng.integers(0, arch_config.vocab_size, size=(1, seq_len)).astype(np.int64)
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

    # HF forward
    with torch.no_grad():
        out = hf_model(
            torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
            position_ids=torch.from_numpy(position_ids),
        )
        hf_logits = out.logits.numpy()

    # ONNX forward — build feeds from the model's actual inputs
    feeds = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    # Create empty KV cache feeds for all graph inputs that look like
    # KV cache tensors (past_key_values.*.key/value or present.*.key/value
    # for passthrough linear-attention layers).
    kv_shape = (1, arch_config.num_key_value_heads, 0, arch_config.head_dim)
    for inp in onnx_model.graph.inputs:
        name = inp.name
        if name in feeds:
            continue
        if name.endswith((".key", ".value")):
            feeds[name] = np.zeros(kv_shape, dtype=np.float32)

    session = OnnxModelSession(onnx_model)
    onnx_outputs = session.run(feeds)
    session.close()

    assert_logits_close(onnx_outputs["logits"], hf_logits, rtol=1e-3, atol=1e-3)


@pytest.mark.integration
def test_qwen35_prefill_logits_match():
    """Qwen3.5 (hybrid DeltaNet + attention) prefill vs HuggingFace."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
    )

    c = transformers.AutoConfig.from_pretrained("Qwen/Qwen3.5-27B")
    tc = c.text_config
    tc.num_hidden_layers = 4
    tc.layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]

    hf_model = Qwen3_5ForCausalLM._from_config(tc, dtype=torch.float32)
    hf_model.eval()

    _build_and_compare_qwen35(hf_model, tc, models.Qwen35CausalLMModel)


@pytest.mark.integration
def test_qwen35_moe_prefill_logits_match():
    """Qwen3.5-MoE prefill vs HuggingFace."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
    )

    c = transformers.AutoConfig.from_pretrained("Qwen/Qwen3.5-35B-A3B")
    tc = c.text_config
    tc.num_hidden_layers = 4
    tc.layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    tc.num_experts = 4
    tc.num_experts_per_tok = 2
    # Use the registered model_type for ArchitectureConfig
    tc.model_type = "qwen3_5_moe"

    hf_model = Qwen3_5MoeForCausalLM._from_config(tc, dtype=torch.float32)
    hf_model.eval()

    _build_and_compare_qwen35(hf_model, tc, models.Qwen35MoECausalLMModel)


# ---------------------------------------------------------------------------
# Qwen3-Coder-Next (hybrid DeltaNet + attention + MoE) integration tests
#
# Requires transformers >= 5.2.0 (qwen3_next modeling).
# Uses random-weight pattern since the model is 80B total params.
# ---------------------------------------------------------------------------


def _build_and_compare_qwen3_next(hf_model, config, onnx_module_cls):
    """Build ONNX model, load HF random weights, compare logits."""
    import onnx_ir as ir

    from onnx_genai_models import build_from_module
    from onnx_genai_models._exporter import apply_weights

    arch_config = ArchitectureConfig.from_transformers(config)
    arch_config.dtype = ir.DataType.FLOAT
    onnx_module = onnx_module_cls(arch_config)
    pkg = build_from_module(onnx_module, arch_config, task="text-generation")
    onnx_model = pkg["model"]

    # Apply HF random weights
    state_dict = dict(hf_model.state_dict())
    preprocessed = onnx_module.preprocess_weights(state_dict)
    apply_weights(onnx_model, preprocessed)

    # Single-token decode (DeltaNet layers don't support longer prefill)
    rng = np.random.default_rng(42)
    seq_len = 1
    input_ids = rng.integers(0, arch_config.vocab_size, size=(1, seq_len)).astype(np.int64)
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

    # HF forward
    with torch.no_grad():
        out = hf_model(
            torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
            position_ids=torch.from_numpy(position_ids),
        )
        hf_logits = out.logits.numpy()

    # ONNX forward
    feeds = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    kv_shape = (1, arch_config.num_key_value_heads, 0, arch_config.head_dim)
    for inp in onnx_model.graph.inputs:
        name = inp.name
        if name in feeds:
            continue
        if name.endswith((".key", ".value")):
            feeds[name] = np.zeros(kv_shape, dtype=np.float32)
        elif name.endswith((".conv_state", ".recurrent_state")):
            # Hybrid cache: use shape from the graph input
            shape = tuple(d if isinstance(d, int) else 0 for d in inp.shape)
            feeds[name] = np.zeros(shape, dtype=np.float32)

    session = OnnxModelSession(onnx_model)
    onnx_outputs = session.run(feeds)
    session.close()

    assert_logits_close(onnx_outputs["logits"], hf_logits, rtol=1e-3, atol=1e-3)


@pytest.mark.integration
def test_qwen3_next_prefill_logits_match():
    """Qwen3-Coder-Next (hybrid DeltaNet + attention + MoE) vs HuggingFace."""
    try:
        from transformers.models.qwen3_next.modeling_qwen3_next import (
            Qwen3NextForCausalLM,
        )
    except (ImportError, ModuleNotFoundError):
        pytest.skip("Qwen3-Next requires transformers >= 5.2.0")

    c = transformers.AutoConfig.from_pretrained("Qwen/Qwen3-Coder-Next")
    # Reduce to 4 layers (3 DeltaNet + 1 full attention) with tiny MoE
    c.num_hidden_layers = 4
    c.num_experts = 4
    c.num_experts_per_tok = 2

    hf_model = Qwen3NextForCausalLM._from_config(c, dtype=torch.float32)
    hf_model.eval()

    _build_and_compare_qwen3_next(hf_model, c, models.Qwen3NextCausalLMModel)
