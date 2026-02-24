# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for onnxruntime-genai inference.

Verifies that exported ONNX models work end-to-end with the
onnxruntime-genai inference runtime. Requires the ``ort-genai``
extra to be installed::

    pip install onnx-genai-models[ort-genai]

Run::

    pytest tests/ort_genai_test.py -m integration -sv
"""

from __future__ import annotations

import json
import os

import pytest

ort_genai = pytest.importorskip("onnxruntime_genai")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_flat(pkg, output_dir: str) -> None:
    """Save package models flat: ``{name}.onnx`` in one directory.

    This is the layout expected by onnxruntime-genai.
    """
    import onnx_ir as ir

    os.makedirs(output_dir, exist_ok=True)
    for name, model in pkg.items():
        onnx_path = os.path.join(output_dir, f"{name}.onnx")
        ir.save(model, onnx_path, external_data=f"{name}.onnx.data")


def _write_genai_config(config, output_dir: str, *, model_type: str = "qwen2_5_vl") -> None:
    """Write a minimal genai_config.json for a VL 3-model split."""
    genai_config = {
        "model": {
            "bos_token_id": 151643,
            "context_length": 4096,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "filename": "model.onnx",
                "head_size": config.head_dim,
                "hidden_size": config.hidden_size,
                "inputs": {
                    "inputs_embeds": "inputs_embeds",
                    "attention_mask": "attention_mask",
                    "position_ids": "position_ids",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "num_attention_heads": config.num_attention_heads,
                "num_hidden_layers": config.num_hidden_layers,
                "num_key_value_heads": config.num_key_value_heads,
            },
            "embedding": {
                "filename": "embedding.onnx",
                "inputs": {
                    "input_ids": "input_ids",
                    "image_features": "image_features",
                },
                "outputs": {
                    "inputs_embeds": "inputs_embeds",
                },
            },
            "vision": {
                "filename": "vision.onnx",
                "inputs": {
                    "pixel_values": "pixel_values",
                    "image_grid_thw": "image_grid_thw",
                },
                "outputs": {
                    "image_features": "image_features",
                },
            },
            "eos_token_id": [151645, 151643],
            "pad_token_id": 151643,
            "type": model_type,
            "vocab_size": config.vocab_size,
        },
        "search": {
            "diversity_penalty": 0.0,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": 4096,
            "min_length": 0,
            "no_repeat_ngram_size": 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": False,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
        },
    }
    path = os.path.join(output_dir, "genai_config.json")
    with open(path, "w") as f:
        json.dump(genai_config, f, indent=4)


def _copy_tokenizer(model_id: str, output_dir: str) -> None:
    """Copy tokenizer files and processor config from the HuggingFace cache."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    processor.save_pretrained(output_dir)

    # ORT GenAI expects ort-extensions processor_config.json format
    _write_processor_config(processor, output_dir)


def _write_processor_config(processor, output_dir: str) -> None:
    """Write processor_config.json in the ort-extensions format."""
    ip = processor.image_processor
    processor_config = {
        "processor": {
            "name": "qwen2_5_image_processor",
            "transforms": [
                {
                    "operation": {
                        "name": "decode_image",
                        "type": "DecodeImage",
                        "attrs": {"color_space": "RGB"},
                    }
                },
                {
                    "operation": {
                        "name": "convert_to_rgb",
                        "type": "ConvertRGB",
                    }
                },
                {
                    "operation": {
                        "name": "resize",
                        "type": "Resize",
                        "attrs": {
                            "width": 540,
                            "height": 360,
                            "smart_resize": 1,
                            "min_pixels": ip.size.get("shortest_edge", 3136),
                            "max_pixels": ip.size.get("longest_edge", 12845056),
                            "patch_size": ip.patch_size,
                            "merge_size": ip.merge_size,
                        },
                    }
                },
                {
                    "operation": {
                        "name": "rescale",
                        "type": "Rescale",
                        "attrs": {"rescale_factor": ip.rescale_factor},
                    }
                },
                {
                    "operation": {
                        "name": "normalize",
                        "type": "Normalize",
                        "attrs": {
                            "mean": list(ip.image_mean),
                            "std": list(ip.image_std),
                            "qwen2_5_vl": 1,
                        },
                    }
                },
                {
                    "operation": {
                        "name": "patch_image",
                        "type": "PatchImage",
                        "attrs": {
                            "patch_size": ip.patch_size,
                            "temporal_patch_size": ip.temporal_patch_size,
                            "merge_size": ip.merge_size,
                        },
                    }
                },
            ],
        }
    }
    with open(os.path.join(output_dir, "processor_config.json"), "w") as f:
        json.dump(processor_config, f, indent=2)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_MODELS = [
    pytest.param("Qwen/Qwen2.5-VL-3B-Instruct", id="qwen2.5-vl-3b"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _MODELS)
class TestOrtGenaiQwen25VL:
    """End-to-end tests with onnxruntime-genai for Qwen2.5-VL."""

    def test_text_generation(self, model_id: str, tmp_path):
        """Build, save, and run text generation with onnxruntime-genai."""
        from onnx_genai_models import build

        # Build 3-model package with weights
        pkg = build(model_id, dtype="f32", load_weights=True)
        assert "model" in pkg
        assert "vision" in pkg
        assert "embedding" in pkg

        # Save in flat layout for ORT GenAI
        output_dir = str(tmp_path / "qwen25vl")
        _save_flat(pkg, output_dir)
        _write_genai_config(pkg.config, output_dir)
        _copy_tokenizer(model_id, output_dir)

        # Verify files exist
        assert os.path.isfile(os.path.join(output_dir, "model.onnx"))
        assert os.path.isfile(os.path.join(output_dir, "vision.onnx"))
        assert os.path.isfile(os.path.join(output_dir, "embedding.onnx"))
        assert os.path.isfile(os.path.join(output_dir, "genai_config.json"))
        assert os.path.isfile(os.path.join(output_dir, "tokenizer.json"))

        # Load with onnxruntime-genai
        model = ort_genai.Model(output_dir)
        tokenizer = ort_genai.Tokenizer(model)

        # Text-only generation (no image)
        prompt = "The capital of France is"
        input_ids = tokenizer.encode(prompt)

        params = ort_genai.GeneratorParams(model)
        params.set_search_options(max_length=len(input_ids) + 20)

        generator = ort_genai.Generator(model, params)
        generator.append_tokens(input_ids)

        generated_tokens = list(input_ids)
        max_new = 20
        for _ in range(max_new):
            if generator.is_done():
                break
            generator.generate_next_token()
            new_token = generator.get_next_tokens()[0]
            generated_tokens.append(new_token)

        output_text = tokenizer.decode(generated_tokens)
        print(f"\nPrompt: {prompt!r}")
        print(f"Output: {output_text!r}")

        # Basic sanity: output should be longer than input
        assert len(generated_tokens) > len(input_ids), (
            "Model should generate at least one token"
        )
        del generator

    @pytest.mark.skip(
        reason="Requires ort-extensions processor_config.json format (not HuggingFace format)"
    )
    def test_multimodal_processor_loads(self, model_id: str, tmp_path):
        """Verify the multimodal processor can be created."""
        from onnx_genai_models import build

        pkg = build(model_id, dtype="f32", load_weights=True)

        output_dir = str(tmp_path / "qwen25vl")
        _save_flat(pkg, output_dir)
        _write_genai_config(pkg.config, output_dir)
        _copy_tokenizer(model_id, output_dir)

        model = ort_genai.Model(output_dir)
        processor = model.create_multimodal_processor()
        tokenizer = ort_genai.Tokenizer(model)
        token_stream = processor.create_stream()

        assert processor is not None
        assert tokenizer is not None
        assert token_stream is not None

        # Test chat template application
        messages = [
            {
                "role": "user",
                "content": "Hello, how are you?",
            }
        ]
        full_prompt = tokenizer.apply_chat_template(
            json.dumps(messages), add_generation_prompt=True
        )
        assert len(full_prompt) > 0


# ---------------------------------------------------------------------------
# Qwen3-VL ORT GenAI tests
# ---------------------------------------------------------------------------

_QWEN3VL_MODELS = [
    pytest.param("Qwen/Qwen3-VL-2B-Instruct", id="qwen3-vl-2b"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_id", _QWEN3VL_MODELS)
class TestOrtGenaiQwen3VL:
    """End-to-end tests with onnxruntime-genai for Qwen3-VL.

    Qwen3-VL uses the same 3-model I/O contract as Qwen2.5-VL.
    ORT GenAI loads it with model type ``qwen2_5_vl`` since the
    runtime pipeline is identical for text-only generation.
    """

    def test_text_generation(self, model_id: str, tmp_path):
        """Build, save, and run text generation with onnxruntime-genai."""
        from onnx_genai_models import build

        pkg = build(model_id, dtype="f32", load_weights=True)
        assert "model" in pkg
        assert "vision" in pkg
        assert "embedding" in pkg

        output_dir = str(tmp_path / "qwen3vl")
        _save_flat(pkg, output_dir)
        # Use qwen2_5_vl model type — ORT GenAI doesn't have qwen3_vl yet
        _write_genai_config(pkg.config, output_dir, model_type="qwen2_5_vl")
        _copy_tokenizer(model_id, output_dir)

        model = ort_genai.Model(output_dir)
        tokenizer = ort_genai.Tokenizer(model)

        prompt = "The capital of France is"
        input_ids = tokenizer.encode(prompt)

        params = ort_genai.GeneratorParams(model)
        params.set_search_options(max_length=len(input_ids) + 20)

        generator = ort_genai.Generator(model, params)
        generator.append_tokens(input_ids)

        generated_tokens = list(input_ids)
        for _ in range(20):
            if generator.is_done():
                break
            generator.generate_next_token()
            new_token = generator.get_next_tokens()[0]
            generated_tokens.append(new_token)

        output_text = tokenizer.decode(generated_tokens)
        print(f"\nPrompt: {prompt!r}")
        print(f"Output: {output_text!r}")

        assert len(generated_tokens) > len(input_ids), (
            "Model should generate at least one token"
        )
        del generator
