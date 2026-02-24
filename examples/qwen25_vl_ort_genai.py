#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL generation with onnxruntime-genai.

Builds the 3-model ONNX package (decoder, vision encoder, embedding),
saves it in the flat layout expected by onnxruntime-genai, and runs
text generation — with or without an image.

Requirements::

    pip install onnx-genai-models[ort-genai]

Usage::

    # Text-only generation:
    python examples/qwen25_vl_ort_genai.py

    # With an image:
    python examples/qwen25_vl_ort_genai.py --image testdata/pipeline-cat-chonk.jpeg

    # Use a pre-built model directory:
    python examples/qwen25_vl_ort_genai.py --model-dir output/qwen25vl/

    # Build and save (skip inference):
    python examples/qwen25_vl_ort_genai.py --save-to output/qwen25vl/
"""

from __future__ import annotations

import argparse
import json
import os

import onnxruntime_genai as og

# ---------------------------------------------------------------------------
# Model export helpers
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 50


def _save_flat(pkg, output_dir: str) -> None:
    """Save all models flat in one directory for onnxruntime-genai."""
    import onnx_ir as ir

    os.makedirs(output_dir, exist_ok=True)
    for name, model in pkg.items():
        ir.save(
            model,
            os.path.join(output_dir, f"{name}.onnx"),
            external_data=f"{name}.onnx.data",
        )


def _write_genai_config(config, output_dir: str) -> None:
    """Write genai_config.json for the Qwen2.5-VL 3-model split."""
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
            "type": "qwen2_5_vl",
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
    with open(os.path.join(output_dir, "genai_config.json"), "w") as f:
        json.dump(genai_config, f, indent=4)


def _copy_tokenizer(model_id: str, output_dir: str) -> None:
    """Copy tokenizer files and processor config from the HuggingFace cache."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    processor.save_pretrained(output_dir)

    # ORT GenAI expects ort-extensions processor_config.json format
    # (not the HuggingFace format), so overwrite with the correct schema.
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


def build_and_export(model_id: str, output_dir: str) -> None:
    """Build the 3-model ONNX package and save for onnxruntime-genai."""
    from onnx_genai_models import build

    print(f"Building {model_id!r} ...")
    pkg = build(model_id, dtype="f32", load_weights=True)
    print(f"Package components: {list(pkg.keys())}")

    print(f"Saving to {output_dir} ...")
    _save_flat(pkg, output_dir)
    _write_genai_config(pkg.config, output_dir)
    _copy_tokenizer(model_id, output_dir)
    print("Export complete.")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_text(model_dir: str, prompt: str, max_new_tokens: int) -> str:
    """Run text-only generation with onnxruntime-genai."""
    print(f"Loading model from {model_dir} ...")
    model = og.Model(model_dir)
    tokenizer = og.Tokenizer(model)

    input_ids = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(input_ids) + max_new_tokens)

    generator = og.Generator(model, params)
    generator.append_tokens(input_ids)

    print(f"\nPrompt: {prompt}")
    print("-" * 40)

    generated = list(input_ids)
    tokenizer_stream = tokenizer.create_stream()
    for _ in range(max_new_tokens):
        if generator.is_done():
            break
        generator.generate_next_token()
        token = generator.get_next_tokens()[0]
        generated.append(token)
        print(tokenizer_stream.decode(token), end="", flush=True)

    print()
    print("-" * 40)

    output = tokenizer.decode(generated)
    del generator
    return output


def generate_with_image(
    model_dir: str, prompt: str, image_path: str, max_new_tokens: int
) -> str:
    """Run multimodal generation (text + image) with onnxruntime-genai.

    The vision ONNX model requires pre-computed packed-attention inputs
    (``cu_seqlens``, ``cu_window_seqlens``, ``rotary_pos_ids``) that the
    built-in ORT GenAI processor doesn't provide.  We compute all inputs
    in Python using the HuggingFace processor and construct NamedTensors
    manually.
    """
    import numpy as np

    print(f"Loading model from {model_dir} ...")
    model = og.Model(model_dir)
    tokenizer = og.Tokenizer(model)

    # --- Image preprocessing via HuggingFace ---
    print(f"Loading image: {image_path}")
    from PIL import Image
    from transformers import AutoProcessor as HFProcessor

    hf_processor = HFProcessor.from_pretrained(MODEL_ID)
    pil_image = Image.open(image_path).convert("RGB")

    # Use the full HF processor to get pixel_values, grid_thw, and input_ids
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = hf_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    hf_out = hf_processor(text=text, images=[pil_image], return_tensors="pt")

    pixel_values_np = hf_out["pixel_values"].numpy().astype(np.float32)
    grid_thw_np = hf_out["image_grid_thw"].numpy().astype(np.int64)
    input_ids_np = hf_out["input_ids"].numpy().astype(np.int32)  # (1, seq_len) for ORT GenAI

    # Compute packed-attention inputs from grid_thw
    cu_seqlens, cu_window_seqlens, rotary_pos_ids = _compute_vision_inputs(
        grid_thw_np, hf_processor.image_processor
    )

    # Compute num_image_tokens
    spatial_merge_size = getattr(hf_processor.image_processor, "merge_size", 2)
    num_image_tokens = 0
    for i in range(len(grid_thw_np)):
        t, h, w = int(grid_thw_np[i, 0]), int(grid_thw_np[i, 1]), int(grid_thw_np[i, 2])
        num_image_tokens += (t * h * w) // (spatial_merge_size * spatial_merge_size)

    # --- Construct NamedTensors manually ---
    inputs = og.NamedTensors()
    inputs["input_ids"] = input_ids_np
    inputs["pixel_values"] = pixel_values_np
    inputs["image_grid_thw"] = grid_thw_np
    inputs["cu_seqlens"] = cu_seqlens
    inputs["cu_window_seqlens"] = cu_window_seqlens
    inputs["rotary_pos_ids"] = rotary_pos_ids
    inputs["num_image_tokens"] = np.array([num_image_tokens], dtype=np.int64)

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=input_ids_np.shape[1] + max_new_tokens)

    generator = og.Generator(model, params)
    generator.set_inputs(inputs)

    print(f"\nPrompt: {prompt}")
    print(f"Image:  {image_path}")
    print("-" * 40)

    tokenizer_stream = tokenizer.create_stream()
    tokens_generated = 0
    while not generator.is_done():
        generator.generate_next_token()
        token = generator.get_next_tokens()[0]
        print(tokenizer_stream.decode(token), end="", flush=True)
        tokens_generated += 1
        if tokens_generated >= max_new_tokens:
            break

    print()
    print("-" * 40)

    del generator


def _compute_vision_inputs(grid_thw, image_processor):
    """Compute cu_seqlens, cu_window_seqlens, rotary_pos_ids from grid_thw.

    Mirrors the logic in HuggingFace's Qwen2_5_VisionTransformerPretrainedModel.forward().
    """
    import numpy as np

    spatial_merge_size = getattr(image_processor, "merge_size", 2)
    spatial_merge_unit = spatial_merge_size * spatial_merge_size

    # Ensure grid_thw is 2D: (num_images, 3)
    if grid_thw.ndim == 1:
        grid_thw = grid_thw.reshape(1, 3)

    # --- cu_seqlens ---
    # repeat_interleave(h*w, t) then cumsum, pad with 0
    hw = grid_thw[:, 1] * grid_thw[:, 2]
    t = grid_thw[:, 0]
    seq_per_frame = np.repeat(hw, t)
    cu_seqlens = np.concatenate([[0], np.cumsum(seq_per_frame)]).astype(np.int64)

    # --- window_index and cu_window_seqlens ---
    # Mirrors Qwen2_5_VisionTransformerPretrainedModel.get_window_index()
    window_size = (
        getattr(image_processor, "merge_size", 2) * 7
    )  # window_size = merge_size * 7 = 14
    window_index_list = []
    cu_window_seqlens_list = [0]
    offset = 0

    for i in range(len(grid_thw)):
        ti, hi, wi = int(grid_thw[i, 0]), int(grid_thw[i, 1]), int(grid_thw[i, 2])
        num_patches = ti * hi * wi
        num_blocks = num_patches // spatial_merge_unit

        if hi % window_size == 0 and wi % window_size == 0:
            # Windowed
            nw_h = hi // window_size
            nw_w = wi // window_size
            window_patches = window_size * window_size
            # Build index to reorder patches into windows
            idx = np.arange(num_blocks).reshape(
                ti, hi // spatial_merge_size, wi // spatial_merge_size
            )
            idx = idx.reshape(
                ti,
                nw_h,
                window_size // spatial_merge_size,
                nw_w,
                window_size // spatial_merge_size,
            )
            idx = idx.transpose(0, 1, 3, 2, 4).reshape(
                -1, window_patches // spatial_merge_unit
            )
            for win in idx:
                window_index_list.extend((win + offset).tolist())
                cu_window_seqlens_list.append(
                    cu_window_seqlens_list[-1] + len(win) * spatial_merge_unit
                )
        else:
            # Full attention (no windowing)
            window_index_list.extend(list(range(offset, offset + num_blocks)))
            cu_window_seqlens_list.append(cu_window_seqlens_list[-1] + num_patches)

        offset += num_blocks

    window_index = np.array(window_index_list, dtype=np.int64)
    cu_window_seqlens = np.unique(np.array(cu_window_seqlens_list, dtype=np.int64))

    # --- rotary_pos_ids ---
    # Mirrors VisionRotaryEmbedding computation
    pos_ids_list = []
    for i in range(len(grid_thw)):
        ti, hi, wi = int(grid_thw[i, 0]), int(grid_thw[i, 1]), int(grid_thw[i, 2])
        h_indices = np.repeat(np.arange(hi), wi)
        w_indices = np.tile(np.arange(wi), hi)
        hw_ids = np.stack([h_indices, w_indices], axis=-1)  # (hi*wi, 2)
        # Repeat for each temporal frame
        frame_ids = np.tile(hw_ids, (ti, 1))  # (ti*hi*wi, 2)
        pos_ids_list.append(frame_ids)

    rotary_pos_ids_full = np.concatenate(pos_ids_list, axis=0).astype(np.int64)

    # Reorder by window_index (at merge-block level)
    total_blocks = len(window_index)
    rotary_pos_ids_blocked = rotary_pos_ids_full.reshape(total_blocks, spatial_merge_unit, 2)
    rotary_pos_ids_reordered = rotary_pos_ids_blocked[window_index]
    rotary_pos_ids = rotary_pos_ids_reordered.reshape(-1, 2)

    return cu_seqlens, cu_window_seqlens, rotary_pos_ids


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen2.5-VL generation with onnxruntime-genai.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Pre-built model directory. Skip export if provided.",
    )
    parser.add_argument(
        "--save-to",
        metavar="DIR",
        default=None,
        help="Export the model to DIR and exit (no inference).",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to an image file for multimodal generation.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Text prompt. Defaults depend on whether --image is provided.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="Maximum tokens to generate (default: %(default)s).",
    )
    args = parser.parse_args()

    if args.save_to:
        build_and_export(args.model_id, args.save_to)
        return

    if args.model_dir:
        model_dir = args.model_dir
    else:
        model_dir = os.path.join("output", "qwen25_vl")
        if not os.path.isfile(os.path.join(model_dir, "genai_config.json")):
            build_and_export(args.model_id, model_dir)

    if args.image:
        prompt = args.prompt or "Describe this image in detail."
        generate_with_image(model_dir, prompt, args.image, args.max_new_tokens)
    else:
        prompt = args.prompt or DEFAULT_PROMPT
        generate_text(model_dir, prompt, args.max_new_tokens)


if __name__ == "__main__":
    main()
