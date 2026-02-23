#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Multimodal generation example — image captioning with Gemma 3.

Demonstrates a HuggingFace-pipeline-style API for generating text from an
image using an ONNX multimodal model.  Text is streamed to stdout as each
token is decoded — just like a chat interface.

Downloads a cat image, builds (or loads) a Gemma-3-4B ONNX model, and
generates a description with streaming output.

Usage::

    python examples/multimodal_generation.py

    # With a custom image URL:
    python examples/multimodal_generation.py --image "https://example.com/photo.jpg"

    # With a local image file:
    python examples/multimodal_generation.py --image ./my_photo.jpg
"""

from __future__ import annotations

import argparse
import pathlib
import urllib.request
from io import BytesIO

import numpy as np
import onnx_ir as ir
import transformers
from PIL import Image

from onnx_genai_models import ArchitectureConfig, apply_weights, build_from_module
from onnx_genai_models._exporter import _download_weights
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel
from onnx_genai_models.tasks import VisionLanguageTask

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "google/gemma-3-4b-pt"
DEFAULT_IMAGE_URL = (
    "https://huggingface.co/datasets/huggingface/documentation-images"
    "/resolve/main/pipeline-cat-chonk.jpeg"
)
DEFAULT_PROMPT = "What is shown in this image?"
MAX_NEW_TOKENS = 64


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class MultimodalPipeline:
    """HuggingFace-pipeline-style interface for ONNX multimodal generation.

    Example::

        pipe = MultimodalPipeline("google/gemma-3-4b-pt")
        result = pipe(
            "https://example.com/cat.jpg",
            text="What is shown in this image?",
        )
        print(result)
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens

        print(f"Loading model {model_id!r} ...")
        (
            self._session,
            self._config,
            self._tokenizer,
            self._image_processor,
        ) = _load_model(model_id)
        print("Model loaded.")

    def __call__(
        self,
        image: str,
        *,
        text: str = DEFAULT_PROMPT,
        max_new_tokens: int | None = None,
    ) -> str:
        """Generate text for an image + text prompt.

        Tokens are printed to stdout as soon as they are decoded, giving a
        streaming feel.

        Args:
            image: URL or local file path to an image.
            text: Text prompt.  Use ``<start_of_image>`` to control where the
                image tokens are inserted; if absent the image is prepended.
            max_new_tokens: Override the default generation length.

        Returns:
            The full generated text (prompt excluded).
        """
        max_new_tokens = max_new_tokens or self.max_new_tokens

        # 1. Load and preprocess image
        pixel_values = _load_image(image, self._image_processor)

        # 2. Tokenize text and insert image placeholder tokens
        input_ids = _prepare_input_ids(
            text,
            self._tokenizer,
            self._config,
        )

        # 3. Stream-generate: decode and print each token as it arrives
        generated_text = ""
        prev_text = ""
        for token_id in _generate_tokens(
            self._session,
            self._config,
            input_ids,
            pixel_values,
            max_new_tokens=max_new_tokens,
            eos_token_id=self._tokenizer.eos_token_id,
        ):
            generated_text = self._tokenizer.decode(token_id, skip_special_tokens=True)
            # Print only the new characters since the last decode
            new_chars = generated_text[len(prev_text) :]
            if new_chars:
                print(new_chars, end="", flush=True)
            prev_text = generated_text

        print()  # Final newline
        return generated_text


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _build_onnx_model(model_id: str):
    """Build the ONNX multimodal model and apply weights.

    Returns:
        Tuple of (onnx_model, config).
    """
    # Config
    hf_config = transformers.AutoConfig.from_pretrained(model_id)
    text_config = hf_config.text_config
    config = ArchitectureConfig.from_transformers(text_config)
    vc = hf_config.vision_config
    config.vision_hidden_size = vc.hidden_size
    config.vision_intermediate_size = vc.intermediate_size
    config.vision_num_hidden_layers = vc.num_hidden_layers
    config.vision_num_attention_heads = vc.num_attention_heads
    config.vision_image_size = vc.image_size
    config.vision_patch_size = vc.patch_size
    config.vision_norm_eps = getattr(vc, "layer_norm_eps", 1e-6)
    config.mm_tokens_per_image = getattr(hf_config, "mm_tokens_per_image", None)
    config.image_token_id = getattr(hf_config, "image_token_id", None)

    # Build ONNX model
    module = Gemma3MultiModalModel(config)
    pkg = build_from_module(module, config, task=VisionLanguageTask())
    onnx_model = pkg["model"]
    onnx_model.graph.name = model_id

    # Apply weights
    state_dict = _download_weights(model_id)
    state_dict = module.preprocess_weights(state_dict)
    apply_weights(onnx_model, state_dict)
    del state_dict  # free memory

    return onnx_model, config


def _load_model(model_id: str):
    """Build the ONNX multimodal model and return session + helpers."""
    onnx_model, config = _build_onnx_model(model_id)
    session = OnnxModelSession(onnx_model)
    del onnx_model

    # Tokenizer and image processor
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    image_processor = transformers.AutoProcessor.from_pretrained(model_id).image_processor

    return session, config, tokenizer, image_processor


# ---------------------------------------------------------------------------
# Image loading and preprocessing
# ---------------------------------------------------------------------------


def _load_image(source: str, image_processor) -> np.ndarray:
    """Load an image from a URL or file path, preprocess for the model.

    Returns:
        pixel_values as ``[1, 3, H, W]`` float32 numpy array.
    """
    if source.startswith(("http://", "https://")):
        print(f"Downloading image from {source} …")
        with urllib.request.urlopen(source) as resp:
            data = resp.read()
        img = Image.open(BytesIO(data)).convert("RGB")
    else:
        img = Image.open(source).convert("RGB")

    # Use the HF image processor to resize/normalize
    processed = image_processor(images=img, return_tensors="pt")
    pixel_values = processed["pixel_values"].numpy().astype(np.float32)
    return pixel_values


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------


def _prepare_input_ids(
    text: str,
    tokenizer,
    config,
) -> np.ndarray:
    """Tokenize text and insert image placeholder tokens.

    If the text contains ``<start_of_image>``, image tokens are placed right
    after that marker.  Otherwise, image tokens are prepended after BOS.

    Returns:
        ``[1, seq_len]`` int64 numpy array.
    """
    image_token_id = config.image_token_id
    mm_tokens = config.mm_tokens_per_image or 256

    # Tokenize
    tokens = tokenizer(text, return_tensors="np", add_special_tokens=True)
    ids = tokens["input_ids"].astype(np.int64)  # [1, seq_len]

    # Build the image placeholder block
    img_block = np.full((1, mm_tokens), image_token_id, dtype=np.int64)

    # Find <start_of_image> token (BOI)
    boi_token_id = tokenizer.convert_tokens_to_ids("<start_of_image>")
    boi_positions = np.where(ids[0] == boi_token_id)[0]

    if len(boi_positions) > 0:
        # Insert image tokens right after <start_of_image>
        pos = boi_positions[0] + 1
        ids = np.concatenate([ids[:, :pos], img_block, ids[:, pos:]], axis=1)
    else:
        # No explicit marker — insert after BOS
        ids = np.concatenate([ids[:, :1], img_block, ids[:, 1:]], axis=1)

    return ids


# ---------------------------------------------------------------------------
# Generation loop
# ---------------------------------------------------------------------------


def _generate_tokens(
    session,
    config,
    input_ids: np.ndarray,
    pixel_values: np.ndarray,
    max_new_tokens: int = 64,
    eos_token_id: int | None = None,
):
    """Yield generated token IDs one at a time (streaming).

    The first (prefill) step includes ``pixel_values``.  Subsequent decode
    steps pass zero-valued pixel_values since the vision features are already
    in the KV cache via the text embeddings.

    Yields:
        A growing ``list[int]`` of all generated token IDs so far.  The
        caller can incrementally decode to produce streaming text.
    """
    batch_size = 1
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    # Empty KV cache
    past_kv: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        past_kv[f"past_key_values.{i}.key"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )
        past_kv[f"past_key_values.{i}.value"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )

    cur_input_ids = input_ids
    past_seq_len = 0
    zero_pixels = np.zeros_like(pixel_values)
    generated_ids: list[int] = []

    for step in range(max_new_tokens):
        cur_seq_len = cur_input_ids.shape[1]
        total_seq_len = past_seq_len + cur_seq_len

        feeds: dict[str, np.ndarray] = {
            "input_ids": cur_input_ids,
            "attention_mask": np.ones((batch_size, total_seq_len), dtype=np.int64),
            "position_ids": np.arange(past_seq_len, total_seq_len, dtype=np.int64)[
                np.newaxis, :
            ],
            "pixel_values": pixel_values if step == 0 else zero_pixels,
            **past_kv,
        }

        outputs = session.run(feeds)

        # Greedy: pick the highest-probability token
        logits = outputs["logits"]
        next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        token_id = int(next_token[0, 0])
        generated_ids.append(token_id)

        # Yield the growing list so the caller can decode incrementally
        yield generated_ids

        if eos_token_id is not None and token_id == eos_token_id:
            break

        # Update KV cache
        for i in range(num_layers):
            past_kv[f"past_key_values.{i}.key"] = outputs[f"present.{i}.key"]
            past_kv[f"past_key_values.{i}.value"] = outputs[f"present.{i}.value"]

        cur_input_ids = next_token.astype(np.int64)
        past_seq_len = total_seq_len


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate a text description of an image using an ONNX multimodal model.",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE_URL,
        help="URL or local path to an image (default: HuggingFace cat image).",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_PROMPT,
        help="Text prompt (default: %(default)r).",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="Maximum tokens to generate (default: %(default)s).",
    )
    parser.add_argument(
        "--dump-model",
        metavar="PATH",
        default=None,
        help="Save the ONNX model to PATH and exit (no inference). "
        "External data is saved alongside as <name>.onnx.data.",
    )
    args = parser.parse_args()

    if args.dump_model:
        print(f"Building model {args.model!r} ...")
        onnx_model, _ = _build_onnx_model(args.model)
        data_path = pathlib.Path(args.dump_model).stem + ".onnx.data"
        print(f"Saving to {args.dump_model} (external data: {data_path}) ...")
        ir.save(onnx_model, args.dump_model, external_data=data_path)
        print("Done.")
        return

    # Pipeline-style usage
    pipe = MultimodalPipeline(args.model, max_new_tokens=args.max_new_tokens)

    print()
    print("=" * 60)
    print(f"Prompt: {args.text}")
    print("=" * 60)
    pipe(args.image, text=args.text)
    print("=" * 60)


if __name__ == "__main__":
    main()
