#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-ForcedAligner — speech-text alignment with ONNX models.

Builds three ONNX models (audio encoder, embedding, decoder) and
runs forced alignment to produce per-token timestamps.

The ForcedAligner uses the same architecture as Qwen3-ASR but with a
classification head (``classify_num=5000``) instead of a language model
head. The classifier output is interpreted as alignment probabilities.

Prerequisites::

    pip install onnx-genai-models[transformers] torchaudio

Usage::

    # Align mic recording with known text
    python examples/qwen3_forced_aligner.py --text "Hello, how are you?"

    # Align an audio file
    python examples/qwen3_forced_aligner.py \\
        --audio speech.wav --text "The quick brown fox."

    # Save ONNX models to disk
    python examples/qwen3_forced_aligner.py --save-to output/aligner/
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import transformers

from onnx_genai_models import build
from onnx_genai_models._testing.ort_inference import OnnxModelSession

# Reuse audio helpers from the ASR example
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qwen3_asr import (
    ASSISTANT_ID,
    AUDIO_END_TOKEN_ID,
    AUDIO_START_TOKEN_ID,
    AUDIO_TOKEN_ID,
    IM_END,
    IM_START,
    NEWLINE_ID,
    SAMPLE_RATE,
    SYSTEM_ID,
    USER_ID,
    compute_mel_spectrogram,
    load_audio_file,
    record_until_enter,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
MAX_NEW_TOKENS = 512


# ---------------------------------------------------------------------------
# Alignment inference
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.mmm."""
    minutes = int(seconds) // 60
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:06.3f}"


def run_alignment(
    sessions: dict[str, OnnxModelSession],
    tokenizer,
    audio: np.ndarray,
    text: str,
    config,
) -> list[dict]:
    """Run forced alignment: audio + text → timestamped tokens.

    Returns a list of dicts with 'token', 'class_idx', 'timestamp' keys.
    """
    batch_size = 1

    # Step 1: Compute mel spectrogram
    mel = compute_mel_spectrogram(audio)

    # Step 2: Run audio encoder
    audio_out = sessions["audio_encoder"].run({"input_features": mel})
    audio_features = audio_out["audio_features"]
    num_audio_tokens = audio_features.shape[1]
    audio_features_2d = audio_features.reshape(-1, audio_features.shape[-1])

    # Step 3: Build chat-template prompt with audio + reference text
    # Format: <|im_start|>system\n<|im_end|>\n
    #         <|im_start|>user\n<|audio_start|><|audio_pad|>*N
    #         <|audio_end|>{text}<|im_end|>\n<|im_start|>assistant\n
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = (
        [
            IM_START,
            SYSTEM_ID,
            NEWLINE_ID,
            IM_END,
            NEWLINE_ID,
            IM_START,
            USER_ID,
            NEWLINE_ID,
            AUDIO_START_TOKEN_ID,
        ]
        + [AUDIO_TOKEN_ID] * num_audio_tokens
        + [AUDIO_END_TOKEN_ID]
        + text_ids
        + [IM_END, NEWLINE_ID, IM_START, ASSISTANT_ID, NEWLINE_ID]
    )
    input_ids = np.array([prompt_ids], dtype=np.int64)

    # Step 4: Run embedding model
    embed_out = sessions["embedding"].run(
        {"input_ids": input_ids, "audio_features": audio_features_2d}
    )
    inputs_embeds = embed_out["inputs_embeds"]

    # Step 5: Run decoder (single forward pass)
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    past_kv = {}
    for i in range(num_layers):
        past_kv[f"past_key_values.{i}.key"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )
        past_kv[f"past_key_values.{i}.value"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )

    seq_len = inputs_embeds.shape[1]
    pos = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
    position_ids = np.stack([pos, pos, pos])  # MRoPE: (3, 1, seq_len)

    out = sessions["decoder"].run(
        {
            "inputs_embeds": inputs_embeds,
            "attention_mask": np.ones((batch_size, seq_len), dtype=np.int64),
            "position_ids": position_ids,
            **past_kv,
        }
    )

    # Step 6: Interpret classifier output as timestamps
    logits = out["logits"]  # (1, seq_len, classify_num)

    # Text tokens start after: system + user + audio_start + audio_pad*N
    # + audio_end in the prompt_ids
    text_start = (
        5  # im_start system \n im_end \n
        + 3  # im_start user \n
        + 1  # audio_start
        + num_audio_tokens  # audio_pad * N
        + 1  # audio_end
    )
    text_logits = logits[0, text_start : text_start + len(text_ids)]

    # Convert class index to timestamp using classify_segment_time
    # The class index maps linearly to time in the audio
    classify_segment_time_ms = 8000.0  # 8s per classify_num classes
    segments = []
    for i, token_id in enumerate(text_ids):
        class_idx = int(np.argmax(text_logits[i]))
        timestamp = (class_idx * classify_segment_time_ms) / 1000.0
        segments.append(
            {
                "token": tokenizer.decode([token_id]),
                "class_idx": class_idx,
                "timestamp": timestamp,
            }
        )

    return segments


def print_alignment(segments: list[dict]) -> None:
    """Pretty-print alignment results."""
    print("\n┌─────────────────┬───────────┬────────────────────┐")
    print("│  Timestamp      │  Class    │  Token             │")
    print("├─────────────────┼───────────┼────────────────────┤")
    for seg in segments:
        ts = format_timestamp(seg["timestamp"])
        cls = str(seg["class_idx"])
        tok = seg["token"]
        print(f"│  {ts:<14} │  {cls:<8} │  {tok:<17} │")
    print("└─────────────────┴───────────┴────────────────────┘")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-ForcedAligner: speech-text alignment with ONNX.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Reference text to align against.",
    )
    parser.add_argument(
        "--audio",
        default=None,
        help="Path to audio file. If omitted, records from mic.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--save-to",
        metavar="DIR",
        default=None,
        help="Save ONNX models to DIR and exit.",
    )
    args = parser.parse_args()

    # Build 3 ONNX models (auto-detected from model_type)
    print(f"Building ONNX models from {args.model!r} ...")
    pkg = build(args.model, dtype="f32", load_weights=not args.save_to)
    config = pkg.config

    if args.save_to:
        pkg.save(args.save_to, check_weights=False)
        print(f"Saved to {args.save_to}")
        return

    print("Creating inference sessions ...")
    sessions = {name: OnnxModelSession(model) for name, model in pkg.items()}

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print("Ready.\n")

    if args.audio:
        audio = load_audio_file(args.audio)
        print(f"Audio: {len(audio) / SAMPLE_RATE:.1f}s")
    else:
        audio = record_until_enter()
        if len(audio) < SAMPLE_RATE * 0.3:
            print("No audio recorded.")
            return

    print(f"Text: {args.text!r}")
    segments = run_alignment(sessions, tokenizer, audio, args.text, config)
    print_alignment(segments)


if __name__ == "__main__":
    main()
