#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS interactive text-to-speech with ONNX models.

Builds the Qwen3-TTS talker as an ONNX model and runs autoregressive
generation to produce audio code tokens. The talker is a causal LM
that generates discrete audio codes from text tokens.

The full TTS pipeline is:
    text → tokenizer → talker (ONNX) → audio codes → codec decoder → waveform

This example handles the talker (ONNX model) and tokenizer steps.
Audio playback requires the Qwen3-TTS-Tokenizer-12Hz codec model for
decoding audio codes to waveforms.

Prerequisites::

    pip install onnx-genai-models[transformers] sounddevice

Usage::

    # Interactive mode: type text, generate audio codes
    python examples/qwen3_tts.py

    # Use a specific model
    python examples/qwen3_tts.py --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice

    # Save the ONNX model
    python examples/qwen3_tts.py --save-to output/qwen3-tts/

    # With codec for audio playback (when available)
    python examples/qwen3_tts.py --codec Qwen/Qwen3-TTS-Tokenizer-12Hz
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import transformers

from onnx_genai_models import build
from onnx_genai_models._testing.ort_inference import OnnxModelSession

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MAX_NEW_TOKENS = 2048
AUDIO_CODE_OFFSET = 151936  # Audio codes start after text vocab


# ---------------------------------------------------------------------------
# Audio playback
# ---------------------------------------------------------------------------


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Play audio through the default output device."""
    import sounddevice as sd

    sd.play(audio, samplerate=sample_rate)
    sd.wait()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_codes(
    session: OnnxModelSession,
    tokenizer,
    text: str,
    config,
    *,
    speaker: str = "Vivian",
    language: str = "Auto",
    instruct: str = "",
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[list[int], list[int]]:
    """Generate audio code tokens from text using the talker model.

    The talker model generates discrete audio codes autoregressively.
    These codes can be decoded to waveform using a codec model.

    Returns:
        (all_generated_ids, audio_code_ids) where audio_code_ids are
        the raw audio codes (with vocab offset subtracted).
    """
    batch_size = 1
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    # Format prompt with speaker/language tags
    # Qwen3-TTS uses a chat-like format with special tokens
    prompt = f"<|speaker|>{speaker}<|language|>{language}"
    if instruct:
        prompt += f"<|instruct|>{instruct}"
    prompt += f"<|text|>{text}<|audio|>"

    tokens = tokenizer(prompt, return_tensors="np")
    input_ids = tokens["input_ids"].astype(np.int64)
    cur_input_ids = input_ids

    # Initialize empty KV cache
    past_kv: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        past_kv[f"past_key_values.{i}.key"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )
        past_kv[f"past_key_values.{i}.value"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )

    past_seq_len = 0
    generated_ids: list[int] = []
    eos_token_id = tokenizer.eos_token_id

    for step in range(max_new_tokens):
        cur_seq_len = cur_input_ids.shape[1]
        total_seq_len = past_seq_len + cur_seq_len

        # Standard 2D position_ids (CausalLM task)
        pos = np.arange(
            past_seq_len, total_seq_len, dtype=np.int64
        )[np.newaxis, :]

        feeds = {
            "input_ids": cur_input_ids,
            "attention_mask": np.ones(
                (batch_size, total_seq_len), dtype=np.int64
            ),
            "position_ids": pos,
            **past_kv,
        }

        outputs = session.run(feeds)

        logits = outputs["logits"]
        next_token = int(np.argmax(logits[:, -1, :], axis=-1))
        generated_ids.append(next_token)

        if next_token == eos_token_id:
            break

        # Progress indicator
        if step % 50 == 0:
            print(f"  Generated {step} tokens...", end="\r", flush=True)

        # Update KV cache
        for i in range(num_layers):
            past_kv[f"past_key_values.{i}.key"] = outputs[f"present.{i}.key"]
            past_kv[f"past_key_values.{i}.value"] = outputs[
                f"present.{i}.value"
            ]

        cur_input_ids = np.array([[next_token]], dtype=np.int64)
        past_seq_len = total_seq_len

    # Extract audio codes (tokens above AUDIO_CODE_OFFSET are audio codes)
    audio_codes = [
        t - AUDIO_CODE_OFFSET
        for t in generated_ids
        if t >= AUDIO_CODE_OFFSET
    ]

    print(
        f"  Generated {len(generated_ids)} tokens "
        f"({len(audio_codes)} audio codes).    "
    )
    return generated_ids, audio_codes


def decode_codes_to_audio(
    codec_model, audio_codes: list[int]
) -> tuple[np.ndarray, int]:
    """Decode audio codes to waveform using the codec model.

    Args:
        codec_model: Loaded codec model with a decode() method.
        audio_codes: List of audio code indices.

    Returns:
        (waveform, sample_rate)
    """
    import torch

    codes = torch.tensor([audio_codes], dtype=torch.long)
    with torch.no_grad():
        waveform = codec_model.decode(codes)
    return waveform.squeeze().numpy(), codec_model.sample_rate


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------


BANNER = """\
╔═══════════════════════════════════════════════════╗
║           🔊 Qwen3-TTS Interactive CLI            ║
╠═══════════════════════════════════════════════════╣
║  Type text and press Enter to generate speech.    ║
║  Commands:                                        ║
║    /speaker <name>  — change speaker              ║
║    /language <lang> — change language              ║
║    /instruct <text> — set voice instruction        ║
║    /quit            — exit                         ║
╚═══════════════════════════════════════════════════╝"""


def interactive_loop(
    session: OnnxModelSession,
    tokenizer,
    config,
    *,
    speaker: str,
    language: str,
    instruct: str,
    save_dir: str | None,
    codec_model=None,
):
    """Run the interactive TTS loop."""
    print(BANNER)
    print(f"  Speaker: {speaker} | Language: {language}")
    if instruct:
        print(f"  Instruct: {instruct}")
    has_codec = codec_model is not None
    if not has_codec:
        print("  ⚠ No codec model — audio codes will be printed, not played.")
        print(
            "    Pass --codec Qwen/Qwen3-TTS-Tokenizer-12Hz for playback."
        )
    print()

    utterance_count = 0

    while True:
        try:
            text = input("💬 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not text:
            continue

        # Handle commands
        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd == "/quit":
                print("Goodbye! 👋")
                break
            elif cmd == "/speaker" and len(parts) > 1:
                speaker = parts[1]
                print(f"  Speaker set to: {speaker}")
            elif cmd == "/language" and len(parts) > 1:
                language = parts[1]
                print(f"  Language set to: {language}")
            elif cmd == "/instruct" and len(parts) > 1:
                instruct = parts[1]
                print(f"  Instruct set to: {instruct}")
            else:
                print("  Unknown command. Type /quit to exit.")
            continue

        # Generate audio codes
        print("  🔄 Generating...", flush=True)
        try:
            all_ids, audio_codes = generate_codes(
                session,
                tokenizer,
                text,
                config,
                speaker=speaker,
                language=language,
                instruct=instruct,
            )
        except Exception as e:
            print(f"  ❌ Error: {e}")
            continue

        if not audio_codes:
            print("  ⚠ No audio codes generated.")
            continue

        if has_codec:
            # Decode to audio and play
            audio, sr = decode_codes_to_audio(codec_model, audio_codes)
            duration = len(audio) / sr
            print(f"  ✅ Playing {duration:.1f}s of audio...")
            if save_dir:
                import soundfile as sf

                utterance_count += 1
                path = os.path.join(
                    save_dir, f"utterance_{utterance_count:03d}.wav"
                )
                sf.write(path, audio, sr)
                print(f"  📁 Saved to {path}")
            play_audio(audio, sr)
        else:
            # Print audio codes summary
            print(f"  Audio codes ({len(audio_codes)}): ", end="")
            if len(audio_codes) <= 20:
                print(audio_codes)
            else:
                print(
                    f"[{audio_codes[0]}, {audio_codes[1]}, ..., "
                    f"{audio_codes[-2]}, {audio_codes[-1]}]"
                )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS interactive text-to-speech with ONNX.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--speaker",
        default="Vivian",
        help="Speaker name (default: %(default)s).",
    )
    parser.add_argument(
        "--language",
        default="Auto",
        help="Language (default: %(default)s for auto-detection).",
    )
    parser.add_argument(
        "--instruct",
        default="",
        help="Voice instruction (e.g. 'Speak angrily.').",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Save generated audio to directory.",
    )
    parser.add_argument(
        "--save-to",
        metavar="DIR",
        default=None,
        help="Save the ONNX model to DIR and exit.",
    )
    parser.add_argument(
        "--codec",
        default=None,
        help="Codec model ID for audio decoding and playback.",
    )
    args = parser.parse_args()

    # Build the talker ONNX model
    print(f"Building ONNX model from {args.model!r} ...")
    pkg = build(
        args.model,
        dtype="f32",
        load_weights=not args.save_to,
    )
    config = pkg.config

    if args.save_to:
        pkg.save(args.save_to, check_weights=False)
        print(f"Saved to {args.save_to}")
        return

    session = OnnxModelSession(pkg["model"])

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )

    # Optional codec model for audio playback
    codec_model = None
    if args.codec:
        print(f"Loading codec: {args.codec}")
        try:
            from qwen_tts import Qwen3TTSTokenizer

            codec_model = Qwen3TTSTokenizer.from_pretrained(args.codec)
            print("Codec loaded.")
        except ImportError:
            print(
                "  ⚠ qwen-tts not installed. Codec decoding disabled.\n"
                "    Install with: pip install qwen-tts",
                file=sys.stderr,
            )

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    print("Ready.\n")

    interactive_loop(
        session,
        tokenizer,
        config,
        speaker=args.speaker,
        language=args.language,
        instruct=args.instruct,
        save_dir=args.save_dir,
        codec_model=codec_model,
    )


if __name__ == "__main__":
    main()
