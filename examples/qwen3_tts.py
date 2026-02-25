#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS interactive text-to-speech — type text, hear audio.

Interactive CLI that reads text from the user and plays synthesized
speech through the speakers. Each line of input is converted to audio
and played immediately.

Prerequisites::

    pip install qwen-tts sounddevice soundfile numpy

Usage::

    # Interactive mode with default speaker
    python examples/qwen3_tts.py

    # Choose a speaker
    python examples/qwen3_tts.py --speaker Ryan --language English

    # Use a different model
    python examples/qwen3_tts.py --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice

    # With voice instruction
    python examples/qwen3_tts.py --instruct "Speak in a calm, soothing tone."

    # Save output to file instead of playing
    python examples/qwen3_tts.py --save-dir output/

    # Voice clone mode (uses a reference audio clip)
    python examples/qwen3_tts.py --clone --ref-audio ref.wav --ref-text "Hello world."
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_SPEAKER = "Vivian"
DEFAULT_LANGUAGE = "Auto"
OUTPUT_SAMPLE_RATE = 24000


# ---------------------------------------------------------------------------
# Audio playback
# ---------------------------------------------------------------------------


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Play audio through the default output device."""
    import sounddevice as sd

    sd.play(audio, samplerate=sample_rate)
    sd.wait()


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


def synthesize_custom_voice(
    model,
    text: str,
    *,
    language: str,
    speaker: str,
    instruct: str = "",
) -> tuple[np.ndarray, int]:
    """Synthesize speech from text using a custom voice.

    Returns:
        (audio_array, sample_rate)
    """
    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    return wavs[0], sr


def synthesize_voice_clone(
    model,
    text: str,
    *,
    language: str,
    ref_audio: str,
    ref_text: str,
) -> tuple[np.ndarray, int]:
    """Synthesize speech with voice cloning.

    Returns:
        (audio_array, sample_rate)
    """
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
    )
    return wavs[0], sr


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------


BANNER = """\
╔═══════════════════════════════════════════════════╗
║           🔊 Qwen3-TTS Interactive CLI            ║
╠═══════════════════════════════════════════════════╣
║  Type text and press Enter to hear it spoken.     ║
║  Commands:                                        ║
║    /speaker <name>  — change speaker              ║
║    /language <lang> — change language              ║
║    /instruct <text> — set voice instruction        ║
║    /speakers        — list available speakers      ║
║    /quit            — exit                         ║
╚═══════════════════════════════════════════════════╝"""


def interactive_loop(
    model,
    *,
    speaker: str,
    language: str,
    instruct: str,
    save_dir: str | None,
    clone_mode: bool,
    ref_audio: str | None,
    ref_text: str | None,
):
    """Run the interactive TTS loop."""
    import soundfile as sf

    print(BANNER)
    print(f"  Speaker: {speaker} | Language: {language}")
    if instruct:
        print(f"  Instruct: {instruct}")
    if clone_mode:
        print(f"  Clone mode: ref_audio={ref_audio}")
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
            elif cmd == "/speakers":
                try:
                    speakers = model.get_supported_speakers()
                    print(f"  Available speakers: {', '.join(speakers)}")
                except AttributeError:
                    print("  (speaker list not available for this model)")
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

        # Synthesize
        print("  🔄 Synthesizing...", end="", flush=True)
        try:
            if clone_mode and ref_audio:
                audio, sr = synthesize_voice_clone(
                    model,
                    text,
                    language=language,
                    ref_audio=ref_audio,
                    ref_text=ref_text or "",
                )
            else:
                audio, sr = synthesize_custom_voice(
                    model,
                    text,
                    language=language,
                    speaker=speaker,
                    instruct=instruct,
                )
        except Exception as e:
            print(f"\r  ❌ Error: {e}")
            continue

        duration = len(audio) / sr
        print(f"\r  ✅ Generated {duration:.1f}s of audio.    ")

        if save_dir:
            utterance_count += 1
            filename = os.path.join(save_dir, f"utterance_{utterance_count:03d}.wav")
            sf.write(filename, audio, sr)
            print(f"  📁 Saved to {filename}")
        else:
            play_audio(audio, sr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS interactive text-to-speech.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--speaker",
        default=DEFAULT_SPEAKER,
        help="Speaker name (default: %(default)s).",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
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
        help="Save audio to directory instead of playing.",
    )
    parser.add_argument(
        "--clone",
        action="store_true",
        help="Use voice clone mode (requires --ref-audio).",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="Reference audio for voice cloning.",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Transcript of the reference audio.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device (default: %(default)s).",
    )
    args = parser.parse_args()

    if args.clone and not args.ref_audio:
        parser.error("--clone requires --ref-audio")

    # Determine model variant
    clone_model = "Base" in args.model

    try:
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError:
        print(
            "Error: qwen-tts package not found.\n"
            "Install it with: pip install qwen-tts",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    print(f"Loading {args.model} ...")
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=args.device,
        dtype=torch.bfloat16,
    )
    print("Model loaded.\n")

    interactive_loop(
        model,
        speaker=args.speaker,
        language=args.language,
        instruct=args.instruct,
        save_dir=args.save_dir,
        clone_mode=args.clone or clone_model,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
    )


if __name__ == "__main__":
    main()
