#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-ForcedAligner — speech-text alignment with timestamps.

Aligns audio to text, producing per-word or per-character timestamps.
Supports real-time microphone input or audio files.

Prerequisites::

    pip install qwen-asr sounddevice soundfile numpy

Usage::

    # Align mic recording with known text
    python examples/qwen3_forced_aligner.py --text "Hello, how are you?"

    # Align an audio file
    python examples/qwen3_forced_aligner.py \\
        --audio path/to/audio.wav \\
        --text "The quick brown fox jumps."

    # Continuous mode: record and align repeatedly
    python examples/qwen3_forced_aligner.py --continuous \\
        --text "This is a test sentence."
"""

from __future__ import annotations

import argparse
import json
import sys
import threading

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-ASR-0.6B"
ALIGNER_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 60


# ---------------------------------------------------------------------------
# Microphone recording (shared with ASR example)
# ---------------------------------------------------------------------------


def record_until_enter(
    sample_rate: int = SAMPLE_RATE,
    max_seconds: int = MAX_RECORD_SECONDS,
) -> np.ndarray:
    """Record audio from the default mic until Enter is pressed."""
    import sounddevice as sd

    chunks: list[np.ndarray] = []

    def callback(indata, frames, time, status):
        if status:
            print(f"  [mic] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=int(sample_rate * 0.1),
    )

    print("🎤 Recording... Press Enter to stop.")
    stream.start()

    input_thread = threading.Thread(target=input)
    input_thread.daemon = True
    input_thread.start()
    input_thread.join(timeout=max_seconds)

    stream.stop()
    stream.close()

    if not chunks:
        return np.array([], dtype=np.float32)

    audio = np.concatenate(chunks, axis=0).flatten()
    duration = len(audio) / sample_rate
    print(f"  Recorded {duration:.1f}s of audio.")
    return audio


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.mmm."""
    minutes = int(seconds) // 60
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:06.3f}"


def print_alignment(segments: list) -> None:
    """Pretty-print alignment segments with timestamps."""
    print("\n┌─────────────────┬─────────────────┬────────────────────┐")
    print("│  Start          │  End            │  Text              │")
    print("├─────────────────┼─────────────────┼────────────────────┤")
    for seg in segments:
        start = format_timestamp(seg.get("start", 0))
        end = format_timestamp(seg.get("end", 0))
        text = seg.get("text", "")
        print(f"│  {start:<14} │  {end:<14} │  {text:<17} │")
    print("└─────────────────┴─────────────────┴────────────────────┘")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-ForcedAligner: speech-text alignment with timestamps.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Reference text to align against.",
    )
    parser.add_argument(
        "--audio",
        default=None,
        help="Path or URL to audio file. If omitted, records from mic.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="ASR model for recognition (default: %(default)s).",
    )
    parser.add_argument(
        "--aligner",
        default=ALIGNER_ID,
        help="ForcedAligner model (default: %(default)s).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force language (e.g. 'English', 'Chinese').",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Continuously record and align.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device (default: %(default)s).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output alignment as JSON.",
    )
    args = parser.parse_args()

    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError:
        print(
            "Error: qwen-asr package not found.\n"
            "Install it with: pip install qwen-asr",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load ASR model with ForcedAligner
    print(f"Loading {args.model} + {args.aligner} ...")
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
    )
    print("Models loaded.\n")

    def do_align(audio_input):
        results = model.transcribe(
            audio=audio_input,
            language=args.language,
            forced_aligner=args.aligner,
            forced_aligner_kwargs={
                "device_map": args.device,
                "dtype": torch.bfloat16,
            },
            text=args.text,
        )
        return results[0]

    if args.audio:
        print(f"Aligning: {args.audio}")
        print(f"Text: {args.text!r}")
        result = do_align(args.audio)

        if args.json:
            print(json.dumps(result.timestamps, indent=2, ensure_ascii=False))
        else:
            print_alignment(result.timestamps)
    elif args.continuous:
        print("=== Continuous Alignment Mode (Ctrl+C to exit) ===")
        print(f"Text: {args.text!r}\n")
        try:
            while True:
                audio = record_until_enter()
                if len(audio) < SAMPLE_RATE * 0.5:
                    print("  (too short, skipping)\n")
                    continue
                result = do_align((audio, SAMPLE_RATE))
                if args.json:
                    print(json.dumps(result.timestamps, indent=2, ensure_ascii=False))
                else:
                    print_alignment(result.timestamps)
                print()
        except KeyboardInterrupt:
            print("\nDone.")
    else:
        audio = record_until_enter()
        if len(audio) < SAMPLE_RATE * 0.3:
            print("No audio recorded.")
            return
        print(f"Text: {args.text!r}")
        result = do_align((audio, SAMPLE_RATE))
        if args.json:
            print(json.dumps(result.timestamps, indent=2, ensure_ascii=False))
        else:
            print_alignment(result.timestamps)


if __name__ == "__main__":
    main()
