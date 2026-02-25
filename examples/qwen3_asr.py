#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-ASR speech recognition — with real-time microphone input.

Demonstrates speech-to-text using Qwen3-ASR. Supports two modes:

1. **Microphone mode** (default): Records audio from the default mic,
   then transcribes it.
2. **File mode**: Transcribes audio from a local file or URL.

Prerequisites::

    pip install qwen-asr sounddevice soundfile numpy

Usage::

    # Real-time mic recording (press Enter to stop)
    python examples/qwen3_asr.py

    # From an audio file
    python examples/qwen3_asr.py --audio path/to/audio.wav

    # From a URL
    python examples/qwen3_asr.py --audio https://example.com/speech.wav

    # Use a different model size
    python examples/qwen3_asr.py --model Qwen/Qwen3-ASR-1.7B

    # Force a specific language
    python examples/qwen3_asr.py --language English

    # Continuous mic recording (transcribe multiple utterances)
    python examples/qwen3_asr.py --continuous
"""

from __future__ import annotations

import argparse
import sys
import threading

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-ASR-0.6B"
SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 30


# ---------------------------------------------------------------------------
# Microphone recording
# ---------------------------------------------------------------------------


def record_until_enter(
    sample_rate: int = SAMPLE_RATE,
    max_seconds: int = MAX_RECORD_SECONDS,
) -> np.ndarray:
    """Record audio from the default mic until the user presses Enter.

    Returns a 1-D float32 numpy array of audio samples at ``sample_rate`` Hz.
    """
    import sounddevice as sd

    chunks: list[np.ndarray] = []
    stop_event = threading.Event()

    def callback(indata, frames, time, status):
        if status:
            print(f"  [mic] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=int(sample_rate * 0.1),  # 100ms blocks
    )

    print("🎤 Recording... Press Enter to stop.")
    stream.start()

    # Wait for Enter in a separate thread so we can enforce max duration
    input_thread = threading.Thread(target=lambda: (input(), stop_event.set()))
    input_thread.daemon = True
    input_thread.start()
    input_thread.join(timeout=max_seconds)
    stop_event.set()

    stream.stop()
    stream.close()

    if not chunks:
        return np.array([], dtype=np.float32)

    audio = np.concatenate(chunks, axis=0).flatten()
    duration = len(audio) / sample_rate
    print(f"  Recorded {duration:.1f}s of audio.")
    return audio


# ---------------------------------------------------------------------------
# ASR inference
# ---------------------------------------------------------------------------


def transcribe(model, audio_input, language: str | None = None) -> str:
    """Transcribe audio using Qwen3-ASR.

    Args:
        model: Loaded Qwen3ASRModel instance.
        audio_input: File path, URL, or (np.ndarray, sample_rate) tuple.
        language: Force a specific language, or None for auto-detection.

    Returns:
        Transcribed text.
    """
    results = model.transcribe(
        audio=audio_input,
        language=language,
    )
    return results[0].text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-ASR speech recognition with microphone support.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help="HuggingFace model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--audio",
        default=None,
        help="Path or URL to an audio file. If omitted, records from mic.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force language (e.g. 'English', 'Chinese'). Auto-detects if omitted.",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Continuously record and transcribe (loop until Ctrl+C).",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device to load the model on (default: %(default)s).",
    )
    args = parser.parse_args()

    # Load model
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

    print(f"Loading {args.model} ...")
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
    )
    print("Model loaded.\n")

    if args.audio:
        # File/URL mode
        print(f"Transcribing: {args.audio}")
        text = transcribe(model, args.audio, language=args.language)
        print(f"\n📝 Result: {text}")
    elif args.continuous:
        # Continuous mic recording
        print("=== Continuous ASR Mode (Ctrl+C to exit) ===\n")
        try:
            while True:
                audio = record_until_enter()
                if len(audio) < SAMPLE_RATE * 0.5:
                    print("  (too short, skipping)\n")
                    continue
                text = transcribe(
                    model,
                    (audio, SAMPLE_RATE),
                    language=args.language,
                )
                print(f"📝 {text}\n")
        except KeyboardInterrupt:
            print("\nDone.")
    else:
        # Single mic recording
        audio = record_until_enter()
        if len(audio) < SAMPLE_RATE * 0.3:
            print("No audio recorded.")
            return
        text = transcribe(
            model,
            (audio, SAMPLE_RATE),
            language=args.language,
        )
        print(f"\n📝 Result: {text}")


if __name__ == "__main__":
    main()
