#!/usr/bin/env python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS full multi-head text-to-speech with 4 ONNX models.

Builds four ONNX models (embedding, talker, code predictor, speaker encoder)
and runs the full multi-head TTS pipeline:

    text → embedding → talker (code group 0) → code predictor (groups 1-15)
    → 16-group audio codes → codec decoder → waveform

Architecture:
    1. **Embedding**: text_ids → text_embeds, codec_ids → codec_embeds
    2. **Talker**: inputs_embeds → logits (first code group) + last_hidden_state
    3. **Code Predictor**: talker_hidden + codec_ids → logits (code groups 1-15)
    4. **Speaker Encoder**: mel spectrogram → speaker embedding (voice cloning)

Prerequisites::

    pip install onnx-genai-models[transformers] sounddevice

Usage::

    # Interactive mode: type text, generate audio codes
    python examples/qwen3_tts.py

    # Use a specific model
    python examples/qwen3_tts.py --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

    # Save the ONNX models
    python examples/qwen3_tts.py --save-to output/qwen3-tts/

    # With codec for audio playback (when available)
    python examples/qwen3_tts.py --codec Qwen/Qwen3-TTS-Tokenizer-12Hz
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import transformers

from onnx_genai_models import build
from onnx_genai_models._testing.ort_inference import OnnxModelSession

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MAX_AUDIO_FRAMES = 2000

# Codec special tokens (talker_config, not text vocab)
CODEC_BOS_ID = 2149  # Start of codec sequence
CODEC_EOS_ID = 2150  # End of codec sequence
CODEC_PAD_ID = 2148  # Padding token
CODEC_VOCAB_SIZE = 3072  # Talker vocabulary size (2048 codebook + special)

# Suppress tokens: block generation of special tokens except EOS.
# Only codebook tokens (0-2047) and EOS (2150) should be generated.
# All other special tokens (2048-3071) are only used in prefill.
SUPPRESS_TOKENS = [
    i
    for i in range(CODEC_VOCAB_SIZE - 1024, CODEC_VOCAB_SIZE)
    if i != CODEC_EOS_ID
]

# Sampling parameters (from generation_config.json)
TEMPERATURE = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.05
SUBTALKER_TEMPERATURE = 0.9
SUBTALKER_TOP_K = 50


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def apply_suppress_tokens(
    logits: np.ndarray,
    suppress_tokens: list[int],
) -> np.ndarray:
    """Suppress tokens by setting their logits to -inf.

    Used to prevent the model from generating special tokens
    (BOS, PAD, think tokens, language IDs) during codec generation.
    Only codebook tokens (0-2047) and EOS should be generated.
    """
    logits = logits.copy()
    for token_id in suppress_tokens:
        if 0 <= token_id < len(logits):
            logits[token_id] = -np.inf
    return logits


def apply_repetition_penalty(
    logits: np.ndarray,
    generated_ids: list[int],
    penalty: float,
) -> np.ndarray:
    """Apply repetition penalty to logits for previously generated tokens.

    For each token in generated_ids:
      - If logits[token] > 0, divide by penalty
      - If logits[token] < 0, multiply by penalty
    This reduces the probability of repeating tokens.
    """
    if penalty == 1.0 or not generated_ids:
        return logits
    logits = logits.copy()
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        if 0 <= token_id < len(logits):
            if logits[token_id] > 0:
                logits[token_id] /= penalty
            else:
                logits[token_id] *= penalty
    return logits


def sample_top_k(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 50,
) -> int:
    """Sample from top-k logits with temperature scaling.

    Args:
        logits: 1-D array of raw logits (vocab_size,).
        temperature: Temperature for softmax. Lower = more greedy.
        top_k: Number of top candidates to keep.

    Returns:
        Sampled token ID.
    """
    logits = logits.astype(np.float64)
    if temperature > 0:
        logits = logits / temperature

    # Top-k filtering
    if top_k > 0 and top_k < len(logits):
        top_k_indices = np.argpartition(logits, -top_k)[-top_k:]
        mask = np.full_like(logits, -np.inf)
        mask[top_k_indices] = logits[top_k_indices]
        logits = mask

    # Softmax
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= probs.sum()

    return int(np.random.choice(len(probs), p=probs))


# ---------------------------------------------------------------------------
# Audio playback
# ---------------------------------------------------------------------------


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Play audio through the default output device."""
    import sounddevice as sd

    sd.play(audio, samplerate=sample_rate)
    sd.wait()


# ---------------------------------------------------------------------------
# TTS Generation (4-model pipeline)
# ---------------------------------------------------------------------------


def generate_codes(
    sessions: dict[str, OnnxModelSession],
    tokenizer,
    text: str,
    config,
    *,
    speaker: str = "Vivian",
    language: str = "Auto",
    instruct: str = "",
    max_frames: int = MAX_AUDIO_FRAMES,
) -> list[list[int]]:
    """Generate multi-group audio codes using the 4-model TTS pipeline.

    Pipeline per audio frame:
        1. Talker: inputs_embeds → logits (code group 0) + last_hidden
        2. Code predictor: for each of groups 1..15, generate one code
        3. Sum codec embeddings of all 16 codes for next talker input

    Args:
        sessions: Dict of ORT sessions for the 4 models.
        tokenizer: HuggingFace tokenizer.
        text: Text to synthesize.
        config: ArchitectureConfig from the model package.
        speaker: Speaker name tag.
        language: Language tag.
        instruct: Optional voice instruction.
        max_frames: Maximum number of audio frames to generate.

    Returns:
        List of frames, each a list of ``num_code_groups`` codec IDs.
    """
    batch_size = 1
    hidden_size = config.hidden_size
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    tts = config.tts
    num_code_groups = tts.num_code_groups if tts else 16
    cp = tts.code_predictor if tts else None
    cp_num_layers = cp.num_hidden_layers if cp else 5
    cp_kv_heads = cp.num_key_value_heads if cp else 8
    cp_head_dim = cp.head_dim if cp else 128

    # --- Step 1: Tokenize text prompt with speaker/language tags ---
    prompt = f"<|speaker|>{speaker}<|language|>{language}"
    if instruct:
        prompt += f"<|instruct|>{instruct}"
    prompt += f"<|text|>{text}<|audio|>"
    text_ids = tokenizer(prompt, return_tensors="np")["input_ids"].astype(np.int64)
    text_len = text_ids.shape[1]

    # --- Step 2: Precompute text embeddings (one-time) ---
    # text_embeds: (1, text_len, hidden_size) — "trailing text hidden states"
    # bos_embed: (1, 1, hidden_size) — initial codec embedding
    bos_ids = np.array([[CODEC_BOS_ID]], dtype=np.int64)
    embed_out = sessions["embedding"].run({"text_ids": text_ids, "codec_ids": bos_ids})
    text_embeds = embed_out["text_embeds"]
    bos_embed = embed_out["codec_embeds"]

    # --- Step 3: Initialize talker KV cache ---
    talker_past_kv: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        talker_past_kv[f"past_key_values.{i}.key"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )
        talker_past_kv[f"past_key_values.{i}.value"] = np.zeros(
            (batch_size, num_kv_heads, 0, head_dim), dtype=np.float32
        )

    # --- Step 4: Generation loop ---
    all_frames: list[list[int]] = []
    generated_code0s: list[int] = []  # Track all code_0 for repetition penalty
    talker_seq = 0
    # First talker input = text_embed[0] + bos codec embedding
    inputs_embeds = text_embeds[:, 0:1, :] + bos_embed

    for frame_idx in range(max_frames):
        # 4a. Run talker — produces first code group logits + hidden state
        total_seq = talker_seq + 1
        pos = np.array([[talker_seq]], dtype=np.int64)
        # MRoPE 3D: all 3 dims get same positions for TTS
        position_ids = np.stack([pos, pos, pos])  # (3, 1, 1)

        talker_out = sessions["talker"].run(
            {
                "inputs_embeds": inputs_embeds,
                "attention_mask": np.ones((batch_size, total_seq), dtype=np.int64),
                "position_ids": position_ids,
                **talker_past_kv,
            }
        )

        # Talker outputs: logits (1, 1, 3072), last_hidden_state (1, 1, h)
        talker_logits = talker_out["logits"]
        last_hidden = talker_out["last_hidden_state"]

        # Apply suppress_tokens (block special tokens except EOS),
        # then repetition penalty, then sample first code group
        code0_logits = apply_suppress_tokens(
            talker_logits[0, -1, :],
            SUPPRESS_TOKENS,
        )
        code0_logits = apply_repetition_penalty(
            code0_logits,
            generated_code0s,
            REPETITION_PENALTY,
        )
        code_0 = sample_top_k(
            code0_logits,
            temperature=TEMPERATURE,
            top_k=TOP_K,
        )

        if code_0 == CODEC_EOS_ID:
            break

        generated_code0s.append(code_0)

        # Update talker KV cache
        for i in range(num_layers):
            talker_past_kv[f"past_key_values.{i}.key"] = talker_out[f"present.{i}.key"]
            talker_past_kv[f"past_key_values.{i}.value"] = talker_out[f"present.{i}.value"]
        talker_seq = total_seq

        # 4b. Run code predictor for remaining code groups (1 to 15)
        # Code predictor has its own KV cache, reset each frame
        codes = [code_0]
        cp_codec_embeds = []  # Collect per-group codec embeddings
        cp_past_kv: dict[str, np.ndarray] = {}
        for i in range(cp_num_layers):
            cp_past_kv[f"past_key_values.{i}.key"] = np.zeros(
                (batch_size, cp_kv_heads, 0, cp_head_dim),
                dtype=np.float32,
            )
            cp_past_kv[f"past_key_values.{i}.value"] = np.zeros(
                (batch_size, cp_kv_heads, 0, cp_head_dim),
                dtype=np.float32,
            )

        cp_seq = 0
        for step in range(num_code_groups - 1):
            # Step 0: pass talker's last hidden state (for projection)
            # Step > 0: pass zeros (projection is masked internally)
            if step == 0:
                talker_hidden_input = last_hidden
            else:
                talker_hidden_input = np.zeros((batch_size, 1, hidden_size), dtype=np.float32)

            cp_total_seq = cp_seq + 1
            cp_pos = np.array([[cp_seq]], dtype=np.int64)

            cp_out = sessions["code_predictor"].run(
                {
                    "talker_hidden": talker_hidden_input,
                    "codec_ids": np.array([[codes[-1]]], dtype=np.int64),
                    "step_index": np.int64(step),
                    "attention_mask": np.ones((batch_size, cp_total_seq), dtype=np.int64),
                    "position_ids": cp_pos,
                    **cp_past_kv,
                }
            )

            cp_logits = cp_out["logits"]
            next_code = sample_top_k(
                cp_logits[0, -1, :],
                temperature=SUBTALKER_TEMPERATURE,
                top_k=SUBTALKER_TOP_K,
            )
            codes.append(next_code)

            # Collect this group's codec embedding for the sum
            cp_codec_embeds.append(cp_out["codec_embed"])

            # Update code predictor KV cache
            for i in range(cp_num_layers):
                cp_past_kv[f"past_key_values.{i}.key"] = cp_out[f"present.{i}.key"]
                cp_past_kv[f"past_key_values.{i}.value"] = cp_out[f"present.{i}.value"]
            cp_seq = cp_total_seq

        all_frames.append(codes)

        # Progress indicator
        if frame_idx % 20 == 0:
            print(
                f"  Generated {frame_idx} frames...",
                end="\r",
                flush=True,
            )

        # 4c. Prepare next talker input
        # Sum codec embeddings of all code groups for the next step.
        # Code 0: use talker's codec_embedding (via embedding model)
        # Codes 1-15: use code predictor's per-group embeddings (collected above)
        code0_ids = np.array([[code_0]], dtype=np.int64)  # (1, 1)
        embed_code0 = sessions["embedding"].run(
            {
                "text_ids": np.array([[0]], dtype=np.int64),  # dummy
                "codec_ids": code0_ids,
            }
        )
        code0_embed = embed_code0["codec_embeds"]  # (1, 1, hidden)
        # Sum code_0 embedding + all code predictor embeddings
        codec_sum = code0_embed
        for cp_embed in cp_codec_embeds:
            codec_sum = codec_sum + cp_embed  # each is (1, 1, hidden)

        # Next text position (repeat last text embed if text runs out)
        text_idx = min(frame_idx + 1, text_len - 1)
        text_embed = text_embeds[:, text_idx : text_idx + 1, :]
        inputs_embeds = text_embed + codec_sum

    print(f"  Generated {len(all_frames)} audio frames ({num_code_groups} codes each).    ")
    return all_frames


def decode_codes_to_audio(
    codec_session: OnnxModelSession,
    frames: list[list[int]],
    sample_rate: int = 24000,
) -> tuple[np.ndarray, int]:
    """Decode multi-group audio codes to waveform using the ONNX codec.

    Args:
        codec_session: ORT session for the ONNX codec decoder.
        frames: List of frames, each containing 16 codec IDs.
        sample_rate: Output sample rate (default: 24000).

    Returns:
        (waveform, sample_rate)
    """
    # Reshape to (1, num_code_groups, num_frames) for codec decoder
    codes_array = np.array(frames).T  # (num_groups, num_frames)
    codes = codes_array[np.newaxis, :, :].astype(np.int64)
    out = codec_session.run({"codes": codes})
    waveform = out["waveform"].squeeze()
    return waveform, sample_rate


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------

BANNER = """\
╔═══════════════════════════════════════════════════╗
║         🔊 Qwen3-TTS Multi-Head CLI               ║
╠═══════════════════════════════════════════════════╣
║  Type text and press Enter to generate speech.    ║
║  Commands:                                        ║
║    /speaker <name>  — change speaker              ║
║    /language <lang> — change language             ║
║    /instruct <text> — set voice instruction       ║
║    /quit            — exit                        ║
╚═══════════════════════════════════════════════════╝"""


def interactive_loop(
    sessions: dict[str, OnnxModelSession],
    tokenizer,
    config,
    *,
    speaker: str,
    language: str,
    instruct: str,
    save_dir: str | None,
    codec_session: OnnxModelSession | None = None,
):
    """Run the interactive TTS loop."""
    print(BANNER)
    print(f"  Speaker: {speaker} | Language: {language}")
    if instruct:
        print(f"  Instruct: {instruct}")
    has_codec = codec_session is not None
    if not has_codec:
        print("  ⚠ No codec model — audio codes will be printed, not played.")
        print("    Pass --codec Qwen/Qwen3-TTS-Tokenizer-12Hz for playback.")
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
            frames = generate_codes(
                sessions,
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

        if not frames:
            print("  ⚠ No audio frames generated.")
            continue

        if has_codec:
            # Decode to audio and play
            audio, sr = decode_codes_to_audio(codec_session, frames)
            duration = len(audio) / sr
            print(f"  ✅ Playing {duration:.1f}s of audio...")
            if save_dir:
                import soundfile as sf

                utterance_count += 1
                path = os.path.join(save_dir, f"utterance_{utterance_count:03d}.wav")
                sf.write(path, audio, sr)
                print(f"  📁 Saved to {path}")
            play_audio(audio, sr)
        else:
            # Print audio codes summary
            num_groups = len(frames[0]) if frames else 0
            print(f"  Audio codes: {len(frames)} frames x {num_groups} groups")
            if len(frames) <= 5:
                for i, f in enumerate(frames):
                    print(f"    Frame {i}: {f}")
            else:
                print(f"    Frame 0: {frames[0]}")
                print(f"    Frame 1: {frames[1]}")
                print("    ...")
                print(f"    Frame {len(frames) - 1}: {frames[-1]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS multi-head text-to-speech with ONNX.",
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
        help="Save the ONNX models to DIR and exit.",
    )
    parser.add_argument(
        "--codec",
        default=None,
        help="Codec model ID for audio decoding and playback.",
    )
    args = parser.parse_args()

    # Build the 4 ONNX models
    print(f"Building ONNX models from {args.model!r} ...")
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

    # Create ORT sessions for each model
    print("Creating inference sessions ...")
    sessions = {name: OnnxModelSession(model) for name, model in pkg.items()}

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Optional codec model for audio playback
    codec_session = None
    if args.codec:
        print(f"Building ONNX codec from {args.codec!r} ...")
        codec_pkg = build(args.codec, dtype="f32", load_weights=True)
        codec_session = OnnxModelSession(codec_pkg["decoder"])
        print("Codec decoder loaded.")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    print("Ready.\n")

    interactive_loop(
        sessions,
        tokenizer,
        config,
        speaker=args.speaker,
        language=args.language,
        instruct=args.instruct,
        save_dir=args.save_dir,
        codec_session=codec_session,
    )


if __name__ == "__main__":
    main()
