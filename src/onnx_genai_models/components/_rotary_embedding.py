from __future__ import annotations

import math

import numpy as np

from onnxscript import nn
from onnxscript._internal import builder

import onnx_ir as ir

from onnx_genai_models._configs import ArchitectureConfig


def _get_default_inv_freq(config: ArchitectureConfig) -> np.ndarray:
    dim = int(config.head_dim * config.partial_rotary_factor)
    return 1.0 / (
        config.rope_theta
        ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    )


def _get_cos_sin_cache(
    max_position_embeddings: int,
    inv_freq: np.ndarray,
    attention_scaling: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.arange(0, max_position_embeddings, dtype=np.float32)
    angles = np.outer(pos, inv_freq)
    return (
        np.cos(angles) * attention_scaling,
        np.sin(angles) * attention_scaling,
    )


def get_rotary_pos_emb(op: builder.OpBuilder, position_ids, cos_cache, sin_cache):
    """Retrieve cos/sin positional embeddings based on position IDs.

    Uses Gather to look up the embeddings for the given position IDs.

    Args:
        op: The OpBuilder.
        position_ids: Position IDs of shape (batch_size, seq_length).
        cos_cache: Cosine cache parameter of shape (max_pos, rotary_dim).
        sin_cache: Sine cache parameter of shape (max_pos, rotary_dim).

    Returns:
        Tuple of (cos_emb, sin_emb), each of shape (batch_size, seq_length, rotary_dim).
    """
    cos_emb = op.Gather(cos_cache, position_ids)
    sin_emb = op.Gather(sin_cache, position_ids)
    return cos_emb, sin_emb


def apply_rotary_pos_emb(
    op: builder.OpBuilder,
    x,
    position_embeddings: tuple,
    num_heads: int,
    rotary_embedding_dim: int = 0,
):
    """Apply Rotary Positional Embedding (RoPE) to the input.

    Args:
        op: The OpBuilder.
        x: Input tensor of shape (batch_size, seq_length, num_heads * head_dim).
        position_embeddings: Tuple of (cos, sin) embeddings.
        num_heads: Number of attention heads.
        rotary_embedding_dim: Dimension for partial RoPE (0 = full embedding).

    Returns:
        Tensor with RoPE applied, same shape as input.
    """
    # Reshape to (batch_size, seq_length, num_heads, head_dim)
    x_4d = op.Reshape(x, [0, 0, num_heads, -1])

    if rotary_embedding_dim == 0:
        x_rot = x_4d
        x_pass = None
    else:
        # Split into rotary and pass-through parts
        # x_rot: (..., rotary_embedding_dim), x_pass: (..., head_dim - rotary_embedding_dim)
        x_rot, x_pass = op.Split(
            x_4d, [rotary_embedding_dim, -1], axis=-1, _outputs=2
        )

    cos, sin = position_embeddings
    # Unsqueeze to (batch_size, seq_length, 1, rotary_dim)
    cos = op.Unsqueeze(cos, [2])
    sin = op.Unsqueeze(sin, [2])

    # Split into two halves
    half_dim = rotary_embedding_dim // 2 if rotary_embedding_dim > 0 else None
    if half_dim is not None:
        x1, x2 = op.Split(x_rot, [half_dim, half_dim], axis=-1, _outputs=2)
    else:
        x1, x2 = op.Split(x_rot, 2, axis=-1, _outputs=2)

    # Apply rotation: [cos*x1 - sin*x2, sin*x1 + cos*x2]
    real = op.Sub(op.Mul(cos, x1), op.Mul(sin, x2))
    imag = op.Add(op.Mul(sin, x1), op.Mul(cos, x2))

    x_applied = op.Concat(real, imag, axis=-1)

    if x_pass is not None:
        x_applied = op.Concat(x_applied, x_pass, axis=-1)

    # Reshape back to (batch_size, seq_length, num_heads * head_dim)
    return op.Reshape(x_applied, [0, 0, -1])


class BaseRope(nn.Module):
    """Base class for rotary position embeddings."""

    def __init__(self, cos_cache_data: np.ndarray, sin_cache_data: np.ndarray):
        super().__init__()
        self.cos_cache = nn.Parameter(
            list(cos_cache_data.shape),
            name="cos_cache",
            data=ir.tensor(cos_cache_data),
        )
        self.sin_cache = nn.Parameter(
            list(sin_cache_data.shape),
            name="sin_cache",
            data=ir.tensor(sin_cache_data),
        )

    def forward(self, op: builder.OpBuilder, position_ids):
        return get_rotary_pos_emb(
            op, position_ids, self.cos_cache, self.sin_cache
        )


class DefaultRope(BaseRope):
    def __init__(self, config: ArchitectureConfig):
        inv_freq = _get_default_inv_freq(config)
        cos_cache, sin_cache = _get_cos_sin_cache(
            config.max_position_embeddings, inv_freq
        )
        super().__init__(cos_cache, sin_cache)


class LinearRope(BaseRope):
    def __init__(self, config: ArchitectureConfig):
        inv_freq = _get_default_inv_freq(config)
        inv_freq = inv_freq / config.rope_scaling["factor"]
        cos_cache, sin_cache = _get_cos_sin_cache(
            config.max_position_embeddings, inv_freq
        )
        super().__init__(cos_cache, sin_cache)


class Llama3Rope(BaseRope):
    def __init__(self, config: ArchitectureConfig):
        inv_freq = _get_default_inv_freq(config)

        factor = config.rope_scaling["factor"]
        low_freq_factor = config.rope_scaling["low_freq_factor"]
        high_freq_factor = config.rope_scaling["high_freq_factor"]
        old_context_len = config.original_max_position_embeddings

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        wavelen = 2 * math.pi / inv_freq
        inv_freq_llama = np.where(
            wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
        )
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed_inv_freq = (
            (1 - smooth_factor) * inv_freq_llama / factor
            + smooth_factor * inv_freq_llama
        )
        is_medium_freq = ~(wavelen < high_freq_wavelen) & ~(
            wavelen > low_freq_wavelen
        )
        inv_freq_llama = np.where(
            is_medium_freq, smoothed_inv_freq, inv_freq_llama
        )

        cos_cache, sin_cache = _get_cos_sin_cache(
            config.max_position_embeddings, inv_freq_llama
        )
        super().__init__(cos_cache, sin_cache)


class LongRope(BaseRope):
    def __init__(self, config: ArchitectureConfig):
        inv_freq = _get_default_inv_freq(config)

        long_factor = np.array(config.rope_scaling["long_factor"])
        short_factor = np.array(config.rope_scaling["short_factor"])

        original_max_pos = (
            config.original_max_position_embeddings
            or config.max_position_embeddings
        )
        factor = config.max_position_embeddings / original_max_pos
        if factor <= 1.0:
            attention_factor = 1.0
        else:
            attention_factor = math.sqrt(
                1 + math.log(factor) / math.log(original_max_pos)
            )

        self.original_max_position_embeddings = original_max_pos
        self.has_long_cache = (
            original_max_pos != config.max_position_embeddings
        )

        short_cos, short_sin = _get_cos_sin_cache(
            original_max_pos, inv_freq / short_factor, attention_factor
        )
        if not self.has_long_cache:
            super().__init__(short_cos, short_sin)
            return

        long_cos, long_sin = _get_cos_sin_cache(
            config.max_position_embeddings,
            inv_freq / long_factor,
            attention_factor,
        )
        cos_cache = np.concatenate([short_cos, long_cos], axis=0)
        sin_cache = np.concatenate([short_sin, long_sin], axis=0)
        super().__init__(cos_cache, sin_cache)

    def forward(self, op: builder.OpBuilder, position_ids):
        if self.has_long_cache:
            max_pos = op.ReduceMax(position_ids, keepdims=False)
            use_long = op.Cast(
                op.Greater(
                    max_pos, self.original_max_position_embeddings - 1
                ),
                to=ir.DataType.INT64,
            )
            offset = op.Mul(use_long, self.original_max_position_embeddings)
            position_ids = op.Add(position_ids, offset)
        return get_rotary_pos_emb(
            op, position_ids, self.cos_cache, self.sin_cache
        )


def initialize_rope(config: ArchitectureConfig) -> nn.Module:
    """Factory function to create the appropriate RoPE variant."""
    if config.rope_type == "default":
        return DefaultRope(config)
    if config.rope_type == "linear":
        return LinearRope(config)
    if config.rope_type == "llama3":
        return Llama3Rope(config)
    if config.rope_type == "longrope":
        return LongRope(config)

    raise ValueError(f"Unsupported rope type: {config.rope_type}")
