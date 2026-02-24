# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL vision encoder components.

Provides modules for the Qwen2.5-VL vision backbone:

- ``Qwen25VLPatchEmbed``: Conv3d patch tokenisation (14×14×2, no bias).
- ``Qwen25VLVisionRotaryEmbedding``: 2D rotary embeddings from grid positions.
- ``Qwen25VLVisionAttention``: Packed MHA with cu_seqlens boundaries.
- ``Qwen25VLVisionMLP``: Gate-up-down MLP with SiLU activation.
- ``Qwen25VLVisionBlock``: Pre-norm transformer block (RMSNorm → Attn → MLP).
- ``Qwen25VLPatchMerger``: Spatial merge via RMSNorm → reshape → MLP.
- ``Qwen25VLVisionModel``: Full encoder with windowed + full attention.

Windowed attention is handled by switching cu_seqlens boundaries per block:
blocks at ``fullatt_block_indexes`` use full-image cu_seqlens, others use
windowed cu_seqlens.  Both sets of boundaries are provided as model inputs,
precomputed at runtime by the host.
"""

from __future__ import annotations

import math

import numpy as np
import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._rms_norm import RMSNorm


class Qwen25VLPatchEmbed(nn.Module):
    """Conv3d patch embedding (no bias).

    Reshapes flat input ``(total_patches, C * T_p * P * P)`` into 5-D,
    applies Conv3d with kernel = stride = ``(T_p, P, P)``, and flattens
    back to ``(total_patches, hidden_size)``.
    """

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1280,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        # Conv3d weight: [out_channels, in_channels, kD, kH, kW]
        # HF: nn.Conv3d(..., bias=False)
        self.weight = nn.Parameter(
            [hidden_size, in_channels, temporal_patch_size, patch_size, patch_size],
            name="proj.weight",
        )

    def forward(self, op: builder.OpBuilder, hidden_states):
        x = op.Reshape(
            hidden_states,
            [-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size],
        )
        x = op.Conv(
            x,
            self.weight,
            kernel_shape=[self.temporal_patch_size, self.patch_size, self.patch_size],
            strides=[self.temporal_patch_size, self.patch_size, self.patch_size],
        )
        return op.Reshape(x, [-1, self.hidden_size])


class Qwen25VLVisionRotaryEmbedding(nn.Module):
    """2D rotary position embeddings for the vision encoder.

    Precomputes a lookup table of frequencies and returns (cos, sin) given
    2D position indices ``(total_patches, 2)`` with ``[h_pos, w_pos]``.

    The HF implementation computes ``inv_freq`` then does ``outer(seq, inv_freq)``
    and gathers by position.  We precompute the full table as initializers.
    """

    def __init__(self, dim: int, theta: float = 10000.0, max_grid_size: int = 512):
        super().__init__()
        self._dim = dim
        half_dim = dim // 2
        inv_freq = 1.0 / (theta ** (np.arange(0, half_dim, dtype=np.float32) / half_dim))
        # Precompute freq table: (max_grid_size, half_dim)
        seq = np.arange(max_grid_size, dtype=np.float32)
        freqs = np.outer(seq, inv_freq)  # (max_grid_size, half_dim)
        self.freq_table = nn.Parameter(
            [max_grid_size, half_dim],
            data=ir.tensor(freqs),
        )

    def forward(self, op: builder.OpBuilder, rotary_pos_ids):
        """Compute cos/sin position embeddings.

        Args:
            rotary_pos_ids: ``(total_patches, 2)`` INT64 with [h_pos, w_pos].

        Returns:
            Tuple of (cos, sin) each ``(total_patches, dim)``.
        """
        # Gather freq for h and w positions separately
        h_pos = op.Gather(rotary_pos_ids, [0], axis=1)  # (N, 1)
        w_pos = op.Gather(rotary_pos_ids, [1], axis=1)  # (N, 1)
        h_pos = op.Squeeze(h_pos, [1])  # (N,)
        w_pos = op.Squeeze(w_pos, [1])  # (N,)

        h_freqs = op.Gather(self.freq_table, h_pos, axis=0)  # (N, half_dim)
        w_freqs = op.Gather(self.freq_table, w_pos, axis=0)  # (N, half_dim)

        # Concat h and w frequencies, then duplicate for cos/sin
        freqs = op.Concat(h_freqs, w_freqs, axis=-1)  # (N, dim)
        emb = op.Concat(freqs, freqs, axis=-1)  # (N, 2*dim)
        cos = op.Cos(emb)
        sin = op.Sin(emb)
        return cos, sin


class Qwen25VLVisionAttention(nn.Module):
    """Packed bidirectional MHA for the vision encoder.

    Uses cu_seqlens to define which tokens can attend to each other
    (block-diagonal attention within images/windows).
    """

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = Linear(hidden_size, hidden_size, bias=True)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        cu_seqlens,
        cos,
        sin,
    ):
        """Packed attention with block-diagonal mask from cu_seqlens.

        Args:
            hidden_states: (total_patches, hidden_size)
            cu_seqlens: (num_sub_seqs + 1,) cumulative sequence lengths
            cos, sin: (total_patches, 2 * head_dim) position embeddings
        """
        seq_len_val = op.Shape(hidden_states, start=0, end=1)

        # QKV projection: (N, 3 * hidden) → split into Q, K, V
        qkv = self.qkv(op, hidden_states)
        qkv = op.Reshape(
            qkv,
            op.Concat(seq_len_val, [3, self.num_heads, self.head_dim], axis=0),
        )
        qkv = op.Transpose(qkv, perm=[1, 0, 2, 3])  # (3, N, num_heads, head_dim)
        q = op.Gather(qkv, [0], axis=0)
        k = op.Gather(qkv, [1], axis=0)
        v = op.Gather(qkv, [2], axis=0)
        q = op.Squeeze(q, [0])  # (N, num_heads, head_dim)
        k = op.Squeeze(k, [0])
        v = op.Squeeze(v, [0])

        # Apply rotary embeddings
        q = self._apply_rotary(op, q, cos, sin)
        k = self._apply_rotary(op, k, cos, sin)

        # Reshape for attention: add batch dim
        # (N, num_heads, head_dim) → (1, num_heads, N, head_dim)
        q = op.Transpose(q, perm=[1, 0, 2])  # (num_heads, N, head_dim)
        k = op.Transpose(k, perm=[1, 0, 2])
        v = op.Transpose(v, perm=[1, 0, 2])
        q = op.Unsqueeze(q, [0])  # (1, num_heads, N, head_dim)
        k = op.Unsqueeze(k, [0])
        v = op.Unsqueeze(v, [0])

        # Build block-diagonal attention bias from cu_seqlens
        attn_bias = self._build_block_diagonal_bias(op, cu_seqlens, seq_len_val)
        attn_bias = op.Unsqueeze(attn_bias, [0, 1])  # (1, 1, N, N)

        # Scaled dot-product attention
        attn_out = op.Attention(
            q,
            k,
            v,
            attn_bias,
            scale=float(1.0 / math.sqrt(self.head_dim)),
            _outputs=["attn_out"],
        )

        # Reshape back: (1, num_heads, N, head_dim) → (N, hidden)
        attn_out = op.Squeeze(attn_out, [0])
        attn_out = op.Transpose(attn_out, perm=[1, 0, 2])  # (N, num_heads, head_dim)
        attn_out = op.Reshape(
            attn_out,
            op.Concat(seq_len_val, [-1], axis=0),
        )
        return self.proj(op, attn_out)

    def _apply_rotary(self, op, x, cos, sin):
        """Apply rotary embeddings to (N, num_heads, head_dim)."""
        # Split into two halves
        half = self.head_dim // 2
        x1 = op.Slice(x, [0], [half], [2])
        x2 = op.Slice(x, [half], [self.head_dim], [2])

        # cos/sin: (N, 2*head_dim) → need (N, head_dim) for each half
        cos_half = op.Slice(cos, [0], [self.head_dim], [1])  # (N, head_dim)
        sin_half = op.Slice(sin, [0], [self.head_dim], [1])  # (N, head_dim)

        # Expand cos/sin for broadcasting: (N, 1, head_dim)
        cos_half = op.Unsqueeze(cos_half, [1])
        sin_half = op.Unsqueeze(sin_half, [1])

        # Split cos/sin into two halves
        cos1 = op.Slice(cos_half, [0], [half], [2])
        cos2 = op.Slice(cos_half, [half], [self.head_dim], [2])
        sin1 = op.Slice(sin_half, [0], [half], [2])
        sin2 = op.Slice(sin_half, [half], [self.head_dim], [2])

        # RoPE: (x1 * cos - x2 * sin, x1 * sin + x2 * cos)
        rot_x1 = op.Sub(op.Mul(x1, cos1), op.Mul(x2, sin1))
        rot_x2 = op.Add(op.Mul(x1, sin2), op.Mul(x2, cos2))

        return op.Concat(rot_x1, rot_x2, axis=-1)

    def _build_block_diagonal_bias(self, op, cu_seqlens, seq_len):
        """Build block-diagonal attention bias from cu_seqlens.

        Creates a matrix where positions in the same sub-sequence have 0
        and positions in different sub-sequences have -inf.
        """
        # Create range indices
        indices = op.Range(
            op.Constant(value_int=0),
            op.Squeeze(seq_len, [0]),
            op.Constant(value_int=1),
        )

        # Assign each position to its sub-sequence using cu_seqlens
        # For each position i, find which sub-sequence it belongs to
        # by checking cu_seqlens[j] <= i < cu_seqlens[j+1]
        # Use searchsorted-like approach: CumSum of (i >= cu_seqlens)
        indices_2d = op.Unsqueeze(indices, [1])  # (N, 1)
        cu_2d = op.Unsqueeze(cu_seqlens, [0])  # (1, S+1)
        cu_2d = op.Cast(cu_2d, to=7)  # INT64

        # ge_mask[i, j] = (i >= cu_seqlens[j])
        ge_mask = op.GreaterOrEqual(indices_2d, cu_2d)
        ge_mask_int = op.Cast(ge_mask, to=7)
        # seg_ids[i] = sum of (i >= cu_seqlens[j]) - 1 = segment index for position i
        seg_ids = op.Sub(
            op.ReduceSum(ge_mask_int, [1], keepdims=False),
            op.Constant(value_int=1),
        )

        # Build mask: same_segment[i, j] = (seg_ids[i] == seg_ids[j])
        seg_row = op.Unsqueeze(seg_ids, [1])  # (N, 1)
        seg_col = op.Unsqueeze(seg_ids, [0])  # (1, N)
        same_segment = op.Equal(seg_row, seg_col)

        # Convert to attention bias: 0 where same segment, -inf where different
        neg_inf = op.Constant(value_float=-1e9)
        zero = op.Constant(value_float=0.0)
        return op.Where(same_segment, zero, neg_inf)


class Qwen25VLVisionMLP(nn.Module):
    """Gate-up-down MLP with SiLU activation (bias=True).

    Matches HF Qwen2_5_VLMLP: gate_proj * act(up_proj) → down_proj.
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=True)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=True)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, op: builder.OpBuilder, hidden_states):
        gate = self.gate_proj(op, hidden_states)
        gate = op.Mul(gate, op.Sigmoid(gate))  # SiLU
        up = self.up_proj(op, hidden_states)
        return self.down_proj(op, op.Mul(gate, up))


class Qwen25VLVisionBlock(nn.Module):
    """Pre-norm vision transformer block.

    norm1 → attn → residual → norm2 → mlp → residual
    """

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Qwen25VLVisionAttention(hidden_size, num_heads)
        self.mlp = Qwen25VLVisionMLP(hidden_size, intermediate_size)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        cu_seqlens,
        cos,
        sin,
    ):
        residual = hidden_states
        hidden_states = self.attn(
            op,
            self.norm1(op, hidden_states),
            cu_seqlens=cu_seqlens,
            cos=cos,
            sin=sin,
        )
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.mlp(op, self.norm2(op, hidden_states))
        hidden_states = op.Add(residual, hidden_states)
        return hidden_states


class Qwen25VLPatchMerger(nn.Module):
    """Spatial merge via RMSNorm → reshape → MLP.

    Reduces token count by ``spatial_merge_size²`` via reshaping adjacent
    patches and projecting to output dimension.

    HF: ``ln_q`` (RMSNorm) → view(-1, hidden*merge²) → ``mlp`` (Linear → GELU → Linear)
    """

    def __init__(
        self,
        out_hidden_size: int,
        hidden_size: int,
        spatial_merge_size: int = 2,
    ):
        super().__init__()
        self._merge_size = spatial_merge_size
        merged_dim = hidden_size * spatial_merge_size * spatial_merge_size
        self.ln_q = RMSNorm(hidden_size, eps=1e-6)
        # mlp is Sequential(Linear, GELU, Linear) in HF
        # We match the naming: mlp.0, mlp.2 (index 1 is GELU, no params)
        self.mlp_0 = Linear(merged_dim, merged_dim, bias=True)
        self.mlp_2 = Linear(merged_dim, out_hidden_size, bias=True)

    def forward(self, op: builder.OpBuilder, hidden_states):
        # hidden_states: (N, hidden_size) where N = total_patches after blocks
        # Apply RMSNorm per-token
        hidden_states = self.ln_q(op, hidden_states)
        # Reshape: group merge²=4 consecutive tokens together
        # (N, hidden) → (N/merge², merge² * hidden)
        merge_sq = self._merge_size * self._merge_size
        seq_len = op.Shape(hidden_states, start=0, end=1)
        new_seq = op.Div(seq_len, op.Constant(value_ints=[merge_sq]))
        hidden_dim = op.Shape(hidden_states, start=1, end=2)
        new_hidden = op.Mul(hidden_dim, op.Constant(value_ints=[merge_sq]))
        new_shape = op.Concat(new_seq, new_hidden, axis=0)
        hidden_states = op.Reshape(hidden_states, new_shape)

        # MLP: Linear → GELU → Linear
        hidden_states = self.mlp_0(op, hidden_states)
        hidden_states = op.Gelu(hidden_states)
        hidden_states = self.mlp_2(op, hidden_states)
        return hidden_states

    def preprocess_weights(self, state_dict):
        """Rename Sequential indices to match our flat naming."""
        renamed = {}
        for key, value in state_dict.items():
            new_key = key
            if ".mlp.0." in key:
                new_key = key.replace(".mlp.0.", ".mlp_0.")
            elif ".mlp.2." in key:
                new_key = key.replace(".mlp.2.", ".mlp_2.")
            renamed[new_key] = value
        return renamed


class Qwen25VLVisionModel(nn.Module):
    """Qwen2.5-VL vision encoder.

    Processes packed image/video patches through Conv3d embedding,
    rotary-embedded transformer blocks with windowed/full attention,
    and spatial merge.

    The windowed attention pattern is controlled by switching between
    two sets of cu_seqlens (windowed vs full-image) per block.

    Args:
        depth: Number of transformer blocks.
        hidden_size: Hidden dimension of the vision encoder.
        intermediate_size: MLP intermediate dimension.
        num_heads: Number of attention heads.
        patch_size: Spatial patch size (default: 14).
        temporal_patch_size: Temporal patch size (default: 2).
        in_channels: Input image channels (default: 3).
        out_hidden_size: Output dimension after merger (default: hidden_size).
        spatial_merge_size: Merge factor for patch merger (default: 2).
        fullatt_block_indexes: Block indices that use full-image attention.
    """

    def __init__(
        self,
        depth: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        out_hidden_size: int | None = None,
        spatial_merge_size: int = 2,
        fullatt_block_indexes: list[int] | None = None,
    ):
        super().__init__()
        self._fullatt_block_indexes = set(fullatt_block_indexes or [])
        self._spatial_merge_size = spatial_merge_size

        self.patch_embed = Qwen25VLPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
        )

        head_dim = hidden_size // num_heads
        self.rotary_pos_emb = Qwen25VLVisionRotaryEmbedding(head_dim)

        self.blocks = nn.ModuleList(
            [
                Qwen25VLVisionBlock(hidden_size, intermediate_size, num_heads)
                for _ in range(depth)
            ]
        )

        self.merger = Qwen25VLPatchMerger(
            out_hidden_size=out_hidden_size or hidden_size,
            hidden_size=hidden_size,
            spatial_merge_size=spatial_merge_size,
        )

    def forward(
        self,
        op: builder.OpBuilder,
        pixel_values,
        cu_seqlens,
        cu_window_seqlens,
        rotary_pos_ids,
    ):
        """Forward pass of the vision encoder.

        Args:
            pixel_values: Flattened patches ``(total_patches, C * T_p * P * P)``.
            cu_seqlens: Full-image cumulative sequence lengths.
            cu_window_seqlens: Windowed cumulative sequence lengths.
            rotary_pos_ids: ``(total_patches, 2)`` with [h_pos, w_pos].

        Returns:
            image_features: ``(num_merged_patches, out_hidden_size)``.
        """
        hidden_states = self.patch_embed(op, pixel_values)
        cos, sin = self.rotary_pos_emb(op, rotary_pos_ids)

        for layer_idx, block in enumerate(self.blocks):
            if layer_idx in self._fullatt_block_indexes:
                block_cu_seqlens = cu_seqlens
            else:
                block_cu_seqlens = cu_window_seqlens

            hidden_states = block(
                op,
                hidden_states,
                cu_seqlens=block_cu_seqlens,
                cos=cos,
                sin=sin,
            )

        return self.merger(op, hidden_states)

    def preprocess_weights(self, state_dict):
        """Map HF weight names to ONNX parameter names."""
        renamed = {}
        for key, value in state_dict.items():
            new_key = key
            # Rename merger.mlp Sequential indices
            if "merger.mlp.0." in key:
                new_key = key.replace("merger.mlp.0.", "merger.mlp_0.")
            elif "merger.mlp.2." in key:
                new_key = key.replace("merger.mlp.2.", "merger.mlp_2.")
            renamed[new_key] = value
        return renamed
