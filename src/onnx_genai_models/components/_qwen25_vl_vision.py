# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL vision encoder components.

Provides modules for the Qwen2.5-VL vision backbone:

- ``Qwen25VLPatchEmbed``: Conv3d patch tokenisation (14x14x2, no bias).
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

    Accepts ``pixel_values`` and ``image_grid_thw`` (matching ORT GenAI's
    ``QwenImageProcessor`` output) and computes all derived values
    internally: cu_seqlens, cu_window_seqlens, window_index, rotary
    position IDs, and the window reordering/reverse-reordering of
    hidden states.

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
        window_size: Window size in pixels for windowed attention (default: 112).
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
        window_size: int = 112,
    ):
        super().__init__()
        self._fullatt_block_indexes = set(fullatt_block_indexes or [])
        self._spatial_merge_size = spatial_merge_size
        self._patch_size = patch_size
        self._hidden_size = hidden_size
        smu = spatial_merge_size * spatial_merge_size
        self._spatial_merge_unit = smu
        self._vit_merger_window_size = window_size // spatial_merge_size // patch_size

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

    def _compute_rotary_pos_ids(self, op, T, H, W):  # noqa: N803
        """Compute 2D rotary position IDs with spatial-merge permutation.

        Returns ``(T*H*W, 2)`` INT64 with ``[h_pos, w_pos]`` per patch,
        ordered by spatial-merge groups.
        """
        ms = self._spatial_merge_size

        # H_m = H // ms, W_m = W // ms (merged grid dimensions)
        H_m = op.Div(H, op.Constant(value_int=ms))  # noqa: N806
        W_m = op.Div(W, op.Constant(value_int=ms))  # noqa: N806

        # h positions: arange(H) expanded to (H, W)
        h_range = op.Range(op.Constant(value_int=0), op.Squeeze(H), op.Constant(value_int=1))
        w_range = op.Range(op.Constant(value_int=0), op.Squeeze(W), op.Constant(value_int=1))

        # Outer expand: (H, 1) x (1, W) -> (H, W) via Add with zeros
        h_2d = op.Unsqueeze(h_range, [1])  # (H, 1)
        w_2d = op.Unsqueeze(w_range, [0])  # (1, W)
        zero_w = op.Mul(w_2d, op.Constant(value_int=0))
        zero_h = op.Mul(h_2d, op.Constant(value_int=0))
        h_grid = op.Add(h_2d, zero_w)  # (H, W)
        w_grid = op.Add(zero_h, w_2d)  # (H, W)

        # Spatial-merge permutation: (H, W) -> (H_m, ms, W_m, ms)
        # -> transpose to (H_m, W_m, ms, ms) -> flatten to (H*W,)
        shape_4d = op.Concat(
            op.Reshape(H_m, [1]),
            op.Constant(value_ints=[ms]),
            op.Reshape(W_m, [1]),
            op.Constant(value_ints=[ms]),
            axis=0,
        )
        h_grid = op.Reshape(h_grid, shape_4d)
        h_grid = op.Transpose(h_grid, perm=[0, 2, 1, 3])
        h_grid = op.Reshape(h_grid, [-1])

        w_grid = op.Reshape(w_grid, shape_4d)
        w_grid = op.Transpose(w_grid, perm=[0, 2, 1, 3])
        w_grid = op.Reshape(w_grid, [-1])

        # Stack to (H*W, 2) and repeat T times
        h_col = op.Unsqueeze(h_grid, [1])  # (H*W, 1)
        w_col = op.Unsqueeze(w_grid, [1])  # (H*W, 1)
        pos_ids = op.Concat(h_col, w_col, axis=1)  # (H*W, 2)
        tile_t = op.Concat(T, op.Constant(value_ints=[1]), axis=0)
        pos_ids = op.Tile(pos_ids, tile_t)  # (T*H*W, 2)

        return pos_ids

    def _compute_window_index(self, op, T, H, W):  # noqa: N803
        """Compute window reordering index and windowed cu_seqlens.

        Returns:
            window_index: ``(total_merged,)`` INT64 permutation.
            cu_window_seqlens: ``(num_segments + 1,)`` INT64 cumulative
                per-window patch counts.
        """
        ms = self._spatial_merge_size
        smu = self._spatial_merge_unit
        ws = self._vit_merger_window_size

        # Merged grid dimensions
        llm_h = op.Div(H, op.Constant(value_int=ms))
        llm_w = op.Div(W, op.Constant(value_int=ms))

        # Total merged tokens
        total_merged = op.Mul(op.Mul(T, llm_h), llm_w)

        # Create index array: Range(0, total_merged)
        indices = op.Range(
            op.Constant(value_int=0),
            op.Squeeze(total_merged),
            op.Constant(value_int=1),
        )
        # Reshape to (T, llm_h, llm_w)
        shape_3d = op.Concat(T, op.Reshape(llm_h, [1]), op.Reshape(llm_w, [1]), axis=0)
        indices = op.Reshape(indices, shape_3d)

        # Compute padding to make llm_h/llm_w divisible by window_size
        ws_c = op.Constant(value_int=ws)
        pad_h = op.Sub(ws_c, op.Mod(llm_h, ws_c))
        pad_w = op.Sub(ws_c, op.Mod(llm_w, ws_c))

        # Pad: [0,0,0, 0,pad_h,pad_w] — pad at end of dim1 and dim2
        # ONNX Pad pads format: [d0_begin, d1_begin, d2_begin, d0_end, d1_end, d2_end]
        pads = op.Concat(
            op.Constant(value_ints=[0, 0, 0, 0]),
            op.Reshape(pad_h, [1]),
            op.Reshape(pad_w, [1]),
            axis=0,
        )
        padded = op.Pad(
            indices,
            pads,
            op.Constant(value_int=-100),
        )
        # padded shape: (T, llm_h + pad_h, llm_w + pad_w)

        # Number of windows per dimension
        padded_h = op.Add(llm_h, pad_h)
        padded_w = op.Add(llm_w, pad_w)
        num_wh = op.Div(padded_h, ws_c)
        num_ww = op.Div(padded_w, ws_c)

        # Reshape into windows: (T, num_wh, ws, num_ww, ws)
        shape_5d = op.Concat(
            T,
            op.Reshape(num_wh, [1]),
            op.Constant(value_ints=[ws]),
            op.Reshape(num_ww, [1]),
            op.Constant(value_ints=[ws]),
            axis=0,
        )
        padded = op.Reshape(padded, shape_5d)

        # Transpose to group windows: (T, num_wh, num_ww, ws, ws)
        padded = op.Transpose(padded, perm=[0, 1, 3, 2, 4])

        # Reshape to (T * num_wh * num_ww, ws * ws) for per-window processing
        num_windows = op.Mul(op.Mul(T, num_wh), num_ww)
        ws_sq = op.Constant(value_ints=[ws * ws])
        shape_2d = op.Concat(op.Reshape(num_windows, [1]), ws_sq, axis=0)
        padded = op.Reshape(padded, shape_2d)

        # Valid mask: not equal to -100
        valid = op.Not(op.Equal(padded, op.Constant(value_int=-100)))

        # Per-window token counts
        valid_int = op.Cast(valid, to=7)  # INT64
        seqlens = op.ReduceSum(valid_int, [1], keepdims=False)

        # Extract valid indices (filter out -100)
        flat_padded = op.Reshape(padded, [-1])
        flat_valid = op.Reshape(valid, [-1])
        window_index = op.Compress(flat_padded, flat_valid)

        # cu_window_seqlens (in actual patch count)
        seqlens_actual = op.Mul(seqlens, op.Constant(value_int=smu))
        cu_window = op.CumSum(seqlens_actual, op.Constant(value_int=0))
        # Prepend 0: Pad with [1, 0]
        cu_window = op.Pad(
            cu_window,
            op.Constant(value_ints=[1, 0]),
            op.Constant(value_int=0),
        )

        return window_index, cu_window

    def _compute_cu_seqlens(self, op, T, H, W):  # noqa: N803
        """Compute full-attention cu_seqlens (per temporal frame).

        Returns ``(T + 1,)`` INT64: ``[0, H*W, 2*H*W, ..., T*H*W]``.
        """
        hw = op.Mul(H, W)
        T_plus_1 = op.Add(T, op.Constant(value_ints=[1]))  # noqa: N806
        frame_range = op.Range(
            op.Constant(value_int=0),
            op.Squeeze(T_plus_1),
            op.Constant(value_int=1),
        )
        cu_seqlens = op.Mul(frame_range, op.Squeeze(hw))
        return cu_seqlens

    def forward(
        self,
        op: builder.OpBuilder,
        pixel_values,
        image_grid_thw,
    ):
        """Forward pass of the vision encoder.

        Args:
            pixel_values: Flattened patches ``(total_patches, C * T_p * P * P)``.
            image_grid_thw: ``(num_images, 3)`` INT64 with ``[T, H, W]``
                per image.  Only the first image is used (single-image mode).

        Returns:
            image_features: ``(num_merged_patches, out_hidden_size)``.
        """
        smu = self._spatial_merge_unit

        # Extract T, H, W for first image
        thw = op.Gather(image_grid_thw, [0], axis=0)  # (1, 3)
        thw = op.Squeeze(thw, [0])  # (3,)
        T = op.Gather(thw, [0])  # (1,)  # noqa: N806
        H = op.Gather(thw, [1])  # noqa: N806
        W = op.Gather(thw, [2])  # noqa: N806

        # 1. Patch embedding
        hidden_states = self.patch_embed(op, pixel_values)

        # 2. Compute rotary position IDs and embeddings
        rotary_pos_ids = self._compute_rotary_pos_ids(op, T, H, W)

        # 3. Compute window index and cu_seqlens
        window_index, cu_window_seqlens = self._compute_window_index(op, T, H, W)
        cu_seqlens = self._compute_cu_seqlens(op, T, H, W)

        # 4. Reorder hidden_states by window_index at merge-unit level
        seq_len = op.Shape(hidden_states, start=0, end=1)
        num_merged = op.Div(seq_len, op.Constant(value_ints=[smu]))
        hidden_dim = op.Shape(hidden_states, start=1, end=2)
        shape_3d = op.Concat(num_merged, op.Constant(value_ints=[smu]), hidden_dim, axis=0)
        hidden_states = op.Reshape(hidden_states, shape_3d)
        hidden_states = op.Gather(hidden_states, window_index, axis=0)
        hidden_states = op.Reshape(
            hidden_states,
            op.Concat(op.Constant(value_ints=[-1]), hidden_dim, axis=0),
        )

        # 5. Reorder rotary_pos_ids by window_index at merge-unit level
        pos_shape_3d = op.Concat(num_merged, op.Constant(value_ints=[smu, 2]), axis=0)
        rotary_pos_ids = op.Reshape(rotary_pos_ids, pos_shape_3d)
        rotary_pos_ids = op.Gather(rotary_pos_ids, window_index, axis=0)
        rotary_pos_ids = op.Reshape(rotary_pos_ids, [-1, 2])

        # 6. Compute cos/sin from reordered position IDs
        cos, sin = self.rotary_pos_emb(op, rotary_pos_ids)

        # 7. Run transformer blocks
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

        # 8. Spatial merge
        merged = self.merger(op, hidden_states)

        # 9. Reverse reorder: argsort(window_index) via TopK
        k = op.Shape(window_index, start=0, end=1)
        _sorted_vals, reverse_index = op.TopK(
            op.Cast(window_index, to=1),  # TopK needs float input
            k,
            largest=0,
            sorted=1,
            _outputs=["_sorted", "reverse_idx"],
        )
        merged = op.Gather(merged, reverse_index, axis=0)

        return merged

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
