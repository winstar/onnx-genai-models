# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL vision encoder components.

Provides modules for the Qwen3-VL vision backbone:

- ``Qwen3VLPatchEmbed``: Conv3d patch tokenisation (temporal + spatial).
- ``Qwen3VLVisionAttention``: Packed bidirectional MHA with ``cu_seqlens``.
- ``Qwen3VLVisionMLP``: Single-gate MLP (Linear → activation → Linear).
- ``Qwen3VLVisionBlock``: Pre-norm transformer block.
- ``Qwen3VLPatchMerger``: Spatial merge to reduce token count.
- ``Qwen3VLVisionModel``: Full encoder stack with DeepStack outputs.

Packed attention loops over sub-sequences indicated by ``cu_seqlens``.
This uses standard ONNX ops; the ``rewrite_rules`` submodule provides
optional rules to replace the loop with a custom packed-attention op.
"""

from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models.components._common import LayerNorm, Linear


class Qwen3VLPatchEmbed(nn.Module):
    """Conv3d patch embedding for video / image tokens.

    Reshapes flat input ``(total_patches, C * T_p * P * P)`` into 5-D,
    applies Conv3d with kernel = stride = ``(T_p, P, P)``, and flattens
    back to ``(total_patches, hidden_size)``.
    """

    def __init__(
        self,
        patch_size: int,
        temporal_patch_size: int,
        in_channels: int,
        hidden_size: int,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        # Conv3d weight: [out_channels, in_channels, kD, kH, kW]
        self.weight = nn.Parameter(
            [hidden_size, in_channels, temporal_patch_size, patch_size, patch_size],
            name="proj.weight",
        )
        self.bias = nn.Parameter([hidden_size], name="proj.bias")

    def forward(self, op: builder.OpBuilder, hidden_states):
        # hidden_states: (total_patches, C * T_p * P * P)
        # Reshape to (total_patches, C, T_p, P, P) for Conv3d
        x = op.Reshape(
            hidden_states,
            [-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size],
        )
        x = op.Conv(
            x,
            self.weight,
            self.bias,
            kernel_shape=[self.temporal_patch_size, self.patch_size, self.patch_size],
            strides=[self.temporal_patch_size, self.patch_size, self.patch_size],
        )
        # x: (total_patches, hidden_size, 1, 1, 1) → flatten to (total_patches, hidden_size)
        return op.Reshape(x, [-1, self.hidden_size])


class Qwen3VLVisionAttention(nn.Module):
    """Packed bidirectional multi-head attention for the vision encoder.

    Iterates over sub-sequences delimited by ``cu_seqlens`` and applies
    standard ONNX Attention (opset 23) to each independently.  This avoids
    cross-image attention while processing all patches in a single flat
    sequence.
    """

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        # Fused QKV projection (matches HF weight name ``attn.qkv``)
        self.qkv = Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = Linear(hidden_size, hidden_size, bias=True)

    def forward(self, op: builder.OpBuilder, hidden_states, cu_seqlens, position_embeddings):
        # hidden_states: (total_seq, hidden_size)  — flat packed sequence
        # cu_seqlens: (num_sub_seqs + 1,) — cumulative sequence lengths
        # position_embeddings: (cos, sin) each (total_seq, rotary_dim)

        cos, sin = position_embeddings

        qkv = self.qkv(op, hidden_states)

        # Split into Q, K, V: each (total_seq, hidden_size)
        q, k, v = op.Split(qkv, axis=-1, num_outputs=3, _outputs=3)

        # Reshape to (total_seq, num_heads, head_dim) for RoPE
        q = op.Reshape(q, [0, self.num_heads, self.head_dim])
        k = op.Reshape(k, [0, self.num_heads, self.head_dim])

        # Apply rotary embedding (vision uses full rotation, no partial)
        cos = op.Unsqueeze(cos, [1])  # (total_seq, 1, rotary_dim)
        sin = op.Unsqueeze(sin, [1])

        half = self.head_dim // 2
        q1, q2 = op.Split(q, [half, half], axis=-1, _outputs=2)
        k1, k2 = op.Split(k, [half, half], axis=-1, _outputs=2)

        q_rot = op.Concat(
            op.Sub(op.Mul(cos, q1), op.Mul(sin, q2)),
            op.Add(op.Mul(sin, q1), op.Mul(cos, q2)),
            axis=-1,
        )
        k_rot = op.Concat(
            op.Sub(op.Mul(cos, k1), op.Mul(sin, k2)),
            op.Add(op.Mul(sin, k1), op.Mul(cos, k2)),
            axis=-1,
        )

        # Flatten back to (total_seq, hidden_size)
        q_rot = op.Reshape(q_rot, [0, -1])
        k_rot = op.Reshape(k_rot, [0, -1])

        # Loop over sub-sequences (packed attention)
        num_patches = op.Sub(op.Size(cu_seqlens), 1)
        seq_axis = op.Constant(value_ints=[0])
        seq_axis_i32 = op.Constant(value_ints=[0])

        # Initialise empty output by slicing 0 tokens
        attn_output = op.Slice(v, [0], [0], seq_axis)

        for i in range(num_patches):
            i_1d = op.Reshape(i, [1])
            i_plus_1 = op.Add(i_1d, op.Constant(value_ints=[1]))
            start = op.Gather(cu_seqlens, i_1d, axis=0)
            end = op.Gather(cu_seqlens, i_plus_1, axis=0)

            # Slice sub-sequence: (sub_len, hidden_size)
            q_i = op.Slice(q_rot, start, end, seq_axis_i32)
            k_i = op.Slice(k_rot, start, end, seq_axis_i32)
            v_i = op.Slice(v, start, end, seq_axis_i32)

            # Add batch dim: (1, sub_len, hidden_size)
            q_i = op.Unsqueeze(q_i, [0])
            k_i = op.Unsqueeze(k_i, [0])
            v_i = op.Unsqueeze(v_i, [0])

            # Non-causal attention (no mask, no KV cache)
            attn_i = op.Attention(
                q_i,
                k_i,
                v_i,
                kv_num_heads=self.num_heads,
                q_num_heads=self.num_heads,
                scale=self.scale,
                _outputs=1,
            )

            # Remove batch dim: (sub_len, hidden_size)
            attn_i = op.Squeeze(attn_i, [0])
            attn_output = op.Concat(attn_output, attn_i, axis=0)

        return self.proj(op, attn_output)


class Qwen3VLVisionMLP(nn.Module):
    """Single-gate MLP for the vision encoder."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.linear_fc1 = Linear(hidden_size, intermediate_size, bias=True)
        self.linear_fc2 = Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, op: builder.OpBuilder, hidden_states):
        hidden_states = self.linear_fc1(op, hidden_states)
        hidden_states = op.Gelu(hidden_states, approximate="tanh")
        return self.linear_fc2(op, hidden_states)


class Qwen3VLVisionBlock(nn.Module):
    """Pre-norm vision transformer block with packed attention.

    Structure: LayerNorm → Attention → Residual → LayerNorm → MLP → Residual.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int):
        super().__init__()
        self.norm1 = LayerNorm(hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(hidden_size, num_heads)
        self.norm2 = LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Qwen3VLVisionMLP(hidden_size, intermediate_size)

    def forward(self, op: builder.OpBuilder, hidden_states, cu_seqlens, position_embeddings):
        residual = hidden_states
        hidden_states = self.norm1(op, hidden_states)
        hidden_states = self.attn(op, hidden_states, cu_seqlens, position_embeddings)
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.norm2(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)
        return hidden_states


class Qwen3VLPatchMerger(nn.Module):
    """Spatial merge — reduces spatial resolution by merging adjacent patches.

    Reshapes tokens by the merge factor, normalises, then projects.
    """

    def __init__(
        self,
        hidden_size: int,
        out_hidden_size: int,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
    ):
        super().__init__()
        self.merged_size = hidden_size * (spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm

        norm_dim = self.merged_size if use_postshuffle_norm else hidden_size
        self.norm = LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = Linear(self.merged_size, self.merged_size, bias=True)
        self.linear_fc2 = Linear(self.merged_size, out_hidden_size, bias=True)

    def forward(self, op: builder.OpBuilder, hidden_states):
        if self.use_postshuffle_norm:
            # Reshape to merged dim, then normalise
            x = op.Reshape(hidden_states, [-1, self.merged_size])
            x = self.norm(op, x)
        else:
            # Normalise first, then reshape to merged dim
            x = self.norm(op, hidden_states)
            x = op.Reshape(x, [-1, self.merged_size])

        x = self.linear_fc1(op, x)
        x = op.Gelu(x, approximate="none")
        return self.linear_fc2(op, x)


class Qwen3VLVisionModel(nn.Module):
    """Full Qwen3-VL vision encoder with DeepStack outputs.

    Processes packed image/video patches through Conv3d embedding,
    position embeddings, transformer blocks with packed attention,
    and spatial merge.

    Args:
        depth: Number of vision transformer blocks.
        hidden_size: Hidden dimension of the vision encoder.
        intermediate_size: MLP intermediate dimension.
        num_heads: Number of attention heads.
        patch_size: Spatial patch size.
        temporal_patch_size: Temporal patch size.
        in_channels: Number of input channels.
        out_hidden_size: Output projection dimension (after merge).
        spatial_merge_size: Factor for spatial merge.
        num_position_embeddings: Number of learned position embeddings.
        deepstack_visual_indexes: Layer indices for DeepStack features.
    """

    def __init__(
        self,
        depth: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        out_hidden_size: int | None = None,
        spatial_merge_size: int = 2,
        num_position_embeddings: int = 2304,
        deepstack_visual_indexes: list[int] | None = None,
    ):
        super().__init__()
        if out_hidden_size is None:
            out_hidden_size = hidden_size
        if deepstack_visual_indexes is None:
            deepstack_visual_indexes = []

        self.depth = depth
        self.hidden_size = hidden_size
        self.deepstack_visual_indexes = deepstack_visual_indexes

        self.patch_embed = Qwen3VLPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
        )

        self.pos_embed = nn.Parameter(
            [num_position_embeddings, hidden_size],
            name="pos_embed.weight",
        )

        self.blocks = nn.ModuleList([
            Qwen3VLVisionBlock(hidden_size, intermediate_size, num_heads)
            for _ in range(depth)
        ])

        self.merger = Qwen3VLPatchMerger(
            hidden_size=hidden_size,
            out_hidden_size=out_hidden_size,
            spatial_merge_size=spatial_merge_size,
            use_postshuffle_norm=False,
        )

        self.deepstack_merger_list = nn.ModuleList([
            Qwen3VLPatchMerger(
                hidden_size=hidden_size,
                out_hidden_size=out_hidden_size,
                spatial_merge_size=spatial_merge_size,
                use_postshuffle_norm=True,
            )
            for _ in range(len(deepstack_visual_indexes))
        ])

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        position_ids,
        cu_seqlens,
        position_embeddings,
    ):
        """Run the vision encoder.

        Args:
            op: OpBuilder instance.
            hidden_states: Flat patches ``(total_patches, C * T_p * P * P)``.
            position_ids: Position indices for learned pos embed lookup
                ``(total_patches,)``.
            cu_seqlens: Cumulative sequence lengths ``(num_sub_seqs + 1,)``.
            position_embeddings: Tuple of ``(cos, sin)`` for rotary embedding,
                each ``(total_patches, rotary_dim)``.

        Returns:
            Tuple of ``(merged_hidden_states, *deepstack_features)`` where
            ``merged_hidden_states`` has shape
            ``(total_merged_patches, out_hidden_size)`` and each deepstack
            feature tensor has the same shape.
        """
        # Patch embedding
        hidden_states = self.patch_embed(op, hidden_states)

        # Add learned position embeddings
        pos_emb = op.Gather(self.pos_embed, position_ids)
        hidden_states = op.Add(hidden_states, pos_emb)

        # Transformer blocks
        deepstack_features = []
        for layer_idx, block in enumerate(self.blocks):
            hidden_states = block(op, hidden_states, cu_seqlens, position_embeddings)

            if layer_idx in self.deepstack_visual_indexes:
                ds_idx = self.deepstack_visual_indexes.index(layer_idx)
                ds_feature = self.deepstack_merger_list[ds_idx](op, hidden_states)
                deepstack_features.append(ds_feature)

        # Final spatial merge
        merged = self.merger(op, hidden_states)

        return merged, *deepstack_features
