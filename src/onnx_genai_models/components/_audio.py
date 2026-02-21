# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio encoder components (Conformer-style).

Provides modules for Conformer audio encoding in multimodal models:
- ``NeMoConvSubsampling``: Conv2d-based audio subsampling (NeMo-style)
- ``MeanVarianceNorm``: Input feature normalization
- ``T5RelativeAttentionBias``: Relative position bias for attention
- ``ConformerFeedForward``: Macaron-style feed-forward with GLU
- ``ConformerConvModule``: Conformer convolution module
- ``ConformerAttention``: Multi-head attention with relative bias
- ``ConformerEncoderLayer``: Full conformer block
- ``ConformerEncoder``: Stack of conformer layers with subsampling
"""

from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models.components._common import Embedding, LayerNorm, Linear


def _swish(op: builder.OpBuilder, x):
    """Swish activation: x * sigmoid(x)."""
    return op.Mul(x, op.Sigmoid(x))


# ---------------------------------------------------------------------------
# Private helper modules
# ---------------------------------------------------------------------------


class _ConvWeight(nn.Module):
    """Container for convolution weight and bias parameters."""

    def __init__(self, weight_shape: list[int]):
        super().__init__()
        self.weight = nn.Parameter(weight_shape)
        self.bias = nn.Parameter([weight_shape[0]])


class _GLULinear(nn.Module):
    """GLU linear layer: wraps a Linear(in, out*2) for gated linear unit."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = Linear(input_dim, output_dim * 2)


class _GLUPointWiseConv(nn.Module):
    """GLU pointwise convolution for ConformerConvModule.

    Contains a pointwise Conv1d that doubles channels, plus two bias
    parameters for the GLU gate.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.ext_pw_conv_1d = _ConvWeight([channels * 2, channels, 1])
        self.b1 = nn.Parameter([1, channels, 1])
        self.b2 = nn.Parameter([1, channels, 1])


class _DepthwiseSepConv(nn.Module):
    """Depthwise separable convolution: depthwise Conv1d + pointwise Conv1d."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.dw_conv = _ConvWeight([channels, 1, kernel_size])
        self.pw_conv = _ConvWeight([channels, channels, 1])


# ---------------------------------------------------------------------------
# Public components
# ---------------------------------------------------------------------------


class NeMoConvSubsampling(nn.Module):
    """NeMo-style Conv2d subsampling for audio features.

    Three stride-2 convolution stages reduce the time dimension by 8x.
    A depthwise-separable pattern is used for the 2nd and 3rd stages.

    Input:  ``[batch, time, input_size]``
    Output: ``[batch, time // 8, feat_out]``
    """

    def __init__(self, input_size: int, conv_channels: int, feat_out: int):
        super().__init__()
        self._conv_channels = conv_channels

        # Compute output frequency dimension after 3 stride-2 convolutions
        freq = input_size
        for _ in range(3):
            freq = (freq + 2 - 3) // 2 + 1

        # Conv2d weights (indexed to match HF sequential container)
        conv0 = _ConvWeight([conv_channels, 1, 3, 3])
        conv2 = _ConvWeight([conv_channels, 1, 3, 3])
        conv3 = _ConvWeight([conv_channels, conv_channels, 1, 1])
        conv5 = _ConvWeight([conv_channels, 1, 3, 3])
        conv6 = _ConvWeight([conv_channels, conv_channels, 1, 1])
        setattr(self, "conv.0", conv0)
        setattr(self, "conv.2", conv2)
        setattr(self, "conv.3", conv3)
        setattr(self, "conv.5", conv5)
        setattr(self, "conv.6", conv6)
        self._conv_children = [conv0, conv2, conv3, conv5, conv6]

        self.out = Linear(conv_channels * freq, feat_out)

    def forward(self, op: builder.OpBuilder, x):
        # x: [B, T, input_size]
        x = op.Unsqueeze(x, [1])  # [B, 1, T, F]
        conv0, conv2, conv3, conv5, conv6 = self._conv_children

        # Stage 1: Conv2d(1 → C, stride 2) + Swish
        x = op.Conv(
            x,
            conv0.weight,
            conv0.bias,
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
        )
        x = _swish(op, x)

        # Stage 2: Depthwise(stride 2) + Pointwise + Swish
        x = op.Conv(
            x,
            conv2.weight,
            conv2.bias,
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            group=self._conv_channels,
        )
        x = op.Conv(x, conv3.weight, conv3.bias, kernel_shape=[1, 1])
        x = _swish(op, x)

        # Stage 3: Depthwise(stride 2) + Pointwise + Swish
        x = op.Conv(
            x,
            conv5.weight,
            conv5.bias,
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            group=self._conv_channels,
        )
        x = op.Conv(x, conv6.weight, conv6.bias, kernel_shape=[1, 1])
        x = _swish(op, x)

        # Reshape: [B, C, T', F'] → [B, T', C * F']
        x = op.Transpose(x, perm=[0, 2, 1, 3])
        x = op.Reshape(x, [0, 0, -1])

        # Linear projection to feat_out
        return self.out(op, x)


class MeanVarianceNorm(nn.Module):
    """Mean-variance normalization for audio features.

    Applies ``(x - mean) * invstd`` using learned global statistics.
    """

    def __init__(self, input_size: int):
        super().__init__()
        self.global_mean = nn.Parameter([input_size])
        self.global_invstd = nn.Parameter([input_size])

    def forward(self, op: builder.OpBuilder, x):
        x = op.Sub(x, self.global_mean)
        return op.Mul(x, self.global_invstd)


class T5RelativeAttentionBias(nn.Module):
    """T5-style relative position bias for attention.

    Computes pairwise relative position indices, shifts by max_distance,
    and gathers learned bias values per head.

    Output: ``[1, num_heads, seq_len, seq_len]``
    """

    def __init__(self, num_buckets: int, num_heads: int, max_distance: int):
        super().__init__()
        self.bias_values = Embedding(num_buckets, num_heads)
        self._max_distance = max_distance
        self._num_buckets = num_buckets

    def forward(self, op: builder.OpBuilder, seq_length):
        # seq_length: scalar tensor (int64)
        zero = op.Constant(value_int=0)
        one = op.Constant(value_int=1)
        positions = op.Range(zero, seq_length, one)  # [seq]

        # Pairwise relative positions: query_pos - key_pos
        q_pos = op.Unsqueeze(positions, [1])  # [seq, 1]
        k_pos = op.Unsqueeze(positions, [0])  # [1, seq]
        relative_pos = op.Sub(q_pos, k_pos)  # [seq, seq]

        # Shift and clip to valid bucket range
        shifted = op.Add(relative_pos, op.Constant(value_int=self._max_distance))
        clipped = op.Clip(
            shifted,
            op.Constant(value_int=0),
            op.Constant(value_int=self._num_buckets - 1),
        )

        # Gather bias values: [seq, seq] → [seq, seq, num_heads]
        bias = self.bias_values(op, clipped)

        # Rearrange to [1, num_heads, seq, seq]
        bias = op.Transpose(bias, perm=[2, 0, 1])
        return op.Unsqueeze(bias, [0])


class ConformerFeedForward(nn.Module):
    """Macaron-style feed-forward module with GLU activation.

    Structure: LayerNorm → GLULinear → Linear

    GLULinear splits its output in half and applies a gated activation:
    ``first_half * swish(second_half)``.
    """

    def __init__(self, d_model: int, d_inner: int):
        super().__init__()
        self.layer_norm = LayerNorm(d_model)
        glu = _GLULinear(d_model, d_inner)
        setattr(self, "net.0", glu)
        proj_out = Linear(d_inner, d_model)
        setattr(self, "net.2", proj_out)
        self._net_children = [glu, proj_out]

    def forward(self, op: builder.OpBuilder, x):
        x = self.layer_norm(op, x)

        glu, proj_out = self._net_children

        # GLU: Linear → split → gate
        x = glu.linear(op, x)  # [B, T, d_inner * 2]
        first, second = op.Split(x, axis=-1, num_outputs=2, _outputs=2)
        x = op.Mul(first, _swish(op, second))  # [B, T, d_inner]

        return proj_out(op, x)  # [B, T, d_model]


class ConformerConvModule(nn.Module):
    """Conformer convolution module.

    Structure (all Conv1d in ``[B, C, T]`` layout internally):
        LayerNorm → GLU-PointWise-Conv → Depthwise-Sep-Conv → Swish → PointWise-Conv
    """

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self._channels = channels
        self._kernel_size = kernel_size
        self.layer_norm = LayerNorm(channels)
        self.glu = _GLUPointWiseConv(channels)
        self.dw_sep_conv_1d = _DepthwiseSepConv(channels, kernel_size)
        self.ext_pw_conv_1d = _ConvWeight([channels, channels, 1])

    def forward(self, op: builder.OpBuilder, x):
        # x: [B, T, C]
        x = self.layer_norm(op, x)
        x = op.Transpose(x, perm=[0, 2, 1])  # [B, C, T]

        # GLU pointwise conv: [B, C, T] → [B, 2C, T] → split → gate
        glu_out = op.Conv(
            x,
            self.glu.ext_pw_conv_1d.weight,
            self.glu.ext_pw_conv_1d.bias,
            kernel_shape=[1],
        )  # [B, 2C, T]
        first, second = op.Split(glu_out, axis=1, num_outputs=2, _outputs=2)
        first = op.Add(first, self.glu.b1)
        second = op.Add(second, self.glu.b2)
        x = op.Mul(first, _swish(op, second))  # [B, C, T]

        # Depthwise separable conv
        x = op.Conv(
            x,
            self.dw_sep_conv_1d.dw_conv.weight,
            self.dw_sep_conv_1d.dw_conv.bias,
            kernel_shape=[self._kernel_size],
            pads=[self._kernel_size // 2, self._kernel_size // 2],
            group=self._channels,
        )
        x = op.Conv(
            x,
            self.dw_sep_conv_1d.pw_conv.weight,
            self.dw_sep_conv_1d.pw_conv.bias,
            kernel_shape=[1],
        )

        # Swish + final pointwise conv
        x = _swish(op, x)
        x = op.Conv(
            x,
            self.ext_pw_conv_1d.weight,
            self.ext_pw_conv_1d.bias,
            kernel_shape=[1],
        )

        return op.Transpose(x, perm=[0, 2, 1])  # [B, T, C]


class ConformerAttention(nn.Module):
    """Multi-head attention with relative position bias.

    Uses the ONNX Attention op (opset 23) with separate Q/K/V/O projections.
    The T5 relative bias is passed as ``attn_mask`` (attention bias) to the
    Attention op.
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self._num_heads = num_heads
        self._head_dim = d_model // num_heads
        self._scale = float(self._head_dim) ** -0.5
        self.linear_q = Linear(d_model, d_model)
        self.linear_k = Linear(d_model, d_model)
        self.linear_v = Linear(d_model, d_model)
        self.linear_out = Linear(d_model, d_model)

    def forward(self, op: builder.OpBuilder, x, relative_attention_bias):
        # x: [B, T, D], relative_attention_bias: [1, H, T, T]
        q = self.linear_q(op, x)
        k = self.linear_k(op, x)
        v = self.linear_v(op, x)

        # op.Attention expects [B, T, H*D_h] for Q/K/V and [1, H, T, T] for bias
        attn_output = op.Attention(
            q,
            k,
            v,
            relative_attention_bias,
            kv_num_heads=self._num_heads,
            q_num_heads=self._num_heads,
            scale=self._scale,
            _outputs=1,
        )

        return self.linear_out(op, attn_output)


class ConformerEncoderLayer(nn.Module):
    """Single Conformer encoder layer (Macaron structure).

    Forward::

        x += 0.5 * feed_forward_in(x)
        x += self_attn(layer_norm_att(x), relative_bias)
        x += conv(x)
        x += 0.5 * feed_forward_out(x)
        x = layer_norm(x)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_inner: int,
        kernel_size: int,
    ):
        super().__init__()
        self.feed_forward_in = ConformerFeedForward(d_model, d_inner)
        self.self_attn = ConformerAttention(d_model, num_heads)
        self.conv = ConformerConvModule(d_model, kernel_size)
        self.feed_forward_out = ConformerFeedForward(d_model, d_inner)
        self.layer_norm_att = LayerNorm(d_model)
        self.layer_norm = LayerNorm(d_model)

    def forward(self, op: builder.OpBuilder, x, relative_attention_bias):
        half = op.Constant(value_float=0.5)

        # Macaron feed-forward in
        x = op.Add(x, op.Mul(self.feed_forward_in(op, x), half))

        # Multi-head attention with pre-norm
        norm_x = self.layer_norm_att(op, x)
        x = op.Add(x, self.self_attn(op, norm_x, relative_attention_bias))

        # Convolution module
        x = op.Add(x, self.conv(op, x))

        # Macaron feed-forward out
        x = op.Add(x, op.Mul(self.feed_forward_out(op, x), half))

        return self.layer_norm(op, x)


class ConformerEncoder(nn.Module):
    """Conformer audio encoder.

    Combines mean-variance normalization, conv subsampling, relative
    attention bias, and a stack of Conformer encoder layers.

    Input:  ``[batch, time, input_size]``  (e.g., 80-dim mel spectrogram)
    Output: ``[batch, time // 8, attention_dim]``
    """

    def __init__(
        self,
        input_size: int = 80,
        attention_dim: int = 1024,
        attention_heads: int = 16,
        num_blocks: int = 24,
        linear_units: int = 1536,
        kernel_size: int = 3,
        conv_channels: int = 1024,
        t5_bias_max_distance: int = 500,
    ):
        super().__init__()
        num_buckets = t5_bias_max_distance * 2

        self.embed = NeMoConvSubsampling(input_size, conv_channels, attention_dim)
        self.encoder_embedding = MeanVarianceNorm(input_size)
        self.relative_attention_bias_layer = T5RelativeAttentionBias(
            num_buckets,
            attention_heads,
            t5_bias_max_distance,
        )

        self.encoders = []
        for i in range(num_blocks):
            layer = ConformerEncoderLayer(
                attention_dim,
                attention_heads,
                linear_units,
                kernel_size,
            )
            setattr(self, f"encoders.{i}", layer)
            self.encoders.append(layer)

    def forward(self, op: builder.OpBuilder, audio_features):
        # audio_features: [B, T, input_size]
        x = self.encoder_embedding(op, audio_features)
        x = self.embed(op, x)  # [B, T', attention_dim]

        # Compute relative attention bias from subsampled sequence length
        seq_length = op.Gather(op.Shape(x), 1)
        rel_bias = self.relative_attention_bias_layer(op, seq_length)

        for layer in self.encoders:
            x = layer(op, x, rel_bias)

        return x
