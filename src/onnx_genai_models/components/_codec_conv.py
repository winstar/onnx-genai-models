# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Convolution and activation components for the Qwen3-TTS codec tokenizer.

Implements causal convolutions, transposed convolutions, ConvNeXt blocks,
SnakeBeta activation, and the decoder upsampling/residual blocks used by
``Qwen3TTSTokenizerV2Decoder``.

All causal convolutions use explicit left-padding so that each output
sample depends only on current and past inputs.
"""

from __future__ import annotations

from onnxscript import nn

from onnxscript._internal import builder
from onnx_genai_models.components._common import LayerNorm, Linear


# ---------------------------------------------------------------------------
# Utility: Causal Convolutions
# ---------------------------------------------------------------------------


class CausalConv1d(nn.Module):
    """1-D causal convolution with left-padding.

    Pads the input on the left by ``(kernel_size - 1) * dilation`` so the
    output length equals the input length and the convolution is causal.

    Parameters:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Convolution kernel size.
        dilation: Dilation factor (default 1).
        bias: Whether to include a bias term.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self._kernel_size = kernel_size
        self._dilation = dilation
        # HF weight name: conv.weight / conv.bias
        self.conv = _Conv1dParams(in_channels, out_channels, kernel_size, bias)

    def forward(self, op: builder.OpBuilder, x):
        """Forward pass.

        Args:
            x: (B, C_in, T) input tensor.

        Returns:
            (B, C_out, T) — same temporal length as input.
        """
        pad_left = (self._kernel_size - 1) * self._dilation
        if pad_left > 0:
            # Pad on the left only: pads = [0,0, pad_left,0, 0,0]
            # dims: batch(0,0), channel(0,0), time(pad_left, 0)
            pads = [0, 0, pad_left, 0, 0, 0]
            x = op.Pad(x, op.Constant(value_ints=pads), mode="constant")

        if self.conv.bias is not None:
            return op.Conv(
                x, self.conv.weight, self.conv.bias,
                kernel_shape=[self._kernel_size],
                strides=[1],
                dilations=[self._dilation],
                pads=[0, 0],
            )
        return op.Conv(
            x, self.conv.weight,
            kernel_shape=[self._kernel_size],
            strides=[1],
            dilations=[self._dilation],
            pads=[0, 0],
        )


class CausalTransConv1d(nn.Module):
    """1-D causal transposed convolution (upsampling).

    Uses ``ConvTranspose`` then trims ``(kernel_size - stride)`` samples
    from the right to maintain causality.

    Parameters:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Kernel size.
        stride: Upsampling factor.
        bias: Whether to include a bias term.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        bias: bool = True,
    ):
        super().__init__()
        self._trim_right = kernel_size - stride
        # HF weight name: conv.weight / conv.bias
        self.conv = _TransConv1dParams(
            in_channels, out_channels, kernel_size, stride, bias
        )

    def forward(self, op: builder.OpBuilder, x):
        """Upsample input.

        Args:
            x: (B, C_in, T).

        Returns:
            (B, C_out, T * stride).
        """
        if self.conv.bias is not None:
            y = op.ConvTranspose(
                x, self.conv.weight, self.conv.bias,
                kernel_shape=[self.conv._kernel_size],
                strides=[self.conv._stride],
            )
        else:
            y = op.ConvTranspose(
                x, self.conv.weight,
                kernel_shape=[self.conv._kernel_size],
                strides=[self.conv._stride],
            )
        # Trim right to restore causality
        if self._trim_right > 0:
            y = op.Slice(
                y,
                op.Constant(value_ints=[0]),
                op.Constant(value_ints=[-self._trim_right]),
                op.Constant(value_ints=[2]),  # axis=2 (time)
            )
        return y


# ---------------------------------------------------------------------------
# Parameter holders (match HF weight name structure)
# ---------------------------------------------------------------------------


class _Conv1dParams(nn.Module):
    """Holds Conv1d weight/bias parameters."""

    def __init__(
        self, in_ch: int, out_ch: int, kernel: int, bias: bool = True
    ):
        super().__init__()
        self.weight = nn.Parameter([out_ch, in_ch, kernel])
        self.bias = nn.Parameter([out_ch]) if bias else None


class _TransConv1dParams(nn.Module):
    """Holds ConvTranspose1d weight/bias parameters."""

    def __init__(
        self, in_ch: int, out_ch: int, kernel: int, stride: int,
        bias: bool = True,
    ):
        super().__init__()
        self._kernel_size = kernel
        self._stride = stride
        # ConvTranspose weight shape: (in_ch, out_ch, kernel)
        self.weight = nn.Parameter([in_ch, out_ch, kernel])
        self.bias = nn.Parameter([out_ch]) if bias else None


# ---------------------------------------------------------------------------
# Activation: SnakeBeta
# ---------------------------------------------------------------------------


class SnakeBeta(nn.Module):
    """SnakeBeta activation: ``x + (1/β) * sin²(α * x)``.

    ``α`` and ``β`` are per-channel learnable parameters (stored as log
    values and exponentiated at forward time).

    HF class: ``SnakeBeta`` in qwen_tts.

    Parameters:
        channels: Number of channels.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter([channels])
        self.beta = nn.Parameter([channels])

    def forward(self, op: builder.OpBuilder, x):
        """Apply SnakeBeta activation.

        Args:
            x: (B, C, T) input.

        Returns:
            (B, C, T) activated output.
        """
        # Reshape params to (1, C, 1) for broadcasting
        alpha = op.Exp(op.Unsqueeze(op.Unsqueeze(self.alpha, [0]), [-1]))
        beta = op.Exp(op.Unsqueeze(op.Unsqueeze(self.beta, [0]), [-1]))

        # sin²(α * x)
        sin_val = op.Sin(op.Mul(x, alpha))
        sin_sq = op.Mul(sin_val, sin_val)

        # x + (1 / (β + ε)) * sin²(α * x)
        eps = op.Constant(value_float=1e-9)
        inv_beta = op.Div(
            op.Constant(value_float=1.0), op.Add(beta, eps)
        )
        return op.Add(x, op.Mul(inv_beta, sin_sq))


# ---------------------------------------------------------------------------
# LayerScale
# ---------------------------------------------------------------------------


class LayerScale(nn.Module):
    """Learnable per-channel scale factor.

    Applied element-wise: ``output = scale * input``.

    HF class: ``Qwen3TTSTokenizerV2DecoderLayerScale`` in qwen_tts.

    Parameters:
        dim: Number of channels/features.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter([dim])

    def forward(self, op: builder.OpBuilder, x):
        """Apply learned scale.

        Args:
            x: (..., dim) or (B, dim, T) tensor.

        Returns:
            Scaled tensor, same shape.
        """
        return op.Mul(x, self.scale)


# ---------------------------------------------------------------------------
# ConvNeXt Block
# ---------------------------------------------------------------------------


class ConvNeXtBlock(nn.Module):
    """ConvNeXt-style block: depthwise conv → norm → expand → GELU → contract.

    Used in the decoder's upsample stage.

    HF class: ``Qwen3TTSTokenizerV2ConvNeXtBlock`` in qwen_tts.

    Parameters:
        dim: Number of channels.
        kernel_size: Depthwise conv kernel (default 7).
        expansion: MLP expansion factor (default 4).
    """

    def __init__(
        self, dim: int, kernel_size: int = 7, expansion: int = 4
    ):
        super().__init__()
        self._kernel_size = kernel_size
        # Depthwise causal convolution (groups=dim)
        self.dwconv = _DepthwiseConv1dParams(dim, kernel_size)
        # LayerNorm (channels-last)
        self.norm = LayerNorm(dim)
        # Pointwise expansion/contraction
        self.pwconv1 = Linear(dim, dim * expansion, bias=True)
        self.pwconv2 = Linear(dim * expansion, dim, bias=True)
        # Gamma scale
        self.gamma = nn.Parameter([dim])

    def forward(self, op: builder.OpBuilder, x):
        """Forward pass with residual connection.

        Args:
            x: (B, C, T) channels-first input.

        Returns:
            (B, C, T) output.
        """
        residual = x

        # Causal depthwise conv: left-pad then conv
        pad_left = self._kernel_size - 1
        h = op.Pad(
            x,
            op.Constant(value_ints=[0, 0, pad_left, 0, 0, 0]),
            mode="constant",
        )
        h = op.Conv(
            h, self.dwconv.weight, self.dwconv.bias,
            kernel_shape=[self._kernel_size],
            strides=[1],
            pads=[0, 0],
            group=self.dwconv._dim,
        )

        # Channels-last for norm + MLP: (B, C, T) → (B, T, C)
        h = op.Transpose(h, perm=[0, 2, 1])
        h = self.norm(op, h)
        h = self.pwconv1(op, h)
        h = op.Gelu(h)
        h = self.pwconv2(op, h)

        # Gamma scale: (B, T, C) * (C,) → (B, T, C)
        h = op.Mul(h, self.gamma)

        # Back to channels-first: (B, T, C) → (B, C, T)
        h = op.Transpose(h, perm=[0, 2, 1])

        return op.Add(residual, h)


class _DepthwiseConv1dParams(nn.Module):
    """Holds depthwise Conv1d parameters (groups=dim)."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self._dim = dim
        # Depthwise: (dim, 1, kernel_size)
        self.conv = _Conv1dParams(1, dim, kernel_size, bias=True)

    @property
    def weight(self):
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias


# ---------------------------------------------------------------------------
# Decoder Residual Unit
# ---------------------------------------------------------------------------


class DecoderResidualUnit(nn.Module):
    """Residual unit: SnakeBeta → CausalConv(k=7) → SnakeBeta → Conv1d(k=1).

    HF class: ``Qwen3TTSTokenizerV2DecoderDecoderResidualUnit`` in qwen_tts.

    Parameters:
        dim: Number of channels.
        dilation: Dilation for the first convolution.
    """

    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, kernel_size=1)

    def forward(self, op: builder.OpBuilder, x):
        """Forward with residual.

        Args:
            x: (B, C, T).

        Returns:
            (B, C, T).
        """
        h = self.act1(op, x)
        h = self.conv1(op, h)
        h = self.act2(op, h)
        h = self.conv2(op, h)
        return op.Add(x, h)


# ---------------------------------------------------------------------------
# Decoder Block (upsample + residual units)
# ---------------------------------------------------------------------------


class DecoderBlock(nn.Module):
    """Decoder block: SnakeBeta → CausalTransConv → 3× ResidualUnit.

    Each block halves the channel dimension and upsamples the time
    dimension by ``upsample_rate``.

    HF class: ``Qwen3TTSTokenizerV2DecoderDecoderBlock`` in qwen_tts.

    Parameters:
        in_dim: Input channels.
        out_dim: Output channels (typically in_dim // 2).
        upsample_rate: Temporal upsampling factor.
    """

    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int):
        super().__init__()
        # block.0: SnakeBeta
        # block.1: CausalTransConv (upsample)
        # block.2,3,4: ResidualUnits with dilation 1, 3, 9
        self.block = nn.ModuleList([
            SnakeBeta(in_dim),
            CausalTransConv1d(
                in_dim, out_dim,
                kernel_size=2 * upsample_rate,
                stride=upsample_rate,
            ),
            DecoderResidualUnit(out_dim, dilation=1),
            DecoderResidualUnit(out_dim, dilation=3),
            DecoderResidualUnit(out_dim, dilation=9),
        ])

    def forward(self, op: builder.OpBuilder, x):
        """Upsample and refine.

        Args:
            x: (B, in_dim, T).

        Returns:
            (B, out_dim, T * upsample_rate).
        """
        for module in self.block:
            x = module(op, x)
        return x
