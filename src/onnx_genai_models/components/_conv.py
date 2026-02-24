# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Convolution building blocks."""

from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder


class Conv2d(nn.Module):
    """2D convolution with bias.

    Matches ``torch.nn.Conv2d`` with ``bias=True``.  The default ``padding=0``
    follows PyTorch convention; callers should specify padding explicitly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ):
        super().__init__()
        self.weight = nn.Parameter(
            (out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter((out_channels,))
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._groups = groups

    def forward(self, op: builder.OpBuilder, x):
        p = self._padding
        return op.Conv(
            x,
            self.weight,
            self.bias,
            kernel_shape=[self._kernel_size, self._kernel_size],
            strides=[self._stride, self._stride],
            pads=[p, p, p, p],
            group=self._groups,
        )
