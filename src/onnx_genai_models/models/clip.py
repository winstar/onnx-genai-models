# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""CLIP vision model for standalone image feature extraction."""

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._activations import ACT2FN
from onnx_genai_models.components._common import Embedding, LayerNorm, Linear
from onnx_genai_models.components._encoder import EncoderAttention


class _CLIPVisionEmbeddings(nn.Module):
    """CLIP vision embeddings: Conv2d patch + CLS token + position embeddings."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        hidden_size = config.hidden_size
        patch_size = config.patch_size
        image_size = config.image_size

        self.class_embedding = nn.Parameter((hidden_size,))
        self.patch_embedding = _Conv2d(
            config.num_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )
        num_patches = (image_size // patch_size) ** 2
        self.position_embedding = Embedding(num_patches + 1, hidden_size)

    def forward(self, op: builder.OpBuilder, pixel_values):
        patch_embeds = self.patch_embedding(op, pixel_values)
        batch_size = op.Shape(pixel_values, start=0, end=1)

        cls_tokens = op.Unsqueeze(self.class_embedding, [0, 0])
        cls_tokens = op.Expand(
            cls_tokens, op.Concat(batch_size, [1], [self.class_embedding.shape[0]], axis=0)
        )
        embeddings = op.Concat(cls_tokens, patch_embeds, axis=1)

        seq_len = op.Shape(embeddings, start=1, end=2)
        position_ids = op.Range(op.Constant(value_int=0), seq_len, op.Constant(value_int=1))
        position_ids = op.Cast(position_ids, to=7)
        position_ids = op.Unsqueeze(position_ids, [0])
        embeddings = op.Add(embeddings, self.position_embedding(op, position_ids))
        return embeddings


class _Conv2d(nn.Module):
    """Simple 2D convolution for patch embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
    ):
        super().__init__()
        self.weight = nn.Parameter((out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter((out_channels,))
        self._kernel_size = kernel_size
        self._stride = stride

    def forward(self, op: builder.OpBuilder, x):
        # Conv2d: [batch, channels, H, W] -> [batch, out_channels, H', W']
        conv_out = op.Conv(
            x,
            self.weight,
            self.bias,
            kernel_shape=[self._kernel_size, self._kernel_size],
            strides=[self._stride, self._stride],
        )
        # Reshape [batch, out_channels, H', W'] -> [batch, num_patches, out_channels]
        batch_size = op.Shape(conv_out, start=0, end=1)
        out_channels = op.Shape(conv_out, start=1, end=2)
        # Flatten spatial dims
        conv_out = op.Reshape(conv_out, op.Concat(batch_size, out_channels, [-1], axis=0))
        # Transpose to [batch, num_patches, channels]
        conv_out = op.Transpose(conv_out, perm=[0, 2, 1])
        return conv_out


class _CLIPVisionEncoderLayer(nn.Module):
    """CLIP vision encoder layer: pre-norm with LayerNorm."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.self_attn = EncoderAttention(config.hidden_size, config.num_attention_heads)
        self.layer_norm1 = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _CLIPMLP(config)
        self.layer_norm2 = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, op: builder.OpBuilder, hidden_states):
        residual = hidden_states
        hidden_states = self.layer_norm1(op, hidden_states)
        hidden_states = self.self_attn(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.layer_norm2(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)
        return hidden_states


class _CLIPMLP(nn.Module):
    """CLIP MLP: fc1 → act → fc2."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.fc1 = Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = Linear(config.intermediate_size, config.hidden_size)
        self._act_fn = ACT2FN[config.hidden_act or "quick_gelu"]

    def forward(self, op: builder.OpBuilder, hidden_states):
        hidden_states = self.fc1(op, hidden_states)
        hidden_states = self._act_fn(op, hidden_states)
        return self.fc2(op, hidden_states)


class CLIPVisionModel(nn.Module):
    """CLIP vision model for standalone image feature extraction.

    Outputs last_hidden_state from the vision encoder.
    """

    default_task = "image-classification"
    category = "vision"

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embeddings = _CLIPVisionEmbeddings(config)
        self.encoder = nn.ModuleList(
            [_CLIPVisionEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.pre_layrnorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_layernorm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, op: builder.OpBuilder, pixel_values):
        hidden_states = self.embeddings(op, pixel_values)
        hidden_states = self.pre_layrnorm(op, hidden_states)

        for layer in self.encoder:
            hidden_states = layer(op, hidden_states)

        hidden_states = self.post_layernorm(op, hidden_states)
        return hidden_states

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        new_state_dict = {}
        for name, tensor in state_dict.items():
            new_name = _rename_clip_vision_weight(name)
            if new_name is not None:
                new_state_dict[new_name] = tensor
        return new_state_dict


# ---------------------------------------------------------------------------
# Weight name mapping
# ---------------------------------------------------------------------------

_CLIP_LAYER_RENAMES = {
    "self_attn.q_proj.": "self_attn.q_proj.",
    "self_attn.k_proj.": "self_attn.k_proj.",
    "self_attn.v_proj.": "self_attn.v_proj.",
    "self_attn.out_proj.": "self_attn.o_proj.",
}


def _rename_clip_vision_weight(name: str) -> str | None:
    """Rename a HF CLIP vision weight to our naming convention."""
    # Strip various prefixes
    for prefix in ("vision_model.", "clip.vision_model.", "model.vision_model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break

    # Skip text model and projection weights
    if name.startswith(
        ("text_model.", "text_projection.", "visual_projection.", "logit_scale")
    ):
        return None

    # Embeddings
    if name.startswith("embeddings."):
        return name

    # Pre/post layer norm
    if name.startswith("pre_layrnorm.") or name.startswith("post_layernorm."):
        return name

    # Encoder layers
    if name.startswith("encoder.layers."):
        parts = name.split(".", 3)  # encoder, layers, idx, remainder
        if len(parts) < 4:
            return None
        layer_idx = parts[2]
        remainder = parts[3]

        for old, new in _CLIP_LAYER_RENAMES.items():
            if remainder.startswith(old):
                suffix = remainder[len(old) :]
                return f"encoder.{layer_idx}.{new}{suffix}"

        # layer_norm1, layer_norm2, mlp pass through
        remainder_new = remainder
        return f"encoder.{layer_idx}.{remainder_new}"

    return None
