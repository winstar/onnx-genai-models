"""Multimodal components for bridging vision and text models.

Provides modules for connecting vision encoder outputs to text model inputs:
- MultiModalProjector: Projects vision features to text embedding space
  (RMSNorm → spatial pooling → linear projection)
- InputMixer: Merges vision embeddings into text embeddings at
  placeholder token positions
"""
from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models.components._rms_norm import RMSNorm


class MultiModalProjector(nn.Module):
    """Projects vision features to text embedding dimension.

    Follows Gemma3 pattern: RMSNorm → AvgPool (spatial reduction) → Linear.
    """

    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        pool_kernel: int = 2,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.norm = RMSNorm(vision_hidden_size, eps=eps)
        self.pool_kernel = pool_kernel
        self.projection = nn.Parameter(
            [vision_hidden_size, text_hidden_size], name="weight"
        )

    def forward(self, op: builder.OpBuilder, vision_features):
        # vision_features: [batch, num_patches, vision_hidden_size]
        hidden = self.norm(op, vision_features)

        # Spatial average pooling along the patch dimension
        if self.pool_kernel > 1:
            # Transpose to [batch, hidden, patches] for AveragePool
            hidden = op.Transpose(hidden, perm=[0, 2, 1])
            hidden = op.AveragePool(
                hidden,
                kernel_shape=[self.pool_kernel],
                strides=[self.pool_kernel],
            )
            # Back to [batch, patches_pooled, hidden]
            hidden = op.Transpose(hidden, perm=[0, 2, 1])

        # Linear projection: vision_hidden → text_hidden
        projected = op.MatMul(hidden, self.projection)
        return projected


class InputMixer(nn.Module):
    """Merges vision embeddings into text embeddings at placeholder positions.

    Replaces image_token_id positions in text embeddings with projected
    vision embeddings using scatter-like operations.
    """

    def __init__(self, image_token_id: int):
        super().__init__()
        self.image_token_id = image_token_id

    def forward(
        self,
        op: builder.OpBuilder,
        text_embeddings,
        vision_embeddings,
        input_ids,
    ):
        # text_embeddings: [batch, text_seq, hidden]
        # vision_embeddings: [batch, vision_seq, hidden]
        # input_ids: [batch, text_seq]

        # Create mask where input_ids == image_token_id
        token_id = op.Constant(value_int=self.image_token_id)
        mask = op.Equal(input_ids, token_id)  # [batch, text_seq]
        # Expand mask to [batch, text_seq, 1] for broadcasting
        mask_expanded = op.Unsqueeze(mask, [-1])

        # Create full-size vision tensor at text positions
        # Use cumulative sum of mask to index into vision_embeddings
        mask_int = op.Cast(mask, to=7)  # INT64
        # cumsum along seq dim gives position indices into vision embeddings
        cumsum = op.CumSum(mask_int, op.Constant(value_int=1))
        # Subtract 1 for 0-based indexing, clamp to 0
        indices = op.Sub(cumsum, op.Constant(value_int=1))
        indices = op.Clip(indices, op.Constant(value_int=0))

        # Gather vision embeddings at computed indices
        # indices: [batch, text_seq], vision_embeddings: [batch, vision_seq, hidden]
        # Unsqueeze for GatherElements: [batch, text_seq, 1] broadcast to [batch, text_seq, hidden]
        indices_3d = op.Unsqueeze(indices, [-1])
        hidden_dim = op.Gather(op.Shape(vision_embeddings), [2], axis=0)
        ones_shape = op.Concat(
            op.Constant(value_ints=[1, 1]),
            hidden_dim,
            axis=0,
        )
        ones = op.Expand(indices_3d, ones_shape)
        scattered_vision = op.GatherElements(vision_embeddings, ones, axis=1)

        # Mix: where mask, use vision; else use text
        mixed = op.Where(mask_expanded, scattered_vision, text_embeddings)
        return mixed
