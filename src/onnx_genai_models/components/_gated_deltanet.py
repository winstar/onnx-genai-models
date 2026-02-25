# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet: linear attention component for Qwen3.5 hybrid models.

The Gated DeltaNet is a state-space-inspired linear attention mechanism
that alternates with standard full attention layers. It maintains a
fixed-size recurrent state (instead of a growing KV cache) for O(1)
memory per token during decoding.

Architecture per layer:
    1. Linear projections → Q, K, V, z (gate), b (forget), a (decay)
    2. Causal depthwise Conv1D (kernel=4) with SiLU activation
    3. L2-normalize Q and K
    4. Compute decay: g = -exp(A_log) * softplus(a + dt_bias)
    5. Compute forget: beta = sigmoid(b)
    6. Delta rule recurrence (chunk or single-step)
    7. Gated RMSNorm: output = norm(attn_out) * silu(z)
    8. Output projection

State carried across steps:
    - conv_state: (batch, conv_dim, kernel_size-1) — sliding conv window
    - recurrent_state: (batch, num_v_heads, k_dim, v_dim) — matrix accumulator
"""

from __future__ import annotations

from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._common import INT64_MAX, Linear
from onnx_genai_models.components._rms_norm import GatedRMSNorm


class _DepthwiseConv1d(nn.Module):
    """Depthwise 1D convolution (no bias).

    Wraps a single ``weight`` parameter so that HuggingFace weight names
    (``conv1d.weight``) automatically align with ONNX initializer names.
    """

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.weight = nn.Parameter([channels, 1, kernel_size])
        self._kernel_size = kernel_size
        self._channels = channels

    def forward(self, op: builder.OpBuilder, x):
        # x: [batch, channels, seq_len]
        return op.Conv(
            x,
            self.weight,
            kernel_shape=[self._kernel_size],
            strides=[1],
            pads=[0, 0],
            group=self._channels,
        )


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet linear attention layer.

    This component implements the recurrent (single-token decode) path
    and the chunk-based (prefill) path for the delta rule attention.
    For ONNX export, both paths are unified: the model processes the
    full input sequence, updating conv and recurrent states.

    The recurrent state replaces the KV cache for these layers.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads or 48
        self.num_k_heads = config.linear_num_key_heads or 16
        self.head_k_dim = config.linear_key_head_dim or 128
        self.head_v_dim = config.linear_value_head_dim or 128
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        # QKV projection (fused: Q, K, V in one linear)
        self.in_proj_qkv = Linear(
            self.hidden_size,
            self.key_dim * 2 + self.value_dim,
            bias=False,
        )
        # Gating projection (z for silu gating in output norm)
        self.in_proj_z = Linear(self.hidden_size, self.value_dim, bias=False)
        # Beta projection (forget gate)
        self.in_proj_b = Linear(self.hidden_size, self.num_v_heads, bias=False)
        # Alpha projection (decay control)
        self.in_proj_a = Linear(self.hidden_size, self.num_v_heads, bias=False)

        # Causal depthwise Conv1D
        self.conv1d = _DepthwiseConv1d(self.conv_dim, self.conv_kernel_size)

        # Learnable parameters for decay computation
        # dt_bias: (num_v_heads,) — time-step bias
        self.dt_bias = nn.Parameter([self.num_v_heads])
        # A_log: (num_v_heads,) — log of state matrix diagonal
        self.A_log = nn.Parameter([self.num_v_heads])

        # Gated output normalization
        self.norm = GatedRMSNorm(self.head_v_dim, eps=config.rms_norm_eps)

        # Output projection
        self.out_proj = Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        op: builder.OpBuilder,
        hidden_states,
        conv_state,
        recurrent_state,
    ):
        """Forward pass for the Gated DeltaNet layer.

        Implements the single-token recurrent decode path. For prefill,
        a loop or Scan over the sequence would be needed; the current
        implementation processes one token at a time.

        Args:
            op: ONNX op builder.
            hidden_states: (batch, 1, hidden_size) — single token input.
            conv_state: (batch, conv_dim, kernel_size-1) — carry state.
            recurrent_state: (batch, num_v_heads, k_dim, v_dim) — carry state.

        Returns:
            output: (batch, 1, hidden_size)
            new_conv_state: (batch, conv_dim, kernel_size-1)
            new_recurrent_state: (batch, num_v_heads, k_dim, v_dim)
        """
        # --- Step 1: Projections ---
        # mixed_qkv: (batch, 1, key_dim*2 + value_dim)
        mixed_qkv = self.in_proj_qkv(op, hidden_states)
        # z: (batch, 1, value_dim)
        z = self.in_proj_z(op, hidden_states)
        # b: (batch, 1, num_v_heads)
        b = self.in_proj_b(op, hidden_states)
        # a: (batch, 1, num_v_heads)
        a = self.in_proj_a(op, hidden_states)

        # --- Step 2: Causal Conv1D update ---
        # Transpose mixed_qkv for conv: (batch, conv_dim, 1)
        mixed_qkv_t = op.Transpose(mixed_qkv, perm=[0, 2, 1])

        # Concatenate conv_state and new token: (batch, conv_dim, kernel_size)
        conv_input = op.Concat(conv_state, mixed_qkv_t, axis=2)

        # Update conv state: keep last (kernel_size-1) positions
        # new_conv_state: (batch, conv_dim, kernel_size-1)
        # conv_input is (batch, conv_dim, kernel_size)
        # We want positions [1:] → (batch, conv_dim, kernel_size-1)
        new_conv_state = op.Slice(
            conv_input,
            op.Constant(value_ints=[1]),
            op.Constant(value_ints=[INT64_MAX]),
            op.Constant(value_ints=[2]),
        )

        # Apply depthwise conv: weight is (conv_dim, 1, kernel_size)
        # conv_input: (batch, conv_dim, kernel_size) → pad=0, no need for padding
        conv_out = self.conv1d(op, conv_input)
        # conv_out: (batch, conv_dim, 1) — single output position

        # Apply SiLU activation
        conv_out = op.Mul(conv_out, op.Sigmoid(conv_out))

        # Transpose back: (batch, 1, conv_dim)
        conv_out = op.Transpose(conv_out, perm=[0, 2, 1])

        # --- Step 3: Split into Q, K, V ---
        query, key, value = op.Split(
            conv_out,
            op.Constant(value_ints=[self.key_dim, self.key_dim, self.value_dim]),
            axis=-1,
            _outputs=3,
        )

        # --- Step 4: Reshape to head dimensions ---
        batch_dim = op.Shape(hidden_states, start=0, end=1)
        seq_dim = op.Shape(hidden_states, start=1, end=2)

        # query, key: (batch, 1, num_k_heads, head_k_dim)
        qk_shape = op.Concat(
            batch_dim,
            seq_dim,
            op.Constant(value_ints=[self.num_k_heads]),
            op.Constant(value_ints=[self.head_k_dim]),
            axis=0,
        )
        query = op.Reshape(query, qk_shape)
        key = op.Reshape(key, qk_shape)

        # value: (batch, 1, num_v_heads, head_v_dim)
        v_shape = op.Concat(
            batch_dim,
            seq_dim,
            op.Constant(value_ints=[self.num_v_heads]),
            op.Constant(value_ints=[self.head_v_dim]),
            axis=0,
        )
        value = op.Reshape(value, v_shape)

        # z: (batch, 1, num_v_heads, head_v_dim) for gated norm
        z = op.Reshape(z, v_shape)

        # --- Step 5: L2 normalize Q and K ---
        query = _l2_normalize(op, query)
        key = _l2_normalize(op, key)

        # Scale query by 1/sqrt(head_k_dim) to match the delta-rule convention
        scale = 1.0 / (self.head_k_dim**0.5)
        query = op.Mul(query, scale)

        # --- Step 6: Compute gating parameters ---
        # beta = sigmoid(b): forget gate, (batch, 1, num_v_heads)
        beta = op.Sigmoid(b)

        # g = -exp(A_log) * softplus(a + dt_bias)
        # A_log, dt_bias: (num_v_heads,)
        a_plus_dt = op.Add(a, self.dt_bias)
        # softplus(x) = log(1 + exp(x))
        softplus_val = op.Log(op.Add(op.Exp(a_plus_dt), 1.0))
        neg_a = op.Neg(op.Exp(op.Cast(self.A_log, to=1)))  # float32
        g = op.Mul(neg_a, softplus_val)

        # --- Step 7: Expand K heads to match V heads (if GQA) ---
        kv_groups = self.num_v_heads // self.num_k_heads
        if kv_groups > 1:
            # repeat_interleave Q, K to match num_v_heads
            query = _repeat_interleave_heads(op, query, kv_groups, self.num_v_heads)
            key = _repeat_interleave_heads(op, key, kv_groups, self.num_v_heads)

        # --- Step 8: Recurrent delta rule (single token) ---
        # recurrent_state: (batch, num_v_heads, k_dim, v_dim)
        # For a single token:
        #   state = state * exp(g) + k ⊗ (v - state·k) * beta
        #   output = state · q

        # Squeeze seq dim for single-token: (batch, num_v_heads, head_k_dim)
        q_t = op.Squeeze(query, [1])
        k_t = op.Squeeze(key, [1])
        v_t = op.Squeeze(value, [1])
        beta_t = op.Squeeze(beta, [1])  # (batch, num_v_heads)
        g_t = op.Squeeze(g, [1])  # (batch, num_v_heads)

        # Decay the recurrent state: state * exp(g)
        # g: (batch, num_v_heads) → (batch, num_v_heads, 1, 1)
        g_exp = op.Exp(op.Unsqueeze(op.Unsqueeze(g_t, [-1]), [-1]))
        decayed_state = op.Mul(recurrent_state, g_exp)

        # Retrieve from state: state · k → (batch, num_v_heads, v_dim)
        # k_t: (batch, num_v_heads, k_dim) → (batch, num_v_heads, k_dim, 1)
        k_t_col = op.Unsqueeze(k_t, [-1])
        # state · k: (batch, heads, k_dim, v_dim) x (batch, heads, k_dim, 1)
        # → sum over k_dim → (batch, heads, 1, v_dim) → squeeze
        kv_retrieval = op.Squeeze(
            op.MatMul(
                op.Transpose(decayed_state, perm=[0, 1, 3, 2]),
                k_t_col,
            ),
            [-1],
        )
        # kv_retrieval: (batch, num_v_heads, v_dim)

        # Delta: (v - state·k) * beta
        delta = op.Sub(v_t, kv_retrieval)
        beta_expanded = op.Unsqueeze(beta_t, [-1])  # (batch, heads, 1)
        delta = op.Mul(delta, beta_expanded)

        # Update state: state + k ⊗ delta
        # outer product: (batch, heads, k_dim, 1) x (batch, heads, 1, v_dim)
        delta_row = op.Unsqueeze(delta, [-2])  # (batch, heads, 1, v_dim)
        outer = op.MatMul(k_t_col, delta_row)  # (batch, heads, k_dim, v_dim)
        new_recurrent_state = op.Add(decayed_state, outer)

        # Compute output: state · q → (batch, num_v_heads, v_dim)
        q_t_col = op.Unsqueeze(q_t, [-1])  # (batch, heads, k_dim, 1)
        output_per_head = op.Squeeze(
            op.MatMul(
                op.Transpose(new_recurrent_state, perm=[0, 1, 3, 2]),
                q_t_col,
            ),
            [-1],
        )
        # output_per_head: (batch, num_v_heads, head_v_dim)

        # --- Step 9: Gated RMSNorm ---
        # Squeeze z seq dim: (batch, num_v_heads, head_v_dim)
        z_squeezed = op.Squeeze(z, [1])

        # Reshape for norm: (batch * num_v_heads, head_v_dim)
        batch_times_heads = op.Mul(
            batch_dim,
            op.Constant(value_ints=[self.num_v_heads]),
        )
        flat_shape = op.Concat(
            op.Reshape(batch_times_heads, op.Constant(value_ints=[1])),
            op.Constant(value_ints=[self.head_v_dim]),
            axis=0,
        )
        output_flat = op.Reshape(output_per_head, flat_shape)
        z_flat = op.Reshape(z_squeezed, flat_shape)

        # Apply gated RMSNorm: norm(output) * silu(z)
        normed = self.norm(op, output_flat, z_flat)

        # --- Step 10: Reshape and output projection ---
        # (batch * num_v_heads, head_v_dim) → (batch, 1, value_dim)
        out_shape = op.Concat(
            batch_dim,
            op.Constant(value_ints=[1]),
            op.Constant(value_ints=[self.value_dim]),
            axis=0,
        )
        output_3d = op.Reshape(normed, out_shape)
        output = self.out_proj(op, output_3d)

        return output, new_conv_state, new_recurrent_state


def _l2_normalize(op: builder.OpBuilder, x, eps: float = 1e-6):
    """L2 normalize along the last dimension.

    Computes x / sqrt(sum(x^2, dim=-1) + eps), matching the FLA library's
    l2norm used in Gated DeltaNet for Q and K normalization.
    """
    sq = op.Mul(x, x)
    sq_sum = op.ReduceSum(sq, [-1], keepdims=True)
    inv_norm = op.Reciprocal(op.Sqrt(op.Add(sq_sum, eps)))
    return op.Mul(x, inv_norm)


def _repeat_interleave_heads(
    op: builder.OpBuilder,
    x,
    repeats: int,
    target_heads: int,
):
    """Repeat heads for GQA: expand K heads to match V heads.

    x: (batch, seq, num_k_heads, head_dim) → (batch, seq, num_v_heads, head_dim)
    """
    # Unsqueeze: (batch, seq, num_k_heads, 1, head_dim)
    expanded = op.Unsqueeze(x, [3])
    # Expand: repeat along dim 3
    # Use Tile or Expand
    ones = [1, 1, 1, repeats, 1]
    tiled = op.Tile(expanded, op.Constant(value_ints=ones))
    # Reshape: merge dims 2,3 → (batch, seq, target_heads, head_dim)
    batch_dim = op.Shape(x, start=0, end=1)
    seq_dim = op.Shape(x, start=1, end=2)
    head_dim_val = op.Shape(x, start=3, end=4)
    new_shape = op.Concat(
        batch_dim,
        seq_dim,
        op.Constant(value_ints=[target_heads]),
        head_dim_val,
        axis=0,
    )
    return op.Reshape(tiled, new_shape)
