---
name: reusable-components
description: >
  Guide to the onnx-genai-models component library and how to create or extend
  reusable building blocks (Attention, MLP, RMSNorm, RoPE, etc.). Covers
  parameter naming, ONNX op patterns, design principles (subclass over flags,
  model-agnostic components). Use this skill when creating new components or
  understanding the component architecture.
---

# Skill: Reusable Components

## When to use

Use this skill when creating or extending the building blocks that models are
composed from — attention layers, MLPs, normalisations, embeddings, RoPE
variants, and activations.

## Component library overview

All components live in `src/onnx_genai_models/components/` and inherit from
`onnxscript.nn.Module`.  Each component's `forward(op, ...)` method builds
ONNX nodes via the `OpBuilder`.

```
components/
├── _activations.py       # get_activation() → SiLU, GELU, etc.
├── _attention.py          # Multi-head / GQA attention with KV cache
├── _common.py             # Embedding, Linear, LayerNorm, create_attention_bias
├── _decoder.py            # DecoderLayer (pre-norm residual block)
├── _mlp.py                # Gate-up-down MLP
├── _moe.py                # MoELayer, TopKGate, SparseMixerGate
├── _multimodal.py         # Projectors + InputMixer
├── _rms_norm.py           # RMSNorm (uses ONNX RMSNormalization op) + apply_rms_norm helper
├── _rotary_embedding.py   # RoPE variants + initialize_rope()
└── _vision.py             # PatchEmbedding, VisionEncoder, VisionModel
```

## How to create a new component

### 1. Define the class

```python
from onnxscript import nn
from onnxscript._internal import builder


class MyComponent(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        # Name is automatically "weight" from the attribute name
        self.weight = nn.Parameter([hidden_size])

    def forward(self, op: builder.OpBuilder, hidden_states):
        # Build ONNX ops
        return op.Mul(hidden_states, self.weight)
```

### 2. Parameter naming

Parameter names are **automatically set** from the attribute name by
`nn.Module.__setattr__`.  You do **not** need to pass `name=` when the
attribute name matches the desired ONNX name:

```python
# GOOD — name is automatically "weight"
self.weight = nn.Parameter([hidden_size])

# Only use name= when the attribute name differs from the desired ONNX name
self.patch_embedding = nn.Parameter(
    [out_ch, in_ch, kH, kW], name="patch_embedding.weight"
)
```

When the component is nested in a module tree, names are automatically
prefixed by parent attribute names:

```python
# In model: self.layer = MyComponent(...)
# Resulting ONNX name: "layer.weight"
```

**Critical:** Parameter names must be unique within a component.  If two
parameters share the same attribute name at different levels, one will
silently overwrite the other.

### 3. Export from `__init__.py`

Add to `src/onnx_genai_models/components/__init__.py`:

```python
__all__ = [..., "MyComponent"]
from onnx_genai_models.components._my_component import MyComponent
```

### 4. Write unit tests

Create `_my_component_test.py` alongside the source:

```python
from onnx_genai_models._testing import create_test_builder, create_test_input

class TestMyComponent:
    def test_forward(self):
        comp = MyComponent(hidden_size=64)
        b, op, graph = create_test_builder()
        x = create_test_input(b, "x", [1, 10, 64])
        result = comp(op, x)
        b._adapt_outputs([result])
        assert graph.num_nodes() > 0

    def test_parameter_names(self):
        comp = MyComponent(hidden_size=64)
        names = [n for n, _ in comp.named_parameters()]
        assert "weight" in names
```

## Component reference

### Attention

```python
Attention(config)
# Inputs:  hidden_states, attention_bias, position_embeddings, past_key_value
# Outputs: attn_output, (key_cache, value_cache)
```

Handles MHA, GQA, and MQA via `num_key_value_heads`.  Supports optional QK
norm (`attn_qk_norm=True`) and bias on Q/K/V/O projections.

### MLP

```python
MLP(config)
# Uses gate_proj + up_proj + down_proj with configurable activation
```

The activation function comes from `config.hidden_act` and is resolved by
`get_activation()`.

### DecoderLayer

```python
DecoderLayer(config)
# Pre-norm residual: LayerNorm → Attention → Add → LayerNorm → MLP → Add
```

To customise, subclass and override the components:

```python
class MyDecoderLayer(DecoderLayer):
    def __init__(self, config):
        super().__init__(config)
        # Replace norm with custom variant
        self.input_layernorm = MyRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

### RoPE variants

Created via the factory function `initialize_rope(config)`:

| `config.rope_type` | Class | Use case |
|--------------------|-------|----------|
| `"default"` | `DefaultRope` | Standard RoPE |
| `"linear"` | `LinearRope` | Linear scaling (factor in `rope_scaling`) |
| `"dynamic"` | `DynamicNTKRope` | Dynamic NTK scaling |
| `"llama3"` | `Llama3Rope` | LLaMA-3 piecewise scaling |

RoPE embeddings are precomputed as `cos_cache` / `sin_cache` initializers
and looked up at runtime via `Gather` on `position_ids`.

### RMSNorm

```python
RMSNorm(hidden_size, eps=1e-6)
```

Uses the ONNX `RMSNormalization` op from opset 23.  The `eps` is a float
attribute (not a Parameter).

For Gemma's `weight + 1` variant, subclass:

```python
class GemmaRMSNorm(RMSNorm):
    def forward(self, op, hidden_states):
        weight_plus_one = op.Add(self.weight, 1.0)
        return apply_rms_norm(op, hidden_states, weight_plus_one, self.variance_epsilon)
```

### Linear

```python
Linear(in_features, out_features, bias=False)
# Uses MatMul (+ optional Add for bias)
```

### Embedding

```python
Embedding(num_embeddings, embedding_dim, padding_idx=0)
# Uses Gather on weight matrix
```

## Design principles

1. **Favour subclasses over flags.** When a model family has a unique variant
   (e.g. Gemma's `weight + 1` norm), create a subclass rather than adding a
   boolean flag to the base class.

2. **Keep components model-agnostic.** A component should work for any model
   that has the right config fields.  Model-specific wiring belongs in the
   model module.

3. **One file per concern.** Attention in `_attention.py`, RoPE in
   `_rotary_embedding.py`, etc.  Tests co-located as `_*_test.py`.

4. **Reuse across model families.** The same `Attention` component is used by
   LLaMA, Mistral, Qwen, Phi, and others.  Only override when the
   architecture genuinely differs.

5. **Multiple reusable variants, not one-size-fits-all.** When models need
   different behaviour (e.g. MoE gates, projector types), create separate
   classes rather than cramming everything into one class with many branches.

## Common ONNX op patterns

### Scalar constants

Many ONNX ops require tensor inputs, not Python scalars:

```python
# K for TopK must be a 1-D tensor
k = op.Constant(value_ints=[2])
values, indices = op.TopK(logits, k, axis=-1)

# Integer constants
one = op.Constant(value_int=1)

# Float constants
eps = op.Constant(value_float=1e-6)
```

### Shape manipulation

```python
batch_size = op.Gather(op.Shape(x), [0], axis=0)
hidden_dim = op.Gather(op.Shape(x), [2], axis=0)
new_shape = op.Concat(batch_size, hidden_dim, op.Constant(value_ints=[-1]), axis=0)
reshaped = op.Reshape(x, new_shape)
```

### Conditional operations

```python
mask = op.Equal(input_ids, op.Constant(value_int=token_id))
result = op.Where(mask, true_value, false_value)
```
