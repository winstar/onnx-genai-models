# Design Document — onnx-genai-models

## Overview

`onnx-genai-models` generates ONNX models for generative AI architectures
using the [onnxscript](https://github.com/microsoft/onnxscript) `nn` API.
Rather than tracing or exporting a PyTorch model, it **constructs** the ONNX
graph directly from a declarative description of the architecture, then
applies pretrained HuggingFace weights.

### Key design goals

| Goal | Approach |
|------|----------|
| Correctness | Numerical parity with HuggingFace PyTorch models (< 1 % logit mismatch) |
| Modularity | Small, reusable components that compose into full models |
| Extensibility | New architectures require only a model file + registry entry |
| Testability | Unit tests per component; integration tests per architecture |

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                     Public API                             │
│  build()  build_from_module()  apply_weights()  registry   │
└────────────┬───────────────────────────────┬───────────────┘
             │                               │
     ┌───────▼────────┐            ┌─────────▼────────┐
     │ ArchitectureConfig │        │    ModelTask      │
     │ (from_transformers) │       │ CausalLMTask      │
     │                    │        │ VisionLanguageTask│
     └───────┬────────────┘        └─────────┬────────┘
             │                               │
     ┌───────▼───────────────────────────────▼──────┐
     │               Model Modules                   │
     │  CausalLMModel · Gemma3MultiModalModel · …    │
     │  (compose components into full architectures)  │
     └───────┬──────────────────────────────────────┘
             │
     ┌───────▼───────────────────────────────────────┐
     │             Component Library                   │
     │  Attention · MLP · DecoderLayer · RMSNorm · …  │
     │  MoELayer · VisionModel · MultiModalProjectors │
     └─────────────────────────────────────────────────┘
```

---

## Core concepts

### 1. Components (`src/onnx_genai_models/components/`)

Components are `onnxscript.nn.Module` subclasses that build ONNX sub-graphs.
Each component's `forward(op, ...)` method receives an `OpBuilder` and
constructs ONNX nodes imperatively:

```python
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        self.weight = nn.Parameter([hidden_size], name="weight")
        self.eps_param = nn.Parameter([], name="eps")

    def forward(self, op, hidden_states):
        return apply_rms_norm(op, hidden_states, self.weight, self.eps_param)
```

Key components:

| Component | Purpose |
|-----------|---------|
| `Embedding` | Token embedding lookup |
| `Linear` | `MatMul` (+ optional `Add` for bias) |
| `RMSNorm` / `LayerNorm` | Pre-norm / post-norm layers |
| `Attention` | Multi-head / grouped-query attention with KV cache |
| `MLP` | Gate + up + down projections with activation |
| `DecoderLayer` | Pre-norm residual: LayerNorm → Attention → LayerNorm → MLP |
| `MoELayer` | Mixture-of-Experts with pluggable gate |
| `VisionModel` | SigLIP-style patch embedding + transformer encoder |
| Projectors | `Gemma3MultiModalProjector`, `MLPMultiModalProjector`, `LinearMultiModalProjector` |
| `InputMixer` | Scatter vision embeddings into text positions |
| RoPE variants | `DefaultRope`, `LinearRope`, `DynamicNTKRope`, `Llama3Rope` |

**Design principle:** Components are reusable across model families.  When a
model family has a unique variant (e.g. Gemma's `weight + 1` norm), create a
subclass rather than adding flags.

### 2. Models (`src/onnx_genai_models/models/`)

A model module composes components into a full architecture.  The simplest
text model follows this template:

```
CausalLMModel
 ├── TextModel
 │    ├── Embedding (embed_tokens)
 │    ├── DecoderLayer × num_hidden_layers
 │    │    ├── RMSNorm (input_layernorm)
 │    │    ├── Attention (self_attn)
 │    │    ├── RMSNorm (post_attention_layernorm)
 │    │    └── MLP (mlp)
 │    ├── RMSNorm (norm)
 │    └── RoPE (rotary_emb)
 └── Linear (lm_head)
```

Model classes implement:

- `__init__(config)` — construct the component tree
- `forward(op, input_ids, attention_mask, position_ids, past_key_values)` — wire
  the computation graph
- `preprocess_weights(state_dict)` — rename / transform HuggingFace weights to
  match the component tree's parameter names

### 3. ArchitectureConfig (`src/onnx_genai_models/_configs.py`)

A flat dataclass that normalises HuggingFace model configs into a uniform
schema.  `ArchitectureConfig.from_transformers(hf_config)` handles:

- Standard field extraction (hidden_size, num_layers, etc.)
- RoPE config normalisation (including nested `rope_scaling` dicts like Gemma3)
- MoE fields (`num_local_experts`, `num_experts_per_tok`)
- Vision fields (for multimodal models)
- Head-dim computation (explicit or `hidden_size / num_heads`)

All downstream code consumes `ArchitectureConfig`, never raw HF configs.

### 4. Model registry (`src/onnx_genai_models/_exporter.py`)

Maps `model_type` strings (from HuggingFace `config.json`) to module classes:

```python
registry.register("llama", CausalLMModel)
registry.register("gemma3_multimodal", Gemma3MultiModalModel)
```

`build(model_id)` uses the registry to auto-detect the correct class.

### 5. Tasks (`src/onnx_genai_models/tasks/`)

A `ModelTask` defines the ONNX graph's input/output contract:

| Task | Inputs | Outputs |
|------|--------|---------|
| `CausalLMTask` | input_ids, attention_mask, position_ids, past_key_values.*.{key,value} | logits, present.*.{key,value} |
| `VisionLanguageTask` | (same as above) + pixel_values | (same as above) |

Tasks call the module's `forward()` method and wrap the result in a valid
ONNX model with proper input/output naming and types.

### 6. Weight pipeline

```
HuggingFace Hub
      │
      ▼
_download_weights(model_id)       ← downloads safetensors files
      │                              returns dict[str, torch.Tensor]
      ▼
module.preprocess_weights(sd)     ← renames / transforms keys
      │                              e.g. w1→gate_proj, strip prefixes
      ▼
apply_weights(onnx_model, sd)     ← matches keys to ONNX initializers
                                     uses ir.LazyTensor for dtype casting
```

**`preprocess_weights`** is the model-specific hook for mapping HuggingFace
state-dict keys to the component tree's parameter names.  Common operations:

- Weight tying: copy `embed_tokens.weight` → `lm_head.weight`
- Prefix stripping: `language_model.model.X` → `X` (multimodal)
- Expert renaming: `w1` → `gate_proj`, `w2` → `down_proj`, `w3` → `up_proj` (MoE)

---

## Model family patterns

### Standard text model (LLaMA, Mistral, Qwen2)

Use the generic `CausalLMModel` with `TextModel` + `DecoderLayer`.  No
customisation needed — the base components handle GQA, RoPE variants, and
optional biases via config flags.

### Gemma family

Subclass `RMSNorm` to add the `weight + 1` offset.  Subclass `Embedding` to
scale by `sqrt(hidden_size)`.  Gemma2 adds alternating sliding / full
attention layers.  Gemma3 adds four-norm decoder layers with QK norm.

### MoE models (PhiMoE, GPTOSS)

Replace `MLP` with `MoELayer` in a custom `MoEDecoderLayer`.  The
`MoELayer` accepts a pluggable **gate**:

- `TopKGate`: Standard softmax + top-k routing (default)
- `SparseMixerGate`: Sequential expert selection with threshold masking (PhiMoE)

The `MoETextModel` accepts an optional `gate_factory` callable to inject
the correct gate variant per layer.

### Multimodal models (Gemma3)

`Gemma3MultiModalModel` composes:

1. `VisionModel` — SigLIP patch embedding + transformer encoder
2. `Gemma3MultiModalProjector` — AvgPool2d → RMSNorm → MatMul
3. `InputMixer` — scatter vision embeddings at image-token positions
4. `Gemma3CausalLMModel` — standard text decoder

Uses `VisionLanguageTask` which adds `pixel_values` to the ONNX graph inputs.

Three projector variants are available for different model families:

| Projector | Architecture | Used by |
|-----------|-------------|---------|
| `Gemma3MultiModalProjector` | AvgPool2d → RMSNorm → MatMul | Gemma3 |
| `MLPMultiModalProjector` | Linear → GELU → Linear | LLaVA, Phi4MM |
| `LinearMultiModalProjector` | Single Linear | PaliGemma |

---

## Testing strategy

### Unit tests (in-source `*_test.py`)

Every component and model module has co-located tests that verify:

- Parameter shapes and counts
- Graph construction (nodes are emitted)
- Op-type assertions (e.g. `count_op_type(graph, "MatMul") == 3`)

Run with: `pytest src/ -m "not integration"`

### Integration tests (`tests/`)

Compare ONNX model outputs against HuggingFace PyTorch reference:

| Test suite | Model | Checks |
|-----------|-------|--------|
| `integration_test.py` | Qwen2.5-0.5B | Prefill + decode logits |
| `generation_test.py` | Qwen2.5-0.5B | Greedy generation token match |
| `moe_integration_test.py` | Phi-tiny-MoE-instruct | Prefill + decode + generation |
| `multimodal_integration_test.py` | Gemma-3-4b-pt | Prefill with image + decode |

Integration tests are marked `@pytest.mark.integration` and excluded from
the default test run.  They download real model weights and run inference.

### Testing utilities (`src/onnx_genai_models/_testing/`)

| Utility | Purpose |
|---------|---------|
| `create_test_builder()` | Fresh `OpBuilder` + graph for unit tests |
| `create_test_input()` | Add typed graph inputs |
| `make_config()` | Minimal `ArchitectureConfig` with sensible defaults |
| `OnnxModelSession` | Save-to-disk + ORT inference session wrapper |
| `torch_forward()` | HuggingFace single-step forward pass |
| `assert_logits_close()` | Numerical comparison with diagnostics |
| `OnnxGenerator` | Multi-step greedy decoding over ONNX model |

---

## File layout

```
src/onnx_genai_models/
├── __init__.py              # Public API
├── _configs.py              # ArchitectureConfig
├── _exporter.py             # build(), registry, weight pipeline
├── components/
│   ├── __init__.py          # Component exports
│   ├── _activations.py      # GELU, SiLU, etc.
│   ├── _attention.py        # Multi-head / GQA attention
│   ├── _common.py           # Embedding, Linear, LayerNorm, attention_bias
│   ├── _decoder.py          # DecoderLayer (pre-norm residual)
│   ├── _mlp.py              # Gate-up-down MLP
│   ├── _moe.py              # MoELayer, TopKGate, SparseMixerGate
│   ├── _multimodal.py       # Projectors + InputMixer
│   ├── _rms_norm.py         # RMSNorm
│   ├── _rotary_embedding.py # RoPE variants + initialize_rope()
│   └── _vision.py           # PatchEmbedding, VisionEncoder, VisionModel
├── models/
│   ├── __init__.py          # Model exports
│   ├── base.py              # TextModel, CausalLMModel
│   ├── gemma.py / gemma2.py / gemma3.py / gemma3_text.py
│   ├── moe.py               # MoE models (PhiMoE, GPTOSS)
│   ├── phi.py / qwen.py / chatglm.py / …
│   └── _models_test.py      # Model-level build tests
├── tasks/
│   └── __init__.py          # CausalLMTask, VisionLanguageTask
└── _testing/
    ├── __init__.py          # Test utilities
    ├── comparison.py        # assert_logits_close, assert_generation_match
    ├── ort_inference.py     # OnnxModelSession, OnnxGenerator
    └── torch_reference.py   # HF model loading + forward helpers
```
