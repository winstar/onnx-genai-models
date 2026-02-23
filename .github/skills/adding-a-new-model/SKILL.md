---
name: adding-a-new-model
description: >
  Step-by-step guide for adding a new HuggingFace model architecture to the
  onnx-genai-models package. Covers config extraction, model class creation,
  registry registration, weight preprocessing, and testing. Use this skill
  when the user wants to add support for a new model architecture (LLM,
  encoder-only, encoder-decoder, vision, audio, diffusion, or multimodal).
---

# Skill: Adding a New Model

## When to use

Use this skill when adding support for a new HuggingFace model architecture
(e.g. a new LLM family, vision model, encoder-decoder, audio model, or
diffusion component) to the `onnx-genai-models` package.

## Prerequisites

- Identify the HuggingFace `model_type` string (from the model's `config.json`)
- Find a small checkpoint on HuggingFace Hub for testing
- Have the HuggingFace `transformers` source available to reference the
  PyTorch implementation

## Step-by-step

### 1. Check if the base `CausalLMModel` already works

Many models (LLaMA, Mistral, Qwen2, DeepSeek) use the standard decoder-only
architecture with no special components.  Before writing a custom class,
check whether `CausalLMModel` from `models/base.py` produces correct results:

```python
from onnx_genai_models._exporter import registry
from onnx_genai_models.models.base import CausalLMModel

registry.register("my_model_type", CausalLMModel)
model = build("org/my-model-id", load_weights=True)
```

If the logits match HuggingFace, you only need the registry entry.

### 2. Create the model file

Create `src/onnx_genai_models/models/<model_name>.py`.  The minimal template:

```python
# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from onnxscript import nn
from onnxscript._internal import builder

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components import (
    Attention, DecoderLayer, Embedding, Linear, MLP, RMSNorm,
    create_attention_bias, initialize_rope,
)
from onnx_genai_models.models.base import CausalLMModel


class MyTextModel(nn.Module):
    """Text model for MyArchitecture."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = [MyDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

    def forward(self, op, input_ids, attention_mask, position_ids, past_key_values=None):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)
        attention_bias = create_attention_bias(op, input_ids=input_ids, attention_mask=attention_mask)

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_states, present_kv = layer(
                op, hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class MyCausalLMModel(CausalLMModel):
    """Causal LM wrapper for MyArchitecture."""

    def __init__(self, config: ArchitectureConfig):
        # Skip CausalLMModel.__init__ to use custom TextModel
        nn.Module.__init__(self)
        self.config = config
        self.model = MyTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)
```

#### Class metadata attributes

Every registered model class should set two class-level attributes used for
**auto-task detection** and **documentation generation**:

| Attribute | Type | Default (from `CausalLMModel`) | Description |
|-----------|------|------|-------------|
| `default_task` | `str` | `"text-generation"` | Task auto-selected by `build()` / CLI when no `--task` is specified. |
| `category` | `str` | `"Text Generation"` | Grouping label in the generated docs. |

The `_default_task_for_model()` function reads `default_task` from the
registered class, so there is **no hardcoded task map** to maintain.
The doc generator (`docs/_generate_models.py`) reads both attributes to
produce per-model pages and the categorised index automatically.

Override these when the model isn't a standard text-generation model:

```python
class MyMultiModalModel(nn.Module):
    """My vision-language model."""

    default_task: str = "vision-language"
    category: str = "Multimodal"
```

Standard categories: `"Text Generation"`, `"Mixture of Experts"`,
`"Multimodal"`, `"Speech-to-Text"`, `"Audio"`, `"Diffusion"`,
`"autoencoder"`, `"encoder-only"`, `"encoder"`, `"encoder-decoder"`,
`"vision"`, `"causal-lm"`.  New categories are picked up
automatically by the doc generator.

### 3. Identify what's different

Compare the HuggingFace PyTorch source against `CausalLMModel` / `DecoderLayer`.
Common variations to look for:

| Variation | Example | Solution |
|-----------|---------|----------|
| Custom norm (weight + 1) | Gemma | Subclass `RMSNorm` |
| Embedding scaling | Gemma (`* sqrt(d)`) | Subclass `Embedding` |
| Extra norms (pre/post feedforward) | Gemma2, Gemma3 | Custom `DecoderLayer` |
| QK normalization | Gemma3, Qwen3 | Set `attn_qk_norm=True` in config |
| Sliding window attention | Gemma2, Gemma3 | Alternating layer types + `sliding_window` config |
| Different activation | Various | Set `hidden_act` in config (handled by `MLP`) |
| Biased attention projections | Phi, PhiMoE | Set `attn_qkv_bias=True`, `attn_o_bias=True` |
| LayerNorm epsilon | Whisper (`1e-5`) | Pass eps from config to `LayerNorm(hidden_size, eps=...)` — default `1e-6` is wrong for many models |
| Q pre-scaling | Whisper | Multiply Q by `head_dim**-0.5` before Attention op, set `scale=1.0` in op |
| Causal self-attention (decoder) | Whisper | Set `is_causal=1` attribute on Attention op instead of explicit mask |
| MoE layers | PhiMoE, GPTOSS | See the MoE skill |
| Vision encoder | Gemma3 | See the multimodal skill |

### 4. Handle weight name mismatches (`preprocess_weights`)

If HuggingFace uses different weight names than your component tree, override
`preprocess_weights`:

```python
class MyCausalLMModel(CausalLMModel):
    def preprocess_weights(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Example: rename keys
        renamed = {}
        for key, value in state_dict.items():
            new_key = key.replace("old_prefix.", "new_prefix.")
            renamed[new_key] = value
        # Call parent for weight tying
        return super().preprocess_weights(renamed)
```

**Common operations:**

- Strip prefixes: `language_model.model.X` → `X` (multimodal models)
- Rename expert weights: `w1` → `gate_proj` (MoE models)
- Weight tying: copy `embed_tokens.weight` → `lm_head.weight`

**Tip:** Build the ONNX model, list its initializer names, and compare against
the HuggingFace state dict keys to find mismatches:

```python
model_names = set(onnx_model.graph.initializers.keys())
hf_names = set(state_dict.keys())
print("In HF but not model:", hf_names - model_names)
print("In model but not HF:", model_names - hf_names)
```

### 5. Register the model

Add to `_create_default_registry()` in `src/onnx_genai_models/_exporter.py`:

```python
from onnx_genai_models.models import MyCausalLMModel

# In _create_default_registry():
reg.register("my_model_type", MyCausalLMModel)
```

Also export from `src/onnx_genai_models/models/__init__.py`.

### 6. Update `ArchitectureConfig.from_transformers` if needed

If the model has unusual config fields, update `from_transformers()` in
`_configs.py`.  For example, nested RoPE configs or custom head-dim formulas.

### 7. Write tests

See the **writing-tests** skill for full details.  At minimum:

1. **Add a tiny config entry to `tests/build_graph_test.py`**:
   ```python
   # In _MODEL_CONFIGS list:
   ("my_model_type", {"hidden_act": "gelu"}),
   ```

2. **Add a small model to `tests/integration_test.py`** if a small HuggingFace
   checkpoint exists (< 1 B parameters preferred):
   ```python
   # In _TEXT_MODELS list:
   pytest.param("org/my-small-model", False, id="my-model"),
   ```

3. **Test with the CLI** to verify end-to-end build works:
   ```bash
   # Single model
   onnx-genai-models build --model org/my-small-model mymodel/output

   # Multi-component (encoder-decoder or multimodal)
   onnx-genai-models build --model org/my-small-model mymodel/output --split-components
   ```
   The task is auto-detected from the model type. Use `--task` to override
   if needed (e.g. `--task text-generation`).

### 8. Documentation

Model documentation is **auto-generated** from class metadata by
`docs/_generate_models.py` at doc-build time.  No manual doc update is needed
if you set the `default_task`, `category`, and a good class docstring (the
first paragraph is used as the model description).

The README model list is a curated highlight table — update it only if the
new model is a significant addition.

## Checklist

- [ ] Model file in `src/onnx_genai_models/models/` with Apache-2.0 copyright header
- [ ] Class has `default_task` and `category` attributes (if not standard text-generation)
- [ ] Class has a descriptive docstring (first paragraph used in generated docs)
- [ ] `preprocess_weights` handles any key mismatches
- [ ] Registered in `_create_default_registry()`
- [ ] Exported from `models/__init__.py`
- [ ] Config extraction works (`ArchitectureConfig.from_transformers`)
- [ ] Tiny config in `tests/build_graph_test.py`
- [ ] Integration test model in `tests/integration_test.py` (if small checkpoint available)
- [ ] CLI build works (`onnx-genai-models build --model ...`)

**Note:** Default optimizer passes (CSE, deduplicate initializers, identity
elimination, remove unused nodes/opsets) are applied automatically by
`build_from_module` and `build_package_from_module`.

## Example: minimal diff for a LLaMA-compatible model

If the new model is fully LLaMA-compatible, the entire change is:

```python
# _exporter.py
reg.register("my_llama_variant", CausalLMModel)
```

No new model file needed.

## Example: adding a non-LLM model

For models that aren't causal LMs, follow the same steps but use the
appropriate base class and task:

| Model type | Base class / pattern | Task | Config |
|------------|---------------------|------|--------|
| Encoder-only (BERT-like) | `BertModel` | `feature-extraction` | `ArchitectureConfig` |
| Encoder-decoder (BART/T5-like) | `BartForConditionalGeneration` or `T5ForConditionalGeneration` | `encoder-decoder` | `ArchitectureConfig` |
| Vision (ViT-like) | `ViTModel` or `CLIPVisionModel` | `image-classification` | `ArchitectureConfig` |
| Audio encoder (Wav2Vec2-like) | `Wav2Vec2Model` | `audio-feature-extraction` | `ArchitectureConfig` |
| Multimodal (LLaVA-like) | `LLaVAModel` | `vision-language` | `ArchitectureConfig` |
| Diffusion denoiser | Custom (`UNet2DConditionModel`, etc.) | `denoising` | Custom config (e.g. `UNet2DConfig`) |
| VAE | `AutoencoderKLModel` | `vae` | `VAEConfig` |
| Adapter | `T2IAdapterModel` / `IPAdapterModel` | `adapter` | Custom config |

Many new models can be registered as aliases of existing classes (e.g.
`reg.register("my_bert_variant", BertModel)`) if the architecture matches.
