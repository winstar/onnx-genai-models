# onnx-genai-models

ONNX model definitions for GenAI using the `onnxscript.nn` API.

## Overview

This package provides model definitions for common GenAI architectures (LLMs) built directly as ONNX graphs using `onnxscript.nn.Module` and `onnxscript.nn.Parameter`. No PyTorch dependency is required for model construction — only `onnxscript`, `onnx_ir`, and `numpy`.

## Supported Architectures

- **Llama** (Llama 2, Llama 3, etc.)
- **Mistral**
- **Phi-3**
- **Qwen2 / Qwen3**
- **Gemma3 Text** (including hybrid sliding window attention)

## Installation

```bash
pip install -e .
```

For HuggingFace model conversion:

```bash
pip install -e ".[transformers]"
```

## Usage

### Build a model from configuration

```python
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._exporter import build_model
from onnx_genai_models.models.base import CausalLMModel
import onnx_ir as ir

config = ArchitectureConfig(
    vocab_size=32000,
    max_position_embeddings=4096,
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=32,
    num_attention_heads=32,
    num_key_value_heads=32,
    hidden_act="silu",
    head_dim=128,
    pad_token_id=0,
)

model = build_model(CausalLMModel, config)
ir.save(model, "model.onnx")
```

### Convert from HuggingFace

```python
from onnx_genai_models._exporter import build_text_gen_model
import onnx_ir as ir

model = build_text_gen_model("meta-llama/Llama-3.2-1B")
ir.save(model, "llama-3.2-1b.onnx")
```
