# onnx-genai-models

ONNX model definitions for GenAI using the `onnxscript.nn` API.

## Overview

This package provides model definitions for common GenAI architectures (LLMs, MoE, multimodal, speech-to-text) built directly as ONNX graphs using `onnxscript.nn.Module` and `onnxscript.nn.Parameter`. It supports building ONNX models from HuggingFace model IDs with automatic weight downloading and conversion, including bfloat16 models via `ir.LazyTensor`-based dtype casting.

📖 **[Documentation](https://onnx-genai-models.readthedocs.io)** · 📦 **[Supported Models](https://onnx-genai-models.readthedocs.io/en/latest/models/index.html)**

## Highlighted Models

| Category | Examples |
|---|---|
| **Text Generation** | Llama 2/3, Mistral, Qwen2/2.5/3, Phi-3/3.5, Gemma 1/2/3, Granite, and more |
| **Mixture of Experts** | PhiMoE, GPTOSS |
| **Multimodal** | Gemma 3 Multimodal, Phi-3V, Phi-4MM (vision + audio + LoRA) |
| **Speech-to-Text** | Whisper |

See the full list of **26 supported model types** in the [model documentation](https://onnx-genai-models.readthedocs.io/en/latest/models/index.html).

## Installation

```bash
pip install -e .
```

For running tests:

```bash
pip install -e ".[testing]"
```

## Quick Start

```python
from onnx_genai_models import build
import onnx_ir as ir

model = build("meta-llama/Llama-3.2-1B")
ir.save(model, "llama-3.2-1b.onnx", external_data="llama-3.2-1b.onnx.data")
```

## CLI

```bash
# Build from a HuggingFace model ID
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output_dir/

# Build without weights (graph skeleton only)
onnx-genai-models build --model meta-llama/Llama-3.2-1B output_dir/ --no-weights

# Split encoder-decoder into separate models
onnx-genai-models build --model openai/whisper-tiny output_dir/ --split-components
```

See the [CLI reference](https://onnx-genai-models.readthedocs.io/en/latest/cli.html) for all options.

## Development

```bash
# Unit tests (fast, no network needed)
pytest tests/build_graph_test.py -v

# Integration tests (downloads models)
pytest tests/integration_test.py -m integration -v

# Linting
lintrunner f --all-files
```
