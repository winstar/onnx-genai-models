# onnx-genai-models

ONNX model definitions for GenAI using the `onnxscript.nn` API.

## Overview

This package provides model definitions for common GenAI architectures (LLMs, MoE, multimodal) built directly as ONNX graphs using `onnxscript.nn.Module` and `onnxscript.nn.Parameter`. It supports building ONNX models from HuggingFace model IDs with automatic weight downloading and conversion, including bfloat16 models via `ir.LazyTensor`-based dtype casting.

## Supported Architectures

25 model architectures are supported across 3 categories:

### Text-only (Causal LM)

| Architecture | Model ID (`model_type`) | Class |
|---|---|---|
| Llama (Llama 2, 3, etc.) | `llama` | `CausalLMModel` |
| Mistral | `mistral` | `CausalLMModel` |
| Qwen2 | `qwen2` | `CausalLMModel` |
| Qwen | `qwen` | `QwenCausalLMModel` |
| Qwen3 | `qwen3` | `Qwen3CausalLMModel` |
| Qwen2.5-VL | `qwen2_5_vl` | `Qwen25VLCausalLMModel` |
| Phi | `phi` | `PhiCausalLMModel` |
| Phi-3 | `phi3` | `Phi3CausalLMModel` |
| Phi-3 Small | `phi3small` | `Phi3SmallCausalLMModel` |
| Phi-3V | `phi3v` | `Phi3VCausalLMModel` |
| Phi-4MM | `phi4mm` | `Phi4MMCausalLMModel` |
| Gemma | `gemma` | `GemmaCausalLMModel` |
| Gemma 2 | `gemma2` | `Gemma2CausalLMModel` |
| Gemma 3 Text | `gemma3`, `gemma3_text` | `Gemma3CausalLMModel` |
| ChatGLM | `chatglm` | `ChatGLMCausalLMModel` |
| Ernie 4.5 | `ernie4_5` | `ErnieCausalLMModel` |
| Granite | `granite` | `GraniteCausalLMModel` |
| InternLM2 | `internlm2` | `InternLM2CausalLMModel` |
| Nemotron | `nemotron` | `NemotronCausalLMModel` |
| OLMo | `olmo` | `OLMoCausalLMModel` |
| SmolLM3 | `smollm3` | `SmolLM3CausalLMModel` |

### Mixture of Experts

| Architecture | Model ID (`model_type`) | Class |
|---|---|---|
| PhiMoE | `phimoe` | `Phi3MoECausalLMModel` |
| GPTOSS | `gptoss` | `GPTOSSCausalLMModel` |

### Multimodal (Vision + Language)

| Architecture | Model ID (`model_type`) | Class |
|---|---|---|
| Gemma 3 Multimodal | `gemma3_multimodal` | `Gemma3MultiModalModel` |

### LoRA Support

Phi-4-multimodal-instruct (`phi4mm`) includes built-in LoRA adapters for vision
and speech. LoRA weights are kept as separate parameters in the ONNX model and
computed alongside the base linear projections at inference time.

## Installation

```bash
pip install -e .
```

For running tests:

```bash
pip install -e ".[testing]"
```

### Dependencies

- **Required**: `onnxscript`, `onnx_ir`, `numpy`, `torch`, `tqdm`
- **Optional (transformers)**: `transformers`, `safetensors` — for building from HuggingFace model IDs
- **Optional (testing)**: `onnxruntime-easy`, `transformers`, `safetensors` — for running tests

## CLI

Export ONNX models from the command line:

```bash
# Build from a HuggingFace model ID
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output_dir/

# Build without weights (graph skeleton only)
onnx-genai-models build --model meta-llama/Llama-3.2-1B output_dir/ --no-weights

# Build from a local config directory
onnx-genai-models build --config /path/to/model/ output_dir/

# Export with safetensors external data
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output_dir/ --external-data safetensors

# Split multimodal components into separate models
onnx-genai-models build --model google/gemma-3-4b-pt output_dir/ --split-components

# Specify model task
onnx-genai-models build --model google/gemma-3-4b-pt output_dir/ --task vision-language
```

### CLI Options

| Option | Description |
|---|---|
| `--model MODEL_ID` | HuggingFace model identifier |
| `--config PATH` | Local config directory (alternative to --model) |
| `--task TASK` | Model task: `text-generation` (default), `vision-language` |
| `--external-data FORMAT` | External data format: `onnx` (default), `safetensors` |
| `--max-shard-size SIZE` | Maximum shard size for safetensors (e.g. `5GB`) |
| `--no-weights` | Export graph structure only, without weight data |
| `--split-components` | Save vision, text, and audio models separately |
| `--trust-remote-code` | Trust remote code when loading the HuggingFace model config |

## Usage

### Build from a HuggingFace model ID

```python
from onnx_genai_models import build
import onnx_ir as ir

model = build("meta-llama/Llama-3.2-1B")
ir.save(model, "llama-3.2-1b.onnx", external_data="llama-3.2-1b.onnx.data")
```

### Build from a custom module

```python
from onnx_genai_models import build_from_module
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.models.base import CausalLMModel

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

model = build_from_module(CausalLMModel(config), config)
```

### Build a multimodal model

```python
from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel
from onnx_genai_models.tasks import VisionLanguageTask

config = ArchitectureConfig(
    # text config
    vocab_size=32000, hidden_size=2048, intermediate_size=8192,
    num_hidden_layers=26, num_attention_heads=16, num_key_value_heads=8,
    hidden_act="gelu_pytorch_tanh", head_dim=128, pad_token_id=0,
    max_position_embeddings=8192, sliding_window=4096,
    layer_types=["full_attention", "sliding_attention"] * 13,
    attn_qk_norm=True, rope_local_base_freq=10_000.0,
    # vision config
    vision_hidden_size=768, vision_intermediate_size=3072,
    vision_num_hidden_layers=12, vision_num_attention_heads=12,
    vision_image_size=224, vision_patch_size=16, vision_norm_eps=1e-6,
    image_token_id=255999,
)

module = Gemma3MultiModalModel(config)
task = VisionLanguageTask()
model = task.build_graph(module, config)
```

### Model packages (multi-component export)

```python
from onnx_genai_models import build_package_from_module

pkg = build_package_from_module(module, config, task=task)
pkg.save("/output/my-model/")  # saves model.onnx
```

### Extensibility

Register custom architectures or tasks:

```python
from onnx_genai_models import registry
from onnx_genai_models.tasks import TASK_REGISTRY

registry.register("my_arch", MyCustomModel)
TASK_REGISTRY["my-task"] = MyCustomTask
```

## Development

### Running tests

```bash
# Unit tests (fast, no network needed)
pytest tests/build_graph_test.py -v

# Run a single model type
pytest tests/build_graph_test.py -k "phi4mm"

# Integration tests (downloads models, requires more time/memory)
pytest tests/integration_test.py -m integration -v

# Run a single integration test model
pytest tests/integration_test.py -m integration -k "qwen2.5-0.5b"
```

### Linting

```bash
lintrunner f --all-files
```
