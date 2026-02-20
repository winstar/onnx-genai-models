# onnx-genai-models

ONNX model definitions for GenAI using the `onnxscript.nn` API.

## Overview

This package provides model definitions for common GenAI architectures (LLMs, MoE, multimodal) built directly as ONNX graphs using `onnxscript.nn.Module` and `onnxscript.nn.Parameter`. No PyTorch dependency is required for model construction — only `onnxscript`, `onnx_ir`, and `numpy`.

## Supported Architectures

### Text-only (Causal LM)
- **Llama** (Llama 2, Llama 3, etc.), **Mistral**
- **Phi**, **Phi-3**, **Phi-3 Small**, **Phi-3V**, **Phi-4MM**
- **Qwen**, **Qwen2**, **Qwen3**, **Qwen2.5-VL**
- **Gemma**, **Gemma2**, **Gemma3 Text** (hybrid sliding window)
- **ChatGLM**, **Ernie**, **Granite**, **InternLM2**, **Nemotron**, **OLMo**, **SmolLM3**

### Mixture of Experts
- **Phi-3 MoE** (PhiMoE), **GPTOSS**

### Multimodal (Vision + Language)
- **Gemma3 Multimodal** (SigLIP vision encoder + projector + Gemma3 text)

## Installation

```bash
pip install -e .
```

For HuggingFace model conversion:

```bash
pip install -e ".[transformers]"
```

## Usage

### Build from a HuggingFace model ID

```python
from onnx_genai_models import build
import onnx_ir as ir

model = build("meta-llama/Llama-3.2-1B")
ir.save(model, "llama-3.2-1b.onnx")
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
