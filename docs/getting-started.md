# Getting Started

**onnx-genai-models** generates ONNX models for common GenAI architectures
(LLMs, MoE, multimodal, speech-to-text, encoder-only, encoder-decoder, vision,
audio, and diffusion) built directly as ONNX graphs using
`onnxscript.nn.Module`. It supports building from HuggingFace model IDs with
automatic weight downloading and conversion, including bfloat16 models via
`ir.LazyTensor`-based dtype casting.

📦 [GitHub Repository](https://github.com/microsoft/onnx-genai-models)

## Installation

```bash
pip install onnx-genai-models
```

For development and testing:

```bash
pip install -e ".[testing]"
```

### Dependencies

- **Required**: `onnxscript`, `onnx_ir`, `numpy`, `torch`, `tqdm`
- **Optional (transformers)**: `transformers`, `safetensors` — for building from HuggingFace model IDs
- **Optional (testing)**: `onnxruntime-easy`, `transformers`, `safetensors` — for running tests

## Quick Start

### Build from a HuggingFace model ID

```python
from onnx_genai_models import build
import onnx_ir as ir

pkg = build("meta-llama/Llama-3.2-1B")
model = pkg["model"]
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
model["model"]  # ir.Model
```

### Build a multi-component model

Models with multiple components (e.g. encoder + decoder, or vision + text)
can be exported as a package:

```python
from onnx_genai_models import build

pkg = build("openai/whisper-tiny")
pkg.save("/output/whisper/")
# Produces encoder.onnx and decoder.onnx
```

### Build different model types

```python
from onnx_genai_models import build

# Encoder-only (BERT)
pkg = build("bert-base-uncased")

# Encoder-decoder (T5)
pkg = build("google-t5/t5-small")

# Multimodal (LLaVA)
pkg = build("llava-hf/llava-1.5-7b-hf")

# Audio encoder (Wav2Vec2)
pkg = build("facebook/wav2vec2-base")
```

### Extensibility

Register custom architectures or tasks:

```python
from onnx_genai_models import registry
from onnx_genai_models.tasks import TASK_REGISTRY

registry.register("my_arch", MyCustomModel)
TASK_REGISTRY["my-task"] = MyCustomTask
```

### Load config from a local directory

```python
from onnx_genai_models import ArchitectureConfig

config = ArchitectureConfig.from_file("/path/to/model/")
config.validate()  # Check field consistency
```

### Apply graph optimizations

```python
from onnxscript.rewriter import rewrite
from onnx_genai_models import build
from onnx_genai_models.rewrite_rules import group_query_attention_rules, skip_norm_rules

pkg = build("Qwen/Qwen2.5-0.5B")
model = pkg["model"]
rewrite(model, pattern_rewrite_rules=group_query_attention_rules())
rewrite(model, pattern_rewrite_rules=skip_norm_rules())
```

Or via CLI:

```bash
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output/ --optimize
```

### Discover supported models

```bash
# List all supported architectures
onnx-genai-models list models

# Inspect a specific model
onnx-genai-models info meta-llama/Llama-3.2-1B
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
