# Contributing to onnx-genai-models

## Development setup

```bash
pip install -e ".[transformers]"
pip install pytest
```

## Running tests

Tests live next to source files with a `_test.py` suffix.

```bash
python -m pytest src/
```

## Coding conventions

### Imports

**onnxscript**: Import the `nn` namespace, not individual symbols.

```python
# Good
from onnxscript import nn
from onnxscript._internal import builder

class MyLayer(nn.Module):
    def __init__(self):
        self.param = nn.Parameter([64], name="weight")

    def forward(self, op: builder.OpBuilder, x):
        ...

# Bad
from onnxscript.nn import Module, Parameter
from onnxscript._internal.builder import OpBuilder
```

**Components in models**: Import from the public `components` package, not
private submodules.

```python
# Good (in models/)
from onnx_genai_models.components import (
    Attention,
    DecoderLayer,
    Embedding,
    Linear,
    MLP,
    RMSNorm,
    create_attention_bias,
    initialize_rope,
)

# Bad (in models/)
from onnx_genai_models.components._common import Linear
from onnx_genai_models.components._rms_norm import RMSNorm
```

Within the `components/` package itself, private cross-imports
(e.g. `from onnx_genai_models.components._common import Linear`) are fine.

### File organization

- **Source**: `src/onnx_genai_models/`
- **Tests**: Next to source files, suffixed with `_test.py`
  (e.g. `_activations.py` → `_activations_test.py`)
- **Test helpers**: `src/onnx_genai_models/_testing/`

### Style

- Use `from __future__ import annotations` in every module.
- Follow [PEP 8](https://peps.python.org/pep-0008/) conventions.
- Use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Prefer type annotations for function signatures.
- Only comment code that needs clarification; avoid obvious comments.

### Model architecture modules

Each model file in `models/` should:

1. Import components from the public `onnx_genai_models.components` package.
2. Subclass `nn.Module` for any custom layers.
3. Subclass `CausalLMModel` (or another base) for the top-level model class.
4. Implement `preprocess_weights()` if the architecture has non-standard
   weight names or fused projections (e.g. qkv_proj → q/k/v_proj).

### Adding a new model architecture

1. Create `models/<name>.py` with the model class.
2. Export it from `models/__init__.py`.
3. Register it in `_exporter.py`'s `_create_default_registry()`.
4. Add the architecture name to `SUPPORTED_ARCHITECTURES` in `_configs.py`.
5. Add a parametrized test case in `models/_models_test.py`.

### Adding a new task

1. Create a subclass of `ModelTask` in `_task.py` (or a new file).
2. Register it in `TASK_REGISTRY`.
3. Add tests in `_task_test.py`.
