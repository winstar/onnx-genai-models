---
name: writing-tests
description: >
  Patterns and conventions for writing tests in onnx-genai-models. Covers unit
  tests (component and model level), integration tests (numerical parity with
  HuggingFace), generation tests, testing utilities, and tolerance guidelines.
  Use this skill when adding tests for new or modified models and components.
---

# Skill: Writing Tests

## When to use

Use this skill whenever you add a new model, component, or modify existing
behaviour.  The project has three layers of tests, each with its own purpose
and conventions.

## Test layers

| Layer | Location | Runs in CI | Purpose |
|-------|----------|-----------|---------|
| **Unit tests** | `src/**/*_test.py` | ✅ Always | Verify component and model construction |
| **Integration tests** | `tests/*_integration_test.py` | Opt-in (`-m integration`) | Numerical parity with HuggingFace |
| **Generation tests** | `tests/generation_test.py` | Opt-in (`-m integration`) | End-to-end token generation |

### Running tests

```bash
# Unit tests only (fast, no downloads)
pytest src/ tests/ -m "not integration" -q

# All tests including integration
pytest tests/ -m integration -sv

# Specific test file
pytest tests/moe_integration_test.py -m integration -sv
```

---

## Unit tests (component level)

Co-located next to the source file: `_moe.py` → `_moe_test.py`.

### Pattern: graph construction

Verify that calling `forward()` emits the expected ONNX nodes:

```python
from onnx_genai_models._testing import create_test_builder, create_test_input

class TestMyComponent:
    def test_forward(self):
        component = MyComponent(hidden_size=64)
        b, op, graph = create_test_builder()
        x = create_test_input(b, "x", [1, 10, 64])
        result = component(op, x)
        b._adapt_outputs([result])
        assert graph.num_nodes() > 0

    def test_parameters(self):
        component = MyComponent(hidden_size=64)
        param_names = [n for n, _ in component.named_parameters()]
        assert "weight" in param_names
```

### Pattern: op-type assertions

```python
from onnx_genai_models._testing import count_op_type

def test_has_matmul(self):
    b, op, graph = create_test_builder()
    # ... build graph ...
    assert count_op_type(graph, "MatMul") >= 1
```

### Pattern: config-driven construction

```python
from onnx_genai_models._testing import make_config

def test_with_config(self):
    config = make_config(num_local_experts=4, num_experts_per_tok=2)
    layer = MoELayer(config)
    assert len(layer.experts) == 4
```

`make_config()` provides sensible defaults (vocab=100, hidden=64, 2 layers).
Override only the fields relevant to your test.

---

## Unit tests (model level)

Located in `src/onnx_genai_models/models/_models_test.py`.

### Pattern: parametrized build test

Every model class has a parametrized test that builds the full ONNX graph
and verifies inputs/outputs/initializers:

```python
@pytest.mark.parametrize(
    "model_type, model_cls",
    [
        pytest.param("llama", CausalLMModel, id="llama"),
        pytest.param("my_model", MyCausalLMModel, id="my_model"),
        # ...
    ],
)
class TestBuildFromModule:
    def test_has_valid_inputs(self, model_type, model_cls):
        config = make_config()
        module = model_cls(config)
        model = build_from_module(module, config, task=CausalLMTask())
        input_names = [inp.name for inp in model.graph.inputs]
        assert "input_ids" in input_names

    def test_has_valid_outputs(self, ...):
        ...
```

**When adding a new model**, add a `pytest.param` entry to the existing
parametrized list.

---

## Integration tests

Located in `tests/`.  Require real HuggingFace checkpoints.

### Pattern: prefill + decode numerical comparison

```python
import pytest
from onnx_genai_models._testing.comparison import assert_logits_close
from onnx_genai_models._testing.ort_inference import OnnxModelSession
from onnx_genai_models._testing.torch_reference import load_torch_model, torch_forward

@pytest.mark.integration
class TestMyModelNumerical:
    def test_prefill_logits_match(self):
        # Build ONNX model with weights
        onnx_model = build("org/small-model-id", load_weights=True)
        torch_model, tokenizer = load_torch_model("org/small-model-id")

        # Prepare inputs
        tokens = tokenizer("Hello world", return_tensors="np")
        input_ids = tokens["input_ids"].astype(np.int64)
        seq_len = input_ids.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]

        # PyTorch reference
        torch_logits, _ = torch_forward(torch_model, input_ids, attention_mask, position_ids)

        # ONNX inference
        session = OnnxModelSession(onnx_model)
        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        # Add empty KV cache inputs
        for i in range(config.num_hidden_layers):
            feeds[f"past_key_values.{i}.key"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim), dtype=np.float32,
            )
            feeds[f"past_key_values.{i}.value"] = np.zeros(
                (1, config.num_key_value_heads, 0, config.head_dim), dtype=np.float32,
            )
        onnx_outputs = session.run(feeds)
        session.close()

        # Compare
        assert_logits_close(onnx_outputs["logits"], torch_logits, rtol=1e-3, atol=1e-3)
```

### Pattern: decode step with KV cache

After prefill, feed the last predicted token + KV cache from the prefill
output.  This verifies the KV cache mechanism works correctly:

```python
    def test_decode_step(self):
        # ... prefill first ...
        next_token = np.argmax(torch_logits[:, -1, :], axis=-1, keepdims=True)
        decode_feeds = {
            "input_ids": next_token,
            "attention_mask": np.ones((1, seq_len + 1), dtype=np.int64),
            "position_ids": np.array([[seq_len]], dtype=np.int64),
        }
        for i in range(config.num_hidden_layers):
            decode_feeds[f"past_key_values.{i}.key"] = onnx_out[f"present.{i}.key"]
            decode_feeds[f"past_key_values.{i}.value"] = onnx_out[f"present.{i}.value"]
        onnx_out_2 = session.run(decode_feeds)
        # Compare against torch decode
```

### Pattern: greedy generation

Use `OnnxGenerator` to generate multiple tokens and compare against
`torch_generate_greedy`:

```python
from onnx_genai_models._testing.ort_inference import OnnxGenerator
from onnx_genai_models._testing.torch_reference import torch_generate_greedy
from onnx_genai_models._testing.comparison import assert_generation_match

def test_generation(self):
    onnx_gen = OnnxGenerator(onnx_model, config)
    onnx_ids = onnx_gen.generate(input_ids, attention_mask, max_new_tokens=10)

    torch_ids = torch_generate_greedy(torch_model, input_ids, attention_mask, max_new_tokens=10)

    assert_generation_match(onnx_ids, torch_ids)
```

## Tolerances

| Test type | Recommended rtol/atol |
|-----------|----------------------|
| Standard text models | `1e-3` / `1e-3` |
| Multimodal models | `1e-2` / `1e-2` |
| Generation (token IDs) | Exact match |

Multimodal models use looser tolerances because the vision pipeline
introduces additional floating-point variance.

## Testing utilities reference

| Utility | Import path | Purpose |
|---------|-------------|---------|
| `create_test_builder()` | `_testing` | Fresh OpBuilder + graph |
| `create_test_input(b, name, shape)` | `_testing` | Graph input with shape |
| `make_config(**overrides)` | `_testing` | Minimal ArchitectureConfig |
| `count_op_type(graph, op_type)` | `_testing` | Count ONNX ops in graph |
| `OnnxModelSession(model)` | `_testing.ort_inference` | Save + load + run ONNX model |
| `OnnxGenerator(model, config)` | `_testing.ort_inference` | Multi-step greedy decoding |
| `load_torch_model(id)` | `_testing.torch_reference` | Load HF model + tokenizer |
| `torch_forward(model, ...)` | `_testing.torch_reference` | Single forward pass |
| `torch_generate_greedy(...)` | `_testing.torch_reference` | Multi-token generation |
| `assert_logits_close(a, b)` | `_testing.comparison` | Logit comparison with diagnostics |
| `assert_generation_match(a, b)` | `_testing.comparison` | Token-ID exact match |
