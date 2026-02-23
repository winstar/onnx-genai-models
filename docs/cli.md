# CLI Reference

## Usage

```bash
onnx-genai-models <command> [options]
```

## `build` — Export an ONNX model

```bash
onnx-genai-models build --model MODEL_ID OUTPUT_DIR [options]
```

The task is auto-detected from the model type. For example, Whisper models
automatically use `speech-to-text`, and standard LLMs use `text-generation`.

### Options

| Option | Description |
|--------|-------------|
| `--model MODEL_ID` | HuggingFace model identifier. |
| `--config PATH` | Local config directory (alternative to `--model`). |
| `--task TASK` | Model task (auto-detected if not specified). Available: `text-generation`, `vision-language`, `multimodal`, `speech-to-text`, `feature-extraction`, `encoder-decoder`, `audio-feature-extraction`, `vae`, `denoising`, `controlnet`, `adapter`, `image-classification`. |
| `--external-data FORMAT` | External data format: `onnx` (default), `safetensors`. |
| `--max-shard-size SIZE` | Maximum shard size for safetensors (e.g. `5GB`). |
| `--no-weights` | Export graph structure only, without weight data. |
| `--split-components` | Save multi-component models separately (e.g. encoder + decoder). |
| `--dtype DTYPE` | Override model dtype: `f16`, `bf16`, `f32`. |
| `--trust-remote-code` | Trust remote code when loading the HuggingFace model config. |

### Examples

```bash
# Build from a HuggingFace model ID
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output_dir/

# Build without weights (graph skeleton only)
onnx-genai-models build --model meta-llama/Llama-3.2-1B output_dir/ --no-weights

# Build from a local config directory
onnx-genai-models build --config /path/to/model/ output_dir/

# Export with safetensors external data
onnx-genai-models build --model Qwen/Qwen2.5-0.5B output_dir/ --external-data safetensors

# Split encoder-decoder into separate models
onnx-genai-models build --model openai/whisper-tiny output_dir/ --split-components

# Split multimodal components into separate models
onnx-genai-models build --model google/gemma-3-4b-pt output_dir/ --split-components

# Override task explicitly
onnx-genai-models build --model google/gemma-3-4b-pt output_dir/ --task vision-language

# Build an encoder-only model (BERT)
onnx-genai-models build --model bert-base-uncased output_dir/

# Build an encoder-decoder model (T5)
onnx-genai-models build --model google-t5/t5-small output_dir/ --split-components

# Build an audio encoder model
onnx-genai-models build --model facebook/wav2vec2-base output_dir/
```
