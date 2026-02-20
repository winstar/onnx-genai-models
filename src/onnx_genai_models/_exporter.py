from __future__ import annotations

__all__ = ["build_model", "apply_weights", "build_text_gen_model"]

import json
import logging

import onnx_ir as ir
import tqdm
from onnx_ir import tensor_adapters

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models._graph_builder import UniqueNameGraphBuilder
from onnx_genai_models.models import (
    CausalLMModel,
    ChatGLMCausalLMModel,
    ErnieCausalLMModel,
    Gemma2CausalLMModel,
    Gemma3CausalLMModel,
    GemmaCausalLMModel,
    GPTOSSCausalLMModel,
    GraniteCausalLMModel,
    InternLM2CausalLMModel,
    NemotronCausalLMModel,
    OLMoCausalLMModel,
    Phi3CausalLMModel,
    Phi3MoECausalLMModel,
    Phi3SmallCausalLMModel,
    Phi3VCausalLMModel,
    Phi4MMCausalLMModel,
    PhiCausalLMModel,
    Qwen25VLCausalLMModel,
    Qwen3CausalLMModel,
    QwenCausalLMModel,
    SmolLM3CausalLMModel,
)

logger = logging.getLogger(__name__)

MODEL_MAP = {
    "chatglm": ChatGLMCausalLMModel,
    "ernie4_5": ErnieCausalLMModel,
    "gemma": GemmaCausalLMModel,
    "gemma2": Gemma2CausalLMModel,
    "gemma3": Gemma3CausalLMModel,
    "gemma3_text": Gemma3CausalLMModel,
    "gptoss": GPTOSSCausalLMModel,
    "granite": GraniteCausalLMModel,
    "internlm2": InternLM2CausalLMModel,
    "llama": CausalLMModel,
    "mistral": CausalLMModel,
    "nemotron": NemotronCausalLMModel,
    "olmo": OLMoCausalLMModel,
    "phi": PhiCausalLMModel,
    "phi3": Phi3CausalLMModel,
    "phi3small": Phi3SmallCausalLMModel,
    "phi3v": Phi3VCausalLMModel,
    "phi4mm": Phi4MMCausalLMModel,
    "phimoe": Phi3MoECausalLMModel,
    "qwen": QwenCausalLMModel,
    "qwen2": CausalLMModel,
    "qwen3": Qwen3CausalLMModel,
    "qwen2_5_vl": Qwen25VLCausalLMModel,
    "smollm3": SmolLM3CausalLMModel,
}


def _build_graph(
    model_module,
    config: ArchitectureConfig,
    opset_version: int = 23,
) -> ir.Model:
    """Build an ONNX IR model from the onnxscript.nn module.

    Creates the graph with input/output definitions and runs the module's
    forward pass to build the ONNX graph.
    """
    # Define graph inputs
    batch = ir.SymbolicDim("batch")
    seq_len = ir.SymbolicDim("sequence_len")
    past_seq_len = ir.SymbolicDim("past_sequence_len")

    input_ids = ir.Value(
        name="input_ids",
        shape=ir.Shape([batch, seq_len]),
        type=ir.TensorType(ir.DataType.INT64),
    )
    attention_mask = ir.Value(
        name="attention_mask",
        shape=ir.Shape([batch, None]),  # past_seq_len + seq_len
        type=ir.TensorType(ir.DataType.INT64),
    )
    position_ids = ir.Value(
        name="position_ids",
        shape=ir.Shape([batch, seq_len]),
        type=ir.TensorType(ir.DataType.INT64),
    )

    graph_inputs = [input_ids, attention_mask, position_ids]

    # Past key values
    num_hidden_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    past_key_values = []
    for i in range(num_hidden_layers):
        past_key = ir.Value(
            name=f"past_key_values.{i}.key",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
            type=ir.TensorType(ir.DataType.FLOAT),
        )
        past_value = ir.Value(
            name=f"past_key_values.{i}.value",
            shape=ir.Shape([batch, num_kv_heads, past_seq_len, head_dim]),
            type=ir.TensorType(ir.DataType.FLOAT),
        )
        graph_inputs.extend([past_key, past_value])
        past_key_values.append((past_key, past_value))

    # Create graph with inputs (outputs added after forward pass)
    graph = ir.Graph(
        graph_inputs,
        [],
        nodes=[],
        name="main_graph",
        opset_imports={"": opset_version},
    )
    builder = UniqueNameGraphBuilder(graph)
    op = builder.op

    # Run forward pass to build graph
    logits, present_key_values = model_module(
        op,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
    )

    # Register outputs
    logits.name = "logits"
    graph.outputs.append(logits)
    for i, (present_key, present_value) in enumerate(present_key_values):
        present_key.name = f"present.{i}.key"
        present_value.name = f"present.{i}.value"
        graph.outputs.append(present_key)
        graph.outputs.append(present_value)

    model = ir.Model(graph, ir_version=10)
    model.producer_name = "onnx_genai_models"
    model.producer_version = "0.1.0"
    return model


def apply_weights(model: ir.Model, state_dict: dict[str, object]):
    """Apply weights from a state dict to an ONNX model.

    Args:
        model: The ONNX IR model.
        state_dict: Mapping of parameter names to tensor data.
    """
    for name, tensor in state_dict.items():
        if name not in model.graph.initializers:
            logger.warning(
                "Weight '%s' not found in the model. Skipped applying.", name
            )
            continue

        onnx_dtype = model.graph.initializers[name].dtype
        assert onnx_dtype is not None
        ir_tensor = ir.tensor(tensor, name=name)
        model.graph.initializers[name].const_value = ir_tensor


def build_model(
    model_class: type,
    config: ArchitectureConfig,
    opset_version: int = 23,
) -> ir.Model:
    """Build an ONNX model from a model class and configuration.

    Args:
        model_class: The model class (e.g., CausalLMModel).
        config: The architecture configuration.
        opset_version: ONNX opset version.

    Returns:
        The ONNX IR model.
    """
    model_module = model_class(config)
    return _build_graph(model_module, config, opset_version)


def build_text_gen_model(
    model_id: str,
    opset_version: int = 23,
    load_weights: bool = True,
) -> ir.Model:
    """Build an ONNX text generation model from a HuggingFace model ID.

    Args:
        model_id: The model ID on HuggingFace Hub.
        opset_version: ONNX opset version.
        load_weights: Whether to download and apply weights.

    Returns:
        The ONNX IR model.
    """
    import transformers

    hf_config = transformers.AutoConfig.from_pretrained(model_id)
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config
    config = ArchitectureConfig.from_transformers(hf_config)
    model_class = MODEL_MAP[hf_config.model_type]

    model_module = model_class(config)
    onnx_model = _build_graph(model_module, config, opset_version)
    onnx_model.graph.name = model_id

    if load_weights:
        import safetensors.torch
        from huggingface_hub import hf_hub_download

        try:
            index_path = hf_hub_download(
                repo_id=model_id,
                filename="model.safetensors.index.json",
            )
            with open(index_path) as f:
                index = json.load(f)
            all_files = sorted(set(index["weight_map"].values()))
        except Exception as e:
            if "Entry Not Found" in str(e):
                all_files = ["model.safetensors"]
            else:
                raise

        state_dict = {}
        paths = []
        print(f"Downloading {len(all_files)} safetensors files...")
        for tensor_file in all_files:
            paths.append(
                hf_hub_download(repo_id=model_id, filename=tensor_file)
            )
        for path in tqdm.tqdm(paths, desc="Loading weights"):
            state_dict.update(safetensors.torch.load_file(path))

        if hasattr(model_module, "preprocess_weights"):
            state_dict = model_module.preprocess_weights(state_dict)

        apply_weights(onnx_model, state_dict)

    return onnx_model
