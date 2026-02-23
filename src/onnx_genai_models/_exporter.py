# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Model building API.

This module provides the main entry points for building ONNX models:

- :func:`build` — Build from a HuggingFace model ID with optional custom module.
- :func:`build_from_module` — Build from a module instance and config.
- :func:`apply_weights` — Apply weights to a built model.
- :class:`ModelRegistry` — Registry mapping architecture names to module classes.

Example::

    from onnx_genai_models import build, build_from_module, CausalLMTask

    # From HuggingFace model ID (auto-detects architecture)
    model = build("meta-llama/Llama-3-8B")

    # With a custom module class
    model = build("meta-llama/Llama-3-8B", module_class=MyCustomModule)

    # From a module instance (no HuggingFace dependency)
    module = MyModule(config)
    model = build_from_module(module, config)

    # With a custom task
    model = build_from_module(module, config, task=CausalLMTask())
"""

from __future__ import annotations

__all__ = [
    "DTYPE_MAP",
    "ModelRegistration",
    "ModelRegistry",
    "apply_weights",
    "build",
    "build_diffusers_pipeline",
    "build_from_module",
    "build_package",
    "build_package_from_module",
    "registry",
    "resolve_dtype",
]

import dataclasses
import json
import logging

import onnx_ir as ir
import torch
import tqdm
from onnx_ir import tensor_adapters
from onnx_ir.passes import common as common_passes
from onnxscript import nn

from onnx_genai_models._configs import (
    ArchitectureConfig,
    BaseModelConfig,
    WhisperConfig,
)
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks import ModelTask, get_task

logger = logging.getLogger(__name__)


def _config_from_hf(hf_config, parent_config=None, module_class=None) -> BaseModelConfig:
    """Select the right config class for a HuggingFace config object.

    Resolution order:

    1. If *module_class* is given and has a non-default ``config_class``, use it.
    2. Query the :data:`registry` for a config class registered for the model type.
    3. Fall back to ``ArchitectureConfig``.
    """
    # 1. Module-level override
    config_cls = getattr(module_class, "config_class", None) if module_class else None
    if config_cls is not None and config_cls is not ArchitectureConfig:
        return config_cls.from_transformers(hf_config)
    # 2. Registry lookup
    model_type = getattr(hf_config, "model_type", None)
    if model_type and model_type in registry:
        reg_cls = registry.get_config_class(model_type)
        if reg_cls is not None and reg_cls is not ArchitectureConfig:
            return reg_cls.from_transformers(hf_config)
    # 3. Default
    return ArchitectureConfig.from_transformers(hf_config, parent_config=parent_config)


def _default_task_for_model(model_type: str) -> str:
    """Return the default task name for a HuggingFace model type.

    Reads from the :data:`registry` first, then falls back to the
    ``default_task`` class attribute on the registered model class.
    Falls back to ``"text-generation"`` if not set or unregistered.
    """
    if model_type not in registry:
        return "text-generation"
    task = registry.get_task(model_type)
    if task is not None:
        return task
    cls = registry.get(model_type)
    return getattr(cls, "default_task", "text-generation")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ModelRegistration:
    """A single entry in the model registry.

    Attributes:
        module_class: The ``nn.Module`` subclass that builds the ONNX graph.
        task: Default task name (e.g. ``"text-generation"``).  When ``None``
            the task is read from ``module_class.default_task`` at resolution time.
        config_class: Config class for parsing HuggingFace configs.  When ``None``
            the class is read from ``module_class.config_class`` at resolution time.
    """

    module_class: type[nn.Module]
    task: str | None = None
    config_class: type[BaseModelConfig] | None = None


class ModelRegistry:
    """Registry mapping architecture names to module classes, tasks, and configs.

    The registry is used by :func:`build` to auto-detect the module class,
    default task, and config class for a given HuggingFace model.  Users can
    register custom architectures::

        from onnx_genai_models import registry

        # Simple (module class only — backward compatible)
        registry.register("my_arch", MyModelClass)

        # Full (module + task + config)
        registry.register(
            "my_arch", MyModelClass,
            task="text-generation",
            config_class=MyConfig,
        )
    """

    def __init__(self) -> None:
        self._map: dict[str, ModelRegistration] = {}

    def register(
        self,
        architecture: str,
        module_class: type[nn.Module],
        *,
        task: str | None = None,
        config_class: type[BaseModelConfig] | None = None,
    ) -> None:
        """Register a module class for an architecture name.

        Args:
            architecture: The architecture name (matching HF ``config.model_type``).
            module_class: The module class to use for this architecture.
            task: Default task name for this architecture. When ``None``,
                the task is read from ``module_class.default_task``.
            config_class: Config class for this architecture. When ``None``,
                the class is read from ``module_class.config_class``.
        """
        self._map[architecture] = ModelRegistration(module_class, task, config_class)

    def get(self, architecture: str) -> type[nn.Module]:
        """Look up the module class for an architecture.

        Args:
            architecture: The architecture name.

        Returns:
            The registered module class.

        Raises:
            KeyError: If the architecture is not registered.
        """
        if architecture not in self._map:
            raise KeyError(
                f"Architecture '{architecture}' is not registered. "
                f"Available: {sorted(self._map)}. "
                f"Use registry.register('{architecture}', YourModuleClass) to add it."
            )
        return self._map[architecture].module_class

    def get_registration(self, architecture: str) -> ModelRegistration:
        """Look up the full registration entry for an architecture.

        Args:
            architecture: The architecture name.

        Returns:
            The :class:`ModelRegistration` entry.

        Raises:
            KeyError: If the architecture is not registered.
        """
        if architecture not in self._map:
            raise KeyError(
                f"Architecture '{architecture}' is not registered. "
                f"Available: {sorted(self._map)}."
            )
        return self._map[architecture]

    def get_task(self, architecture: str) -> str | None:
        """Return the registered default task, or ``None``."""
        return self._map[architecture].task if architecture in self._map else None

    def get_config_class(self, architecture: str) -> type[BaseModelConfig] | None:
        """Return the registered config class, or ``None``."""
        return self._map[architecture].config_class if architecture in self._map else None

    def __contains__(self, architecture: str) -> bool:
        return architecture in self._map

    def __len__(self) -> int:
        return len(self._map)

    def architectures(self) -> list[str]:
        """Return a sorted list of registered architecture names."""
        return sorted(self._map)


def _create_default_registry() -> ModelRegistry:
    """Create the default registry with all built-in architectures."""
    from onnx_genai_models.models import (
        CausalLMModel,
        ChatGLMCausalLMModel,
        ErnieCausalLMModel,
        Gemma2CausalLMModel,
        Gemma3CausalLMModel,
        Gemma3MultiModalModel,
        GemmaCausalLMModel,
        GPTOSSCausalLMModel,
        GraniteCausalLMModel,
        InternLM2CausalLMModel,
        MoECausalLMModel,
        NemotronCausalLMModel,
        OLMo2CausalLMModel,
        OLMoCausalLMModel,
        Phi3CausalLMModel,
        Phi3MoECausalLMModel,
        Phi3SmallCausalLMModel,
        Phi3VCausalLMModel,
        Phi4MMMultiModalModel,
        PhiCausalLMModel,
        Qwen3CausalLMModel,
        Qwen3VLCausalLMModel,
        Qwen3VLTextModel,
        Qwen25VLCausalLMModel,
        Qwen25VLTextModel,
        QwenCausalLMModel,
        SmolLM3CausalLMModel,
        WhisperForConditionalGeneration,
    )
    from onnx_genai_models.models.bart import BartForConditionalGeneration
    from onnx_genai_models.models.bert import BertModel
    from onnx_genai_models.models.clip import CLIPVisionModel
    from onnx_genai_models.models.distilbert import DistilBertModel
    from onnx_genai_models.models.falcon import FalconCausalLMModel
    from onnx_genai_models.models.gpt2 import GPT2CausalLMModel
    from onnx_genai_models.models.llava import LLaVAModel
    from onnx_genai_models.models.opt import OPTCausalLMModel
    from onnx_genai_models.models.t5 import T5ForConditionalGeneration
    from onnx_genai_models.models.vit import ViTModel
    from onnx_genai_models.models.wav2vec2 import Wav2Vec2Model

    reg = ModelRegistry()

    # --- Text Generation (Llama-compatible) ---
    for name in (
        "llama",
        "mistral",
        "qwen2",
        "baichuan",
        "codegen2",
        "cohere",
        "cohere2",
        "command_r",
        "deepseek_v2",
        "deepseek_v3",
        "diffllama",
        "doge",
        "dots1",
        "exaone",
        "exaone4",
        "glm",
        "glm4",
        "helium",
        "hunyuan_v1_dense",
        "llama4_text",
        "ministral",
        "ministral3",
        "mistral3",
        "minicpm",
        "minicpm3",
        "nanochat",
        "openelm",
        "persimmon",
        "qwen3_5_text",
        "qwen3_next",
        "solar_open",
        "stablelm",
        "starcoder2",
        "yi",
        "youtu",
        "zamba",
    ):
        reg.register(name, CausalLMModel)

    # --- Text Generation (architecture-specific) ---
    for name, cls in {
        "bloom": FalconCausalLMModel,
        "chatglm": ChatGLMCausalLMModel,
        "ernie4_5": ErnieCausalLMModel,
        "falcon": FalconCausalLMModel,
        "gemma": GemmaCausalLMModel,
        "gemma2": Gemma2CausalLMModel,
        "gemma3_text": Gemma3CausalLMModel,
        "granite": GraniteCausalLMModel,
        "internlm2": InternLM2CausalLMModel,
        "nemotron": NemotronCausalLMModel,
        "olmo": OLMoCausalLMModel,
        "olmo2": OLMo2CausalLMModel,
        "olmo3": OLMo2CausalLMModel,
        "phi": PhiCausalLMModel,
        "phi3": Phi3CausalLMModel,
        "phi3small": Phi3SmallCausalLMModel,
        "qwen": QwenCausalLMModel,
        "qwen3": Qwen3CausalLMModel,
        "smollm3": SmolLM3CausalLMModel,
    }.items():
        reg.register(name, cls)

    # --- Mixture of Experts ---
    for name in (
        "arctic",
        "dbrx",
        "deepseek_v2_moe",
        "jamba",
        "jetmoe",
        "granitemoe",
        "mixtral",
        "olmoe",
        "qwen2_moe",
        "qwen3_moe",
    ):
        reg.register(name, MoECausalLMModel)
    reg.register("gptoss", GPTOSSCausalLMModel)
    reg.register("phimoe", Phi3MoECausalLMModel)

    # --- Multimodal ---
    for name in (
        "chameleon",
        "florence2",
        "fuyu",
        "idefics2",
        "idefics3",
        "instructblip",
        "internvl2",
        "llava",
        "llava_next",
        "llava_onevision",
        "molmo",
        "paligemma",
        "pixtral",
        "video_llava",
    ):
        reg.register(name, LLaVAModel, task="vision-language")
    reg.register("gemma3", Gemma3CausalLMModel)
    reg.register("gemma3_multimodal", Gemma3MultiModalModel, task="vision-language")
    reg.register("phi3v", Phi3VCausalLMModel, task="vision-language")
    reg.register("phi4mm", Phi4MMMultiModalModel, task="multimodal")
    reg.register("qwen2_5_vl", Qwen25VLCausalLMModel)
    reg.register("qwen2_5_vl_text", Qwen25VLTextModel)
    reg.register("qwen3_vl", Qwen3VLCausalLMModel, task="qwen3-vl-vision-language")
    reg.register("qwen3_vl_text", Qwen3VLTextModel)

    # --- Speech ---
    reg.register(
        "whisper",
        WhisperForConditionalGeneration,
        task="speech-to-text",
        config_class=WhisperConfig,
    )

    # --- Encoder-only ---
    for name in (
        "albert",
        "bert",
        "camembert",
        "deberta",
        "deberta-v2",
        "electra",
        "roberta",
        "xlm-roberta",
        "xlnet",
    ):
        reg.register(name, BertModel, task="feature-extraction")
    reg.register("distilbert", DistilBertModel, task="feature-extraction")

    # --- Absolute positional embeddings (non-RoPE) ---
    reg.register("gpt2", GPT2CausalLMModel)
    reg.register("opt", OPTCausalLMModel)

    # --- Encoder-decoder ---
    for name in (
        "bart",
        "bigbird_pegasus",
        "blenderbot",
        "blenderbot-small",
        "led",
        "m2m_100",
        "marian",
        "mbart",
        "nllb_moe",
        "pegasus",
        "plbart",
        "prophetnet",
    ):
        reg.register(name, BartForConditionalGeneration, task="seq2seq")
    for name in ("longt5", "mt5", "t5"):
        reg.register(name, T5ForConditionalGeneration, task="seq2seq")

    # --- Vision ---
    for name in ("beit", "deit", "dinov2", "swin", "vit"):
        reg.register(name, ViTModel, task="image-classification")
    for name in ("clip_vision_model", "siglip_vision_model"):
        reg.register(name, CLIPVisionModel, task="image-classification")

    # --- Audio ---
    for name in ("musicgen", "seamless_m4t", "speecht5", "wav2vec2", "hubert", "wavlm"):
        reg.register(name, Wav2Vec2Model, task="audio-feature-extraction")

    return reg


#: The default model registry with all built-in architectures.
registry: ModelRegistry = _create_default_registry()

# Backward-compatible alias
MODEL_MAP = registry._map


# ---------------------------------------------------------------------------
# Diffusers pipeline support
# ---------------------------------------------------------------------------

#: Mapping of diffusers ``_class_name`` to (module_class, config_class, task_name).
#: Each entry maps a diffusers component class to the onnx-genai-models
#: module class, config parser, and task used to build the ONNX graph.
_DIFFUSERS_CLASS_MAP: dict[str, tuple[type, type, str]] = {}


def _init_diffusers_class_map() -> None:
    """Lazily populate the diffusers class map on first use."""
    if _DIFFUSERS_CLASS_MAP:
        return

    from onnx_genai_models._diffusers_configs import (
        QwenImageConfig,
        QwenImageVAEConfig,
        VAEConfig,
    )
    from onnx_genai_models.models.flux_sd3 import (
        FluxConfig,
        FluxTransformer2DModel,
        SD3Config,
        SD3Transformer2DModel,
    )
    from onnx_genai_models.models.qwen_image import QwenImageTransformer2DModel
    from onnx_genai_models.models.qwen_image_vae import AutoencoderKLQwenImageModel
    from onnx_genai_models.models.vae import AutoencoderKLModel

    _DIFFUSERS_CLASS_MAP.update(
        {
            "FluxTransformer2DModel": (FluxTransformer2DModel, FluxConfig, "denoising"),
            "SD3Transformer2DModel": (SD3Transformer2DModel, SD3Config, "denoising"),
            "QwenImageTransformer2DModel": (
                QwenImageTransformer2DModel,
                QwenImageConfig,
                "denoising",
            ),
            "AutoencoderKL": (AutoencoderKLModel, VAEConfig, "vae"),
            "AutoencoderKLQwenImage": (
                AutoencoderKLQwenImageModel,
                QwenImageVAEConfig,
                "qwen-image-vae",
            ),
        }
    )


def _load_diffusers_pipeline_index(model_id: str) -> dict | None:
    """Try to load a diffusers ``model_index.json`` from HuggingFace.

    Returns the parsed JSON dict, or ``None`` if not found.
    """
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id=model_id, filename="model_index.json")
    except Exception:
        return None

    with open(path) as f:
        return json.load(f)


def _download_diffusers_component_weights(
    model_id: str, component_name: str
) -> dict[str, torch.Tensor]:
    """Download weights for a specific component of a diffusers pipeline.

    Diffusers pipelines store weights in subdirectories using either
    ``diffusion_pytorch_model.safetensors`` (standard) or ``model.safetensors``
    as the weight filename. Sharded weights use a corresponding
    ``.index.json`` file.
    """
    import safetensors.torch
    from huggingface_hub import hf_hub_download

    prefix = f"{component_name}/"
    # Diffusers uses two naming conventions for weight files
    weight_basenames = ["diffusion_pytorch_model", "model"]

    all_files = None
    for basename in weight_basenames:
        try:
            index_path = hf_hub_download(
                repo_id=model_id,
                filename=f"{prefix}{basename}.safetensors.index.json",
            )
            with open(index_path) as f:
                index = json.load(f)
            all_files = sorted(set(index["weight_map"].values()))
            break
        except Exception as e:
            if "Entry Not Found" not in str(e) and "404" not in str(e):
                raise
            continue

    if all_files is None:
        # No index file found — try single-file weights
        for basename in weight_basenames:
            try:
                hf_hub_download(
                    repo_id=model_id,
                    filename=f"{prefix}{basename}.safetensors",
                )
                all_files = [f"{basename}.safetensors"]
                break
            except Exception as e:
                if "Entry Not Found" not in str(e) and "404" not in str(e):
                    raise
                continue

    if all_files is None:
        raise FileNotFoundError(
            f"Could not find weight files for component '{component_name}' "
            f"in '{model_id}'. Tried diffusion_pytorch_model.safetensors "
            f"and model.safetensors."
        )

    paths = []
    print(f"Downloading {len(all_files)} weight files for {component_name}...")
    for tensor_file in all_files:
        paths.append(hf_hub_download(repo_id=model_id, filename=f"{prefix}{tensor_file}"))

    state_dict: dict[str, torch.Tensor] = {}
    for path in tqdm.tqdm(paths, desc=f"Loading {component_name} weights"):
        state_dict.update(safetensors.torch.load_file(path))
    return state_dict


def _load_diffusers_component_config(model_id: str, component_name: str) -> dict:
    """Load the config.json for a specific diffusers pipeline component."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=model_id, filename=f"{component_name}/config.json")
    with open(path) as f:
        return json.load(f)


def build_diffusers_pipeline(
    model_id: str,
    *,
    dtype: str | ir.DataType | None = None,
    opset_version: int = 23,
    load_weights: bool = True,
) -> ModelPackage:
    """Build ONNX models for all supported components in a diffusers pipeline.

    Parses the pipeline's ``model_index.json`` and builds each neural network
    component (transformer, VAE, etc.) as a separate ONNX model in the
    returned :class:`ModelPackage`.

    Components that are not neural networks (schedulers, tokenizers) or that
    don't have a registered ONNX model class are skipped.

    Args:
        model_id: HuggingFace model repository ID for a diffusers pipeline.
        dtype: Override the model dtype.
        opset_version: ONNX opset version.
        load_weights: Whether to download and apply weights.

    Returns:
        A :class:`ModelPackage` containing the built component model(s).

    Raises:
        ValueError: If the model does not have a ``model_index.json``.
    """
    _init_diffusers_class_map()

    pipeline_index = _load_diffusers_pipeline_index(model_id)
    if pipeline_index is None:
        raise ValueError(
            f"'{model_id}' does not appear to be a diffusers pipeline "
            f"(no model_index.json found)."
        )

    if dtype is not None and isinstance(dtype, str):
        dtype = resolve_dtype(dtype)

    package = ModelPackage({})

    for component_name, component_info in pipeline_index.items():
        if component_name.startswith("_"):
            continue
        if not isinstance(component_info, list) or len(component_info) != 2:
            continue

        library, class_name = component_info
        if class_name not in _DIFFUSERS_CLASS_MAP:
            logger.info(
                "Skipping diffusers component '%s' (class '%s' from '%s' is not registered).",
                component_name,
                class_name,
                library,
            )
            continue

        module_class, config_class, task_name = _DIFFUSERS_CLASS_MAP[class_name]
        logger.info(
            "Building diffusers component '%s' (%s)...",
            component_name,
            class_name,
        )

        component_config_dict = _load_diffusers_component_config(model_id, component_name)
        config = config_class.from_diffusers(component_config_dict)

        if dtype is not None and hasattr(config, "dtype"):
            import dataclasses

            config = dataclasses.replace(config, dtype=dtype)

        model_module = module_class(config)
        resolved_task = get_task(task_name)

        if hasattr(resolved_task, "build_package"):
            sub_pkg = resolved_task.build_package(model_module, config, opset_version)
            for sub_name, sub_model in sub_pkg.items():
                _optimize(sub_model)
                sub_model.graph.name = f"{model_id}/{component_name}/{sub_name}"
                package[f"{component_name}_{sub_name}"] = sub_model
        else:
            onnx_model = resolved_task.build_graph(model_module, config, opset_version)
            _optimize(onnx_model)
            onnx_model.graph.name = f"{model_id}/{component_name}"
            package[component_name] = onnx_model

        if load_weights:
            state_dict = _download_diffusers_component_weights(model_id, component_name)
            if hasattr(model_module, "preprocess_weights"):
                state_dict = model_module.preprocess_weights(state_dict)
            for model in (
                [package[component_name]]
                if component_name in package
                else [v for k, v in package.items() if k.startswith(f"{component_name}_")]
            ):
                apply_weights(model, state_dict)

    if not package:
        raise ValueError(
            f"No supported neural network components found in '{model_id}'. "
            f"Supported diffusers classes: {sorted(_DIFFUSERS_CLASS_MAP)}."
        )

    return package


# ---------------------------------------------------------------------------
# Weight application
# ---------------------------------------------------------------------------


def apply_weights(model: ir.Model, state_dict: dict[str, torch.Tensor]) -> None:
    """Apply weights from a state dict to an ONNX model.

    When the weight dtype differs from the initializer's declared type,
    ``ir.LazyTensor`` is used to lazily cast the tensor at serialization
    time, avoiding eager memory allocation.

    Args:
        model: The ONNX IR model.
        state_dict: Mapping of parameter names to torch tensors.
    """
    for name, tensor in state_dict.items():
        if name not in model.graph.initializers:
            logger.debug(
                "Weight '%s' not found in the model. Skipped applying.",
                name,
            )
            continue

        initializer = model.graph.initializers[name]
        onnx_dtype = initializer.dtype
        assert onnx_dtype is not None
        target_dtype = tensor_adapters.to_torch_dtype(onnx_dtype)

        if tensor.dtype != target_dtype:

            def tensor_func(t=tensor, dt=target_dtype, n=name) -> tensor_adapters.TorchTensor:
                return tensor_adapters.TorchTensor(t.to(dt), name=n)

            ir_tensor = ir.LazyTensor(
                tensor_func,
                dtype=onnx_dtype,
                shape=ir.Shape(tensor.shape),
                name=name,
            )
        else:
            ir_tensor = tensor_adapters.TorchTensor(tensor, name)
        initializer.const_value = ir_tensor


# ---------------------------------------------------------------------------
# Public build API
# ---------------------------------------------------------------------------

_DEFAULT_PASSES = [
    common_passes.IdentityEliminationPass(),
    common_passes.LiftConstantsToInitializersPass(),
    # common_passes.DeduplicateInitializersPass(),
    common_passes.CommonSubexpressionEliminationPass(),
    common_passes.RemoveUnusedNodesPass(),
    common_passes.RemoveUnusedOpsetsPass(),
]


def _optimize(model: ir.Model) -> None:
    """Apply default optimization passes to a model in-place."""
    pass_ = ir.passes.PassManager(_DEFAULT_PASSES, steps=2)
    pass_(model)


# Mapping of short dtype names to ONNX IR dtypes
DTYPE_MAP: dict[str, ir.DataType] = {
    "f32": ir.DataType.FLOAT,
    "float32": ir.DataType.FLOAT,
    "f16": ir.DataType.FLOAT16,
    "float16": ir.DataType.FLOAT16,
    "bf16": ir.DataType.BFLOAT16,
    "bfloat16": ir.DataType.BFLOAT16,
}


def resolve_dtype(dtype: str | ir.DataType | None) -> ir.DataType | None:
    """Resolve a dtype string to an ``ir.DataType``.

    Args:
        dtype: A dtype string (e.g. ``"f16"``), an ``ir.DataType``, or ``None``.

    Returns:
        The resolved ``ir.DataType``, or ``None`` if *dtype* is ``None``.

    Raises:
        ValueError: If the dtype string is not recognised.
    """
    if dtype is None or isinstance(dtype, ir.DataType):
        return dtype
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype '{dtype}'. Available: {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[dtype]


def _cast_module_dtype(module: nn.Module, dtype: ir.DataType) -> None:
    """Cast all FLOAT parameters in a module to the target dtype before graph building.

    This must be called **before** tracing/building the graph so that ONNX
    type inference propagates the correct dtype through all intermediate
    values. For parameters with precomputed ``const_value`` (e.g. RoPE
    caches), the underlying data is also cast.

    Only recasts parameters that are currently FLOAT (float32). Integer
    parameters and non-float types are left unchanged.
    """
    if dtype == ir.DataType.FLOAT:
        return
    torch_dtype = tensor_adapters.to_torch_dtype(dtype)
    for param in module.parameters():
        if param.dtype != ir.DataType.FLOAT:
            continue
        param.type = ir.TensorType(dtype)
        if param.const_value is not None:
            cast_tensor = torch.from_numpy(param.const_value.numpy()).to(torch_dtype)
            param.const_value = tensor_adapters.TorchTensor(cast_tensor)


def build_from_module(
    module: nn.Module,
    config: BaseModelConfig,
    task: str | ModelTask = "text-generation",
    *,
    opset_version: int = 23,
) -> ir.Model:
    """Build an ONNX model from a module instance and config.

    Use this when you have a custom :class:`onnxscript.nn.Module` or want
    full control over module construction. The model dtype is determined
    by ``config.dtype``.

    Args:
        module: An ``onnxscript.nn.Module`` instance. Its ``forward()``
            signature must be compatible with the task.
        config: Architecture configuration. The ``dtype`` field controls
            the target precision for model weights.
        task: The model task. Either a task name string
            (e.g. ``"text-generation"``) or a :class:`ModelTask` instance.
        opset_version: ONNX opset version.

    Returns:
        The built ONNX IR model.

    Example::

        from onnxscript import nn
        from onnx_genai_models import ArchitectureConfig, build_from_module

        class MyModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                # ... define layers ...

            def forward(self, op, input_ids, attention_mask,
                        position_ids, past_key_values):
                # ... build graph ...
                return logits, present_key_values

        config = ArchitectureConfig(vocab_size=32000, hidden_size=4096, ...)
        model = build_from_module(MyModel(config), config)
    """
    _cast_module_dtype(module, config.dtype)
    resolved_task = get_task(task)
    model = resolved_task.build_graph(module, config, opset_version)
    _optimize(model)
    return model


def build(
    model_id: str,
    task: str | ModelTask | None = None,
    *,
    module_class: type[nn.Module] | None = None,
    dtype: str | ir.DataType | None = None,
    opset_version: int = 23,
    load_weights: bool = True,
    trust_remote_code: bool = False,
) -> ir.Model:
    """Build an ONNX model from a HuggingFace model ID.

    This is the main entry point for building models. It downloads the
    model configuration (and optionally weights) from HuggingFace Hub,
    selects the appropriate module class, and builds the ONNX graph.

    The model dtype is auto-detected from the HuggingFace config's
    ``torch_dtype`` field unless overridden by *dtype*.

    Args:
        model_id: HuggingFace model repository ID
            (e.g. ``"meta-llama/Llama-3-8B"``).
        task: The model task. Either a task name string
            (e.g. ``"text-generation"``) or a :class:`ModelTask` instance.
            When ``None``, the task is auto-detected from the model type.
        module_class: Custom module class to use instead of the auto-detected
            one. The class must accept an :class:`ArchitectureConfig` as its
            constructor argument and have a ``forward()`` method compatible
            with the task.
        dtype: Override the model dtype. Accepts short names (``"f32"``,
            ``"f16"``, ``"bf16"``) or :class:`ir.DataType` values.
            When ``None``, the dtype is auto-detected from the HuggingFace
            config.
        opset_version: ONNX opset version.
        load_weights: Whether to download and apply weights from HuggingFace.
        trust_remote_code: Whether to trust remote code when loading the
            HuggingFace config.

    Returns:
        The built ONNX IR model.

    Example::

        from onnx_genai_models import build

        # Auto-detect architecture and task
        model = build("meta-llama/Llama-3-8B")

        # With custom module
        model = build("meta-llama/Llama-3-8B", module_class=MyModule)

        # Skeleton only (no weights)
        model = build("meta-llama/Llama-3-8B", load_weights=False)

        # Force float32 for CPU inference
        model = build("meta-llama/Llama-3-8B", dtype="f32")
    """
    import dataclasses

    import transformers

    try:
        hf_config = transformers.AutoConfig.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
    except (ValueError, OSError):
        # Not a transformers model — try diffusers pipeline (returns first component)
        import warnings

        pkg = build_diffusers_pipeline(
            model_id,
            dtype=dtype,
            opset_version=opset_version,
            load_weights=load_weights,
        )
        if len(pkg) > 1:
            warnings.warn(
                f"'{model_id}' is a diffusers pipeline with {len(pkg)} components "
                f"({', '.join(pkg.keys())}), but build() returns only the first. "
                f"Use build_package() to get all components.",
                stacklevel=2,
            )
        # Return the first (or only) model from the package
        return next(iter(pkg.values()))

    model_type = hf_config.model_type
    parent_config = hf_config
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config

    if module_class is None:
        module_class = registry.get(model_type)

    config = _config_from_hf(hf_config, parent_config=parent_config, module_class=module_class)

    if dtype is not None:
        dtype = resolve_dtype(dtype)
        config = dataclasses.replace(config, dtype=dtype)

    if task is None:
        task = _default_task_for_model(model_type)

    model_module = module_class(config)
    onnx_model = build_from_module(model_module, config, task, opset_version=opset_version)
    onnx_model.graph.name = model_id

    if load_weights:
        _load_and_apply_weights(model_id, model_module, onnx_model)

    return onnx_model


def build_package_from_module(
    module: nn.Module,
    config: BaseModelConfig,
    task: str | ModelTask = "text-generation",
    *,
    opset_version: int = 23,
) -> ModelPackage:
    """Build a :class:`ModelPackage` from a module instance and config.

    Like :func:`build_from_module`, but returns a :class:`ModelPackage`
    that may contain multiple component models (e.g. for multimodal).
    The model dtype is determined by ``config.dtype``.

    Args:
        module: An ``onnxscript.nn.Module`` instance.
        config: Architecture configuration. The ``dtype`` field controls
            the target precision for model weights.
        task: The model task (string name or :class:`ModelTask` instance).
        opset_version: ONNX opset version.

    Returns:
        A :class:`ModelPackage` containing the built model(s).
    """
    _cast_module_dtype(module, config.dtype)
    resolved_task = get_task(task)
    package = resolved_task.build_package(module, config, opset_version)
    for model in package.values():
        _optimize(model)
    return package


def build_package(
    model_id: str,
    task: str | ModelTask | None = None,
    *,
    module_class: type[nn.Module] | None = None,
    dtype: str | ir.DataType | None = None,
    opset_version: int = 23,
    load_weights: bool = True,
    trust_remote_code: bool = False,
) -> ModelPackage:
    """Build a :class:`ModelPackage` from a HuggingFace model ID.

    Like :func:`build`, but returns a :class:`ModelPackage` that may contain
    multiple component models (e.g. for multimodal architectures).

    The model dtype is auto-detected from the HuggingFace config's
    ``torch_dtype`` field unless overridden by *dtype*.

    Args:
        model_id: HuggingFace model repository ID.
        task: The model task (string name or :class:`ModelTask` instance).
            When ``None``, the task is auto-detected from the model type.
        module_class: Custom module class override.
        dtype: Override the model dtype. Accepts short names (``"f32"``,
            ``"f16"``, ``"bf16"``) or :class:`ir.DataType` values.
            When ``None``, the dtype is auto-detected.
        opset_version: ONNX opset version.
        load_weights: Whether to download and apply weights.
        trust_remote_code: Whether to trust remote code when loading the
            HuggingFace config.

    Returns:
        A :class:`ModelPackage` containing the built model(s).

    Example::

        from onnx_genai_models import build_package

        pkg = build_package("meta-llama/Llama-3-8B")
        pkg.save("/output/llama/")

        # Multi-component models produce multiple .onnx files
        pkg = build_package("microsoft/Phi-4-multimodal")
        for name, model in pkg.items():
            print(f"{name}: {model.graph.num_nodes()} nodes")
    """
    import dataclasses

    import transformers

    try:
        hf_config = transformers.AutoConfig.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
    except (ValueError, OSError):
        # Not a transformers model — try diffusers pipeline
        return build_diffusers_pipeline(
            model_id,
            dtype=dtype,
            opset_version=opset_version,
            load_weights=load_weights,
        )

    model_type = hf_config.model_type
    parent_config = hf_config
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config

    if module_class is None:
        module_class = registry.get(model_type)

    config = _config_from_hf(hf_config, parent_config=parent_config, module_class=module_class)

    if dtype is not None:
        dtype = resolve_dtype(dtype)
        config = dataclasses.replace(config, dtype=dtype)

    if task is None:
        task = _default_task_for_model(model_type)

    model_module = module_class(config)
    pkg = build_package_from_module(model_module, config, task, opset_version=opset_version)

    # Set graph names
    for name, model in pkg.items():
        model.graph.name = f"{model_id}/{name}"

    if load_weights:
        state_dict = _download_weights(model_id)
        if hasattr(model_module, "preprocess_weights"):
            state_dict = model_module.preprocess_weights(state_dict)
        pkg.apply_weights(state_dict)

    return pkg


def _download_weights(model_id: str) -> dict[str, torch.Tensor]:
    """Download weights from HuggingFace and return as a state dict."""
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

    paths = []
    print(f"Downloading {len(all_files)} safetensors files...")
    for tensor_file in all_files:
        paths.append(hf_hub_download(repo_id=model_id, filename=tensor_file))

    state_dict: dict[str, torch.Tensor] = {}
    for path in tqdm.tqdm(paths, desc="Loading weights"):
        state_dict.update(safetensors.torch.load_file(path))
    return state_dict


def _load_and_apply_weights(
    model_id: str, model_module: nn.Module, onnx_model: ir.Model
) -> None:
    """Download weights from HuggingFace and apply them to the model."""
    state_dict = _download_weights(model_id)

    if hasattr(model_module, "preprocess_weights"):
        state_dict = model_module.preprocess_weights(state_dict)

    apply_weights(onnx_model, state_dict)
