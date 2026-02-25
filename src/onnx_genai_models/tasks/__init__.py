# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""Model tasks that define graph I/O structure for different use cases.

A ModelTask encapsulates how to wire an onnxscript.nn.Module into an ONNX
graph: what inputs to create, how to invoke the module, and how to name
the outputs. Different tasks produce models with different I/O contracts.

Example::

    from onnx_genai_models.tasks import CausalLMTask
    from onnx_genai_models import build_from_module

    task = CausalLMTask()
    model = build_from_module(my_module, config, task=task)
"""

from __future__ import annotations

__all__ = [
    "AdapterTask",
    "AudioFeatureExtractionTask",
    "CausalLMTask",
    "CodecTask",
    "ControlNetTask",
    "DenoisingTask",
    "FeatureExtractionTask",
    "HybridCausalLMTask",
    "HybridQwenVLTask",
    "ImageClassificationTask",
    "ModelTask",
    "MultiModalTask",
    "OPSET_VERSION",
    "Qwen3VLVisionLanguageTask",
    "QwenImageVAETask",
    "QwenVLTask",
    "Seq2SeqTask",
    "SpeechLanguageTask",
    "SpeechToTextTask",
    "TASK_REGISTRY",
    "TTSTask",
    "VAETask",
    "VisionLanguageTask",
    "get_task",
]

from onnx_genai_models.tasks._adapter import AdapterTask
from onnx_genai_models.tasks._audio_feature_extraction import AudioFeatureExtractionTask
from onnx_genai_models.tasks._base import OPSET_VERSION, ModelTask
from onnx_genai_models.tasks._causal_lm import CausalLMTask, HybridCausalLMTask
from onnx_genai_models.tasks._codec import CodecTask
from onnx_genai_models.tasks._controlnet import ControlNetTask
from onnx_genai_models.tasks._denoising import DenoisingTask
from onnx_genai_models.tasks._feature_extraction import FeatureExtractionTask
from onnx_genai_models.tasks._image_classification import ImageClassificationTask
from onnx_genai_models.tasks._multimodal import MultiModalTask
from onnx_genai_models.tasks._qwen_image_vae import QwenImageVAETask
from onnx_genai_models.tasks._seq2seq import Seq2SeqTask
from onnx_genai_models.tasks._speech_language import SpeechLanguageTask
from onnx_genai_models.tasks._speech_to_text import SpeechToTextTask
from onnx_genai_models.tasks._tts import TTSTask
from onnx_genai_models.tasks._vae import VAETask
from onnx_genai_models.tasks._vision_language import Qwen3VLVisionLanguageTask
from onnx_genai_models.tasks._vision_language_3model import (
    HybridQwenVLTask,
    QwenVLTask,
    VisionLanguageTask,
)

# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: dict[str, type[ModelTask]] = {
    "adapter": AdapterTask,
    "audio-feature-extraction": AudioFeatureExtractionTask,
    "codec": CodecTask,
    "controlnet": ControlNetTask,
    "denoising": DenoisingTask,
    "feature-extraction": FeatureExtractionTask,
    "image-classification": ImageClassificationTask,
    "seq2seq": Seq2SeqTask,
    "text-generation": CausalLMTask,
    "hybrid-text-generation": HybridCausalLMTask,
    "vae": VAETask,
    "qwen-image-vae": QwenImageVAETask,
    "vision-language": VisionLanguageTask,
    "qwen-vl": QwenVLTask,
    "hybrid-qwen-vl": HybridQwenVLTask,
    "qwen3-vl-vision-language": Qwen3VLVisionLanguageTask,
    "multimodal": MultiModalTask,
    "speech-language": SpeechLanguageTask,
    "speech-to-text": SpeechToTextTask,
    "tts": TTSTask,
}


def get_task(task: str | ModelTask) -> ModelTask:
    """Resolve a task name or instance to a ModelTask.

    Args:
        task: Either a task name string (e.g. ``"text-generation"``) or
            a ``ModelTask`` instance.

    Returns:
        A ``ModelTask`` instance.

    Raises:
        ValueError: If the task name is not registered.
    """
    if isinstance(task, ModelTask):
        return task
    if task not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{task}'. Available tasks: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[task]()
