# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

__all__ = [
    "AutoencoderKLModel",
    "BartForConditionalGeneration",
    "BertModel",
    "CausalLMModel",
    "CLIPVisionModel",
    "ControlNetModel",
    "DiTTransformer2DModel",
    "DistilBertModel",
    "ChatGLMCausalLMModel",
    "DeepSeekOCR2CausalLMModel",
    "DeepSeekV3CausalLMModel",
    "ErnieCausalLMModel",
    "FalconCausalLMModel",
    "FluxTransformer2DModel",
    "Gemma2CausalLMModel",
    "Gemma3CausalLMModel",
    "Gemma3MultiModalModel",
    "GemmaCausalLMModel",
    "GPT2CausalLMModel",
    "GPTOSSCausalLMModel",
    "GraniteCausalLMModel",
    "InternLM2CausalLMModel",
    "IPAdapterModel",
    "LLaVAModel",
    "MoECausalLMModel",
    "NemotronCausalLMModel",
    "OLMo2CausalLMModel",
    "OLMoCausalLMModel",
    "OPTCausalLMModel",
    "Phi3CausalLMModel",
    "Phi3MoECausalLMModel",
    "Phi3SmallCausalLMModel",
    "Phi4MMCausalLMModel",
    "Phi4MMMultiModalModel",
    "PhiCausalLMModel",
    "Qwen25VLCausalLMModel",
    "Qwen25VLDecoderModel",
    "Qwen25VLEmbeddingModel",
    "Qwen25VLTextModel",
    "Qwen25VLVisionEncoderModel",
    "Qwen3CausalLMModel",
    "Qwen3ASRForConditionalGeneration",
    "Qwen3TTSForConditionalGeneration",
    "Qwen35CausalLMModel",
    "Qwen35MoECausalLMModel",
    "Qwen35VL3ModelCausalLMModel",
    "Qwen35VLDecoderModel",
    "Qwen35VLTextModel",
    "Qwen3NextCausalLMModel",
    "Qwen3VL3ModelCausalLMModel",
    "Qwen3VLCausalLMModel",
    "Qwen3VLDecoderModel",
    "Qwen3VLEmbeddingModel",
    "Qwen3VLTextModel",
    "Qwen3VLVisionEncoderModel",
    "QwenCausalLMModel",
    "QwenImageTransformer2DModel",
    "AutoencoderKLQwenImageModel",
    "SD3Transformer2DModel",
    "SmolLM3CausalLMModel",
    "T2IAdapterModel",
    "T5ForConditionalGeneration",
    "UNet2DConditionModel",
    "VideoAutoencoderModel",
    "ViTModel",
    "Wav2Vec2Model",
    "WhisperForConditionalGeneration",
    "Qwen3TTSCodePredictorModel",
    "Qwen3TTSEmbeddingModel",
    "Qwen3TTSSpeakerEncoderModel",
    "Qwen3TTSTalkerDecoderModel",
    "Qwen3TTSCodecDecoderModel",
    "Qwen3TTSCodecEncoderModel",
    "Qwen3TTSTokenizerV2Model",
]

from onnx_genai_models.models.adapters import IPAdapterModel, T2IAdapterModel
from onnx_genai_models.models.bart import BartForConditionalGeneration
from onnx_genai_models.models.base import CausalLMModel
from onnx_genai_models.models.bert import BertModel
from onnx_genai_models.models.chatglm import ChatGLMCausalLMModel
from onnx_genai_models.models.clip import CLIPVisionModel
from onnx_genai_models.models.controlnet import ControlNetModel
from onnx_genai_models.models.deepseek import DeepSeekV3CausalLMModel
from onnx_genai_models.models.deepseek_ocr2 import DeepSeekOCR2CausalLMModel
from onnx_genai_models.models.distilbert import DistilBertModel
from onnx_genai_models.models.dit import DiTTransformer2DModel
from onnx_genai_models.models.ernie import ErnieCausalLMModel
from onnx_genai_models.models.falcon import FalconCausalLMModel
from onnx_genai_models.models.flux_sd3 import FluxTransformer2DModel, SD3Transformer2DModel
from onnx_genai_models.models.gemma import Gemma2CausalLMModel, GemmaCausalLMModel
from onnx_genai_models.models.gemma3 import Gemma3MultiModalModel
from onnx_genai_models.models.gemma3_text import Gemma3CausalLMModel
from onnx_genai_models.models.gpt2 import GPT2CausalLMModel
from onnx_genai_models.models.granite import GraniteCausalLMModel
from onnx_genai_models.models.internlm import InternLM2CausalLMModel
from onnx_genai_models.models.llava import LLaVAModel
from onnx_genai_models.models.moe import (
    GPTOSSCausalLMModel,
    MoECausalLMModel,
    Phi3MoECausalLMModel,
)
from onnx_genai_models.models.nemotron import NemotronCausalLMModel
from onnx_genai_models.models.olmo import OLMo2CausalLMModel, OLMoCausalLMModel
from onnx_genai_models.models.opt import OPTCausalLMModel
from onnx_genai_models.models.phi import (
    Phi3SmallCausalLMModel,
    Phi4MMCausalLMModel,
    Phi4MMMultiModalModel,
    PhiCausalLMModel,
)
from onnx_genai_models.models.phi3 import Phi3CausalLMModel
from onnx_genai_models.models.qwen import (
    Qwen3CausalLMModel,
    QwenCausalLMModel,
)
from onnx_genai_models.models.qwen3_asr import (
    Qwen3ASRForConditionalGeneration,
)
from onnx_genai_models.models.qwen3_next import Qwen3NextCausalLMModel
from onnx_genai_models.models.qwen3_tts import (
    Qwen3TTSCodePredictorModel,
    Qwen3TTSEmbeddingModel,
    Qwen3TTSForConditionalGeneration,
    Qwen3TTSSpeakerEncoderModel,
    Qwen3TTSTalkerDecoderModel,
)
from onnx_genai_models.models.qwen3_tts_tokenizer import (
    Qwen3TTSCodecDecoderModel,
    Qwen3TTSCodecEncoderModel,
    Qwen3TTSTokenizerV2Model,
)
from onnx_genai_models.models.qwen35 import (
    Qwen35CausalLMModel,
    Qwen35MoECausalLMModel,
    Qwen35VL3ModelCausalLMModel,
    Qwen35VLDecoderModel,
    Qwen35VLTextModel,
)
from onnx_genai_models.models.qwen_image import QwenImageTransformer2DModel
from onnx_genai_models.models.qwen_image_vae import AutoencoderKLQwenImageModel
from onnx_genai_models.models.qwen_vl import (
    Qwen3VL3ModelCausalLMModel,
    Qwen3VLCausalLMModel,
    Qwen3VLDecoderModel,
    Qwen3VLEmbeddingModel,
    Qwen3VLTextModel,
    Qwen3VLVisionEncoderModel,
    Qwen25VLCausalLMModel,
    Qwen25VLDecoderModel,
    Qwen25VLEmbeddingModel,
    Qwen25VLTextModel,
    Qwen25VLVisionEncoderModel,
)
from onnx_genai_models.models.smollm import SmolLM3CausalLMModel
from onnx_genai_models.models.t5 import T5ForConditionalGeneration
from onnx_genai_models.models.unet import UNet2DConditionModel
from onnx_genai_models.models.vae import AutoencoderKLModel
from onnx_genai_models.models.video_vae import VideoAutoencoderModel
from onnx_genai_models.models.vit import ViTModel
from onnx_genai_models.models.wav2vec2 import Wav2Vec2Model
from onnx_genai_models.models.whisper import WhisperForConditionalGeneration
