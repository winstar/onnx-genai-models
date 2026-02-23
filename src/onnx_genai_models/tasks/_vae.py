# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""VAE encode/decode task for diffusers autoencoders.

Builds a ModelPackage with separate "encoder" and "decoder" ONNX graphs:
- "encoder": sample (image) → latent_dist (mean + logvar)
- "decoder": latent_sample → sample (reconstructed image)
"""

from __future__ import annotations

from onnxscript import ir

from onnx_genai_models._diffusers_configs import VAEConfig
from onnx_genai_models._model_package import ModelPackage
from onnx_genai_models.tasks._base import _make_graph, _make_model


class VAETask:
    """Build VAE encoder and decoder ONNX graphs."""

    name = "vae"

    def build(
        self,
        module,
        config: VAEConfig,
        opset_version: int = 23,
    ) -> ModelPackage:
        pkg = ModelPackage()
        pkg["encoder"] = self._build_encoder_graph(module, config, opset_version)
        pkg["decoder"] = self._build_decoder_graph(module, config, opset_version)
        return pkg

    def _build_encoder_graph(
        self,
        module,
        config: VAEConfig,
        opset_version: int,
    ) -> ir.Model:
        sample = ir.Value(
            name="sample",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(("batch", config.in_channels, "height", "width")),
        )

        graph, builder = _make_graph([sample], opset_version, name="vae_encoder")
        op = builder.op

        hidden_states = module.encoder(op, sample=sample)
        if module.quant_conv is not None:
            hidden_states = module.quant_conv(op, hidden_states)

        hidden_states.name = "latent_dist"
        graph.outputs.append(hidden_states)

        return _make_model(graph, ir_version=9)

    def _build_decoder_graph(
        self,
        module,
        config: VAEConfig,
        opset_version: int,
    ) -> ir.Model:
        latent_sample = ir.Value(
            name="latent_sample",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(("batch", config.latent_channels, "height", "width")),
        )

        graph, builder = _make_graph([latent_sample], opset_version, name="vae_decoder")
        op = builder.op

        hidden_states = latent_sample
        if module.post_quant_conv is not None:
            hidden_states = module.post_quant_conv(op, hidden_states)
        hidden_states = module.decoder(op, latent_sample=hidden_states)

        hidden_states.name = "sample"
        graph.outputs.append(hidden_states)

        return _make_model(graph, ir_version=9)
