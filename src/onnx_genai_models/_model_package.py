# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

"""ModelPackage: a collection of named ONNX models forming a complete model.

For text-only models, a package contains a single component (e.g. ``"model"``).
For multimodal models, it may contain multiple (e.g. ``"vision_encoder"``,
``"text_decoder"``).

Example::

    from onnx_genai_models import build

    pkg = build("meta-llama/Llama-3-8B")
    pkg["model"]              # ir.Model
    pkg.save("/output/llama/")  # saves model.onnx + model.onnx.data
"""

from __future__ import annotations

__all__ = ["ModelPackage"]

import logging
import os
from collections import UserDict
from collections.abc import Callable

import onnx_ir as ir
import torch
import tqdm
from onnx_ir import tensor_adapters

logger = logging.getLogger(__name__)


class ModelPackage(UserDict[str, ir.Model]):
    """A dict-like collection of named ``ir.Model`` objects.

    Attributes:
        config: The architecture configuration used to build the models,
            or ``None`` if not available (e.g. after :meth:`load`).
    """

    def __init__(
        self,
        models: dict[str, ir.Model] | None = None,
        config: object | None = None,
    ) -> None:
        super().__init__(models or {})
        self.config = config

    def __repr__(self) -> str:
        names = ", ".join(repr(k) for k in self.data)
        return f"ModelPackage({{{names}}})"

    # -- Persistence -------------------------------------------------------

    def save(
        self,
        directory: str,
        *,
        external_data: str = "onnx",
        max_shard_size_bytes: int | None = None,
        components: Callable[[str], bool] | None = None,
        progress_bar: bool = True,
    ) -> None:
        """Save all component models to a directory.

        Each model is saved as ``{name}.onnx`` in the directory.

        Args:
            directory: Path to the output directory (created if needed).
            external_data: External data format. ``"onnx"`` (default) saves
                weights to ``{name}.onnx.data``. ``"safetensors"`` saves
                weights in safetensors format.
            max_shard_size_bytes: Maximum shard size in bytes for safetensors
                format.  Only used when *external_data* is ``"safetensors"``.
            components: Optional predicate ``(name) -> bool`` that selects
                which components to save.  When ``None`` (default), all
                components are saved.  Examples::

                    # Allow list
                    components=lambda name: name in {"transformer", "vae"}
                    # Block list
                    components=lambda name: name != "text_encoder"

            progress_bar: Whether to display a tqdm progress bar while
                saving tensors.  Defaults to ``True``.

        Raises:
            ValueError: If *external_data* is not ``"onnx"`` or
                ``"safetensors"``.
        """
        if external_data not in {"onnx", "safetensors"}:
            raise ValueError(
                f"Unknown external_data format {external_data!r}. "
                "Expected 'onnx' or 'safetensors'."
            )
        os.makedirs(directory, exist_ok=True)
        callback = _make_progress_callback() if progress_bar else None
        for name, model in self.data.items():
            if components is not None and not components(name):
                continue
            path = os.path.join(directory, f"{name}.onnx")
            if external_data == "safetensors":
                ir.save_safetensors(
                    model,
                    path,
                    max_shard_size_bytes=max_shard_size_bytes,
                    callback=callback,
                )
            else:
                data_name = f"{name}.onnx.data"
                ir.save(model, path, external_data=data_name, callback=callback)

    @classmethod
    def load(cls, directory: str) -> ModelPackage:
        """Load all ``.onnx`` files from a directory into a package.

        Args:
            directory: Path to the directory containing ``.onnx`` files.

        Returns:
            A new ``ModelPackage`` with one entry per ``.onnx`` file,
            keyed by filename without extension.
        """
        models: dict[str, ir.Model] = {}
        for filename in sorted(os.listdir(directory)):
            if filename.endswith(".onnx"):
                name = filename.removesuffix(".onnx")
                models[name] = ir.load(os.path.join(directory, filename))
        return cls(models)

    # -- Weight application ------------------------------------------------

    def apply_weights(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix_map: dict[str, str] | None = None,
    ) -> None:
        """Apply weights from a state dict across component models.

        For single-component packages, all weights are applied to the sole
        model. For multi-component packages, use ``prefix_map`` to route
        weights by prefix to the correct component.

        Args:
            state_dict: Mapping of parameter names to torch tensors.
            prefix_map: Optional mapping from weight-name prefix to component
                name. For example::

                    {"model.vision": "vision_encoder", "model.language": "text_decoder"}

                Weights whose name starts with a prefix are applied to the
                named component (with the prefix stripped). Unmatched weights
                are applied to all components.
        """
        if len(self.data) == 1:
            # Single component — apply all weights directly
            model = next(iter(self.data.values()))
            _apply_weights_to_model(model, state_dict)
            return

        if prefix_map is None:
            # No routing info — try every weight against every model
            for model in self.data.values():
                _apply_weights_to_model(model, state_dict)
            return

        # Route by prefix
        routed: dict[str, dict[str, torch.Tensor]] = {name: {} for name in self.data}
        unmatched: dict[str, torch.Tensor] = {}

        for weight_name, tensor in state_dict.items():
            matched = False
            for prefix, component in prefix_map.items():
                if weight_name.startswith(prefix):
                    # Strip prefix and route
                    stripped = weight_name[len(prefix) :].lstrip(".")
                    routed[component][stripped] = tensor
                    matched = True
                    break
            if not matched:
                unmatched[weight_name] = tensor

        for component_name, component_weights in routed.items():
            _apply_weights_to_model(self.data[component_name], component_weights)

        # Try unmatched weights against all models
        if unmatched:
            for model in self.data.values():
                _apply_weights_to_model(model, unmatched)


def _make_progress_callback():
    """Create a tqdm progress-bar callback for ``ir.save``."""
    pbar = tqdm.tqdm()
    total_set = False

    def callback(tensor: ir.TensorProtocol, metadata: ir.external_data.CallbackInfo) -> None:
        nonlocal total_set
        if not total_set:
            pbar.total = metadata.total
            total_set = True
        pbar.update()
        pbar.set_description(
            f"Saving {tensor.name} ({tensor.dtype.short_name()}, {tensor.shape})"
        )

    return callback


def _apply_weights_to_model(model: ir.Model, state_dict: dict[str, torch.Tensor]) -> None:
    """Apply weights to a single model (internal helper).

    Uses ``ir.LazyTensor`` to lazily cast weights when the dtype doesn't
    match the graph's declared initializer type.
    """
    for name, tensor in state_dict.items():
        if name not in model.graph.initializers:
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
