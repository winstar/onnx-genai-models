"""ModelPackage: a collection of named ONNX models forming a complete model.

For text-only models, a package contains a single component (e.g. ``"model"``).
For multimodal models, it may contain multiple (e.g. ``"vision_encoder"``,
``"text_decoder"``).

Example::

    from onnx_genai_models import build_package

    pkg = build_package("meta-llama/Llama-3-8B")
    pkg["model"]              # ir.Model
    pkg.save("/output/llama/")  # saves model.onnx
"""

from __future__ import annotations

__all__ = ["ModelPackage"]

import logging
import os
from collections.abc import Iterator

import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters

logger = logging.getLogger(__name__)


class ModelPackage:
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
        self._models: dict[str, ir.Model] = dict(models) if models else {}
        self.config = config

    # -- Dict-like access --------------------------------------------------

    def __getitem__(self, name: str) -> ir.Model:
        return self._models[name]

    def __setitem__(self, name: str, model: ir.Model) -> None:
        self._models[name] = model

    def __delitem__(self, name: str) -> None:
        del self._models[name]

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def __iter__(self) -> Iterator[str]:
        return iter(self._models)

    def __len__(self) -> int:
        return len(self._models)

    def __repr__(self) -> str:
        names = ", ".join(repr(k) for k in self._models)
        return f"ModelPackage({{{names}}})"

    def keys(self):
        return self._models.keys()

    def values(self):
        return self._models.values()

    def items(self):
        return self._models.items()

    # -- Persistence -------------------------------------------------------

    def save(self, directory: str) -> None:
        """Save all component models to a directory.

        Each model is saved as ``{name}.onnx`` in the directory.

        Args:
            directory: Path to the output directory (created if needed).
        """
        os.makedirs(directory, exist_ok=True)
        for name, model in self._models.items():
            path = os.path.join(directory, f"{name}.onnx")
            ir.save(model, path)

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
        if len(self._models) == 1:
            # Single component — apply all weights directly
            model = next(iter(self._models.values()))
            _apply_weights_to_model(model, state_dict)
            return

        if prefix_map is None:
            # No routing info — try every weight against every model
            for model in self._models.values():
                _apply_weights_to_model(model, state_dict)
            return

        # Route by prefix
        routed: dict[str, dict[str, torch.Tensor]] = {
            name: {} for name in self._models
        }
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
            _apply_weights_to_model(
                self._models[component_name], component_weights
            )

        # Try unmatched weights against all models
        if unmatched:
            for model in self._models.values():
                _apply_weights_to_model(model, unmatched)


def _apply_weights_to_model(
    model: ir.Model, state_dict: dict[str, torch.Tensor]
) -> None:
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

            def tensor_func(
                t=tensor, dt=target_dtype, n=name
            ) -> tensor_adapters.TorchTensor:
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
