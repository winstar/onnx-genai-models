"""ONNX Runtime inference session wrapper for ir.Model objects."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx_ir as ir
import onnxruntime as ort


class OnnxModelSession:
    """Wraps an onnxruntime.InferenceSession for an ir.Model.

    Serializes the model to a temporary file and creates an ORT session.
    Provides a simple ``run()`` interface that accepts and returns numpy arrays.

    Example::

        from onnx_genai_models._testing.ort_inference import OnnxModelSession

        session = OnnxModelSession(model)
        outputs = session.run({"input_ids": np.array([[1, 2, 3]])})
        logits = outputs["logits"]
    """

    def __init__(
        self,
        model: ir.Model,
        providers: list[str] | None = None,
    ):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._model_path = str(Path(self._tmpdir.name) / "model.onnx")
        external_data_path = str(Path(self._tmpdir.name) / "model.onnx.data")
        ir.save(model, self._model_path, external_data=external_data_path)

        if providers is None:
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(
            self._model_path, providers=providers
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]

    @property
    def input_names(self) -> list[str]:
        return self._input_names

    @property
    def output_names(self) -> list[str]:
        return self._output_names

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run inference and return outputs as a name→array dict.

        Args:
            feeds: Input name → numpy array mapping. Only inputs present
                in the model are used; extra keys are ignored.

        Returns:
            Dict mapping output names to numpy arrays.
        """
        # Filter to only inputs the model expects
        filtered = {k: v for k, v in feeds.items() if k in self._input_names}
        raw_outputs = self._session.run(self._output_names, filtered)
        return dict(zip(self._output_names, raw_outputs))

    def close(self) -> None:
        self._tmpdir.cleanup()

    def __del__(self) -> None:
        self.close()
