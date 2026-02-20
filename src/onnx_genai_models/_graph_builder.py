"""Graph builder utilities with unique output naming."""

from __future__ import annotations

from typing import Sequence

import onnx_ir as ir

from onnxscript._internal import builder as _builder
from onnxscript._internal.builder import GraphBuilder


class UniqueNameGraphBuilder(GraphBuilder):
    """GraphBuilder subclass that ensures unique output names.

    The base GraphBuilder uses op_type + module context for output names,
    which can collide when the same op type is called multiple times within
    a module. This subclass appends the node count to output names.
    """

    def _adapt_outputs(
        self, outputs: int | Sequence[str | ir.Value], op_type: str = ""
    ) -> Sequence[ir.Value]:
        if isinstance(outputs, int):
            count = self.graph.num_nodes()
            if outputs < 0:
                raise ValueError(
                    f"Number of outputs must be non-negative, got {outputs}"
                )
            if outputs == 1:
                name = (
                    f"{op_type}_output_{count}"
                    if op_type
                    else f"output_{count}"
                )
                return [ir.Value(name=self.qualify_name(name))]
            else:
                names = [
                    (
                        f"{op_type}_output{i}_{count}"
                        if op_type
                        else f"output{i}_{count}"
                    )
                    for i in range(outputs)
                ]
                return [ir.Value(name=self.qualify_name(n)) for n in names]
        return super()._adapt_outputs(outputs, op_type)
