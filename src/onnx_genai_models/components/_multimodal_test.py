"""Tests for multimodal components."""
from __future__ import annotations

from onnx_genai_models._testing import (
    create_test_builder,
    create_test_input,
)
from onnx_genai_models.components._multimodal import InputMixer, MultiModalProjector


class TestMultiModalProjector:
    def test_has_norm_and_projection(self):
        proj = MultiModalProjector(vision_hidden_size=64, text_hidden_size=128)
        param_names = [n for n, _ in proj.named_parameters()]
        assert any("norm" in n for n in param_names)
        assert any("projection" in n for n in param_names)

    def test_forward(self):
        proj = MultiModalProjector(
            vision_hidden_size=64, text_hidden_size=128, pool_kernel=2
        )
        b, op, graph = create_test_builder()
        features = create_test_input(b, "features", [1, 16, 64])
        result = proj(op, features)
        b._adapt_outputs([result])
        assert graph.num_nodes() > 0

    def test_forward_no_pooling(self):
        proj = MultiModalProjector(
            vision_hidden_size=64, text_hidden_size=128, pool_kernel=1
        )
        b, op, graph = create_test_builder()
        features = create_test_input(b, "features", [1, 16, 64])
        result = proj(op, features)
        b._adapt_outputs([result])
        assert graph.num_nodes() > 0


class TestInputMixer:
    def test_forward(self):
        mixer = InputMixer(image_token_id=999)
        b, op, graph = create_test_builder()
        import onnx_ir as ir
        text_emb = create_test_input(b, "text_emb", [1, 10, 64])
        vision_emb = create_test_input(b, "vision_emb", [1, 4, 64])
        input_ids = create_test_input(
            b, "input_ids", [1, 10], dtype=ir.DataType.INT64
        )
        result = mixer(op, text_emb, vision_emb, input_ids)
        b._adapt_outputs([result])
        assert graph.num_nodes() > 0

    def test_image_token_id_stored(self):
        mixer = InputMixer(image_token_id=42)
        assert mixer.image_token_id == 42
