from __future__ import annotations

from onnxscript._internal.builder import OpBuilder
from onnxscript.nn import Module

from onnx_genai_models._configs import ArchitectureConfig
from onnx_genai_models.components._common import Embedding, Linear, create_attention_bias
from onnx_genai_models.components._decoder import DecoderLayer
from onnx_genai_models.components._rms_norm import RMSNorm
from onnx_genai_models.components._rotary_embedding import initialize_rope


class TextModel(Module):
    """Base text model with embedding, decoder layers, and final norm."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = [
            DecoderLayer(config)
            for _ in range(config.num_hidden_layers)
        ]
        # Register layers as numbered child modules
        for i, layer in enumerate(self.layers):
            setattr(self, f"layers.{i}", layer)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

    def forward(
        self,
        op: OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

        attention_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class CausalLMModel(Module):
    """Causal language model: TextModel + LM head."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = TextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op: OpBuilder,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values: list | None = None,
    ):
        hidden_states, present_key_values = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        logits = self.lm_head(op, hidden_states)
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, object]
    ) -> dict[str, object]:
        """Preprocess the state_dict to match the model's expected keys."""
        if self.config.tie_word_embeddings:
            if "lm_head.weight" in state_dict:
                state_dict["model.embed_tokens.weight"] = state_dict[
                    "lm_head.weight"
                ]
            elif "model.embed_tokens.weight" in state_dict:
                state_dict["lm_head.weight"] = state_dict[
                    "model.embed_tokens.weight"
                ]
        return state_dict
