from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from .attention import MultiHeadSelfAttention
from .mlp import MLP


class TransformerBlock:
    """Transformer block stub (LayerNorm + Attn + MLP)."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.attn = MultiHeadSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
        """Run the Transformer block over `hidden_states`."""
        pass
