from __future__ import annotations

from typing import Any, List, Optional

from ..config import ModelConfig
from .embeddings import TokenEmbedding, PositionalEmbedding
from .block import TransformerBlock


class GPT2Model:
    """Full GPT-2 model stub (no internal logic)."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.tok_emb = TokenEmbedding(self.config)
        self.pos_emb = PositionalEmbedding(self.config)
        self.blocks: List[TransformerBlock] = [
            TransformerBlock(self.config) for _ in range(self.config.n_layer)
        ]
        # final layer (e.g., LayerNorm + LM Head) left for implementation

    def forward(
        self,
        input_ids: Any,
        attention_mask: Optional[Any] = None,
        use_cache: bool = False,
    ) -> Any:
        """Run the model forward pass (stub)."""
        pass
