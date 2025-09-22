from __future__ import annotations

from typing import Any

from ..config import ModelConfig


class TokenEmbedding:
    """Token embedding layer stub."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def forward(self, input_ids: Any) -> Any:  # substitua Any por Tensor se desejar
        """Return embeddings for `input_ids`."""
        pass


class PositionalEmbedding:
    """Learned positional embeddings stub."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def forward(self, position_ids: Any) -> Any:
        """Return embeddings for `position_ids`."""
        pass
