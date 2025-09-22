from __future__ import annotations

from typing import Any

from ..config import ModelConfig


class MLP:
    """Transformer feed-forward (MLP) stub."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def forward(self, hidden_states: Any) -> Any:
        """Apply expansion projection and projection back."""
        pass
