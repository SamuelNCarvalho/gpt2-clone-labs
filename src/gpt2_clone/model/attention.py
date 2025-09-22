from __future__ import annotations

from typing import Any, Optional

from ..config import ModelConfig


class MultiHeadSelfAttention:
    """Causal multi-head self-attention stub."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def forward(
        self,
        hidden_states: Any,
        attention_mask: Optional[Any] = None,
        past_key_value: Optional[Any] = None,
        use_cache: bool = False,
    ) -> Any:
        """Compute causal self-attention over `hidden_states`."""
        pass
