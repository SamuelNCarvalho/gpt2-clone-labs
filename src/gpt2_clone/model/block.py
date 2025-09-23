from __future__ import annotations
from torch import nn

from typing import Any

from ..config import ModelConfig
from .attention import MultiHeadAttention
from .mlp import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.attn = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.drop_shortcut = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Any) -> Any:
        shortcut = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attn(hidden_states)
        hidden_states = self.drop_shortcut(hidden_states)
        hidden_states = hidden_states + shortcut

        shortcut = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = self.drop_shortcut(hidden_states)
        hidden_states = hidden_states + shortcut

        return hidden_states
