from torch import nn
from __future__ import annotations

from typing import Any

from ..config import ModelConfig


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
        )        

    def forward(self, hidden_states: Any) -> Any:
        return self.layers(hidden_states)        
