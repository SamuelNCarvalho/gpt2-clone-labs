import torch
from torch import nn
from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from .block import TransformerBlock


class GPT2Model(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()        
        self.config = config or ModelConfig()
        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        self.pos_emb = nn.Embedding(self.config.n_positions, self.config.n_embd)
        self.drop_emb = nn.Dropout(self.config.dropout)
        self.blocks = nn.Sequential(
            *[TransformerBlock(self.config) for _ in range(self.config.n_layer)]
        )
        self.final_norm = nn.LayerNorm(self.config.n_embd)
        self.out_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)

    def forward(self, input_ids: Any) -> Any:
        seq_len = input_ids.shape[1]
        tok_embeds = self.tok_emb(input_ids)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=input_ids.device))
        x = tok_embeds + pos_embeds 
        x = self.drop_emb(x)
        x = self.blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
