from __future__ import annotations
import torch
from torch import nn

from typing import Any

from ..config import ModelConfig


class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.d_in = config.n_embd
        self.d_out = config.n_embd
        self.num_heads = config.n_head
        assert self.d_out % self.num_heads == 0, "d_out must be divisible by n_heads"
        self.head_dim = self.d_out // self.num_heads

        self.W_query = nn.Linear(self.d_in, self.d_out, bias=self.config.use_bias)
        self.W_key = nn.Linear(self.d_in, self.d_out, bias=self.config.use_bias)
        self.W_value = nn.Linear(self.d_in, self.d_out, bias=self.config.use_bias)
        self.out_proj = nn.Linear(self.d_out, self.d_out)  
        self.dropout = nn.Dropout(self.config.dropout)
        self.register_buffer('mask', torch.triu(torch.ones(self.config.n_ctx, self.config.n_ctx), diagonal=1))

    def forward(
        self,
        hidden_states: Any
    ) -> Any:        
        b, num_tokens = hidden_states.shape[:2]

        keys = self.W_key(hidden_states) 
        queries = self.W_query(hidden_states)
        values = self.W_value(hidden_states)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)

        context_vec = context_vec.reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec
