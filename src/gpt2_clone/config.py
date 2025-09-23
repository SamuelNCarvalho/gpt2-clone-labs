from dataclasses import dataclass


@dataclass
class ModelConfig:
    """GPT-2 model configuration (defaults inspired by GPT-2 small)."""

    vocab_size: int = 50257
    n_ctx: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    dropout: float = 0.1
    use_bias: bool = True
