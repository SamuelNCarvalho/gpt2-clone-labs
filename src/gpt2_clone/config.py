from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ModelConfig:
    """GPT-2 model configuration (defaults inspired by GPT-2 small)."""

    vocab_size: int = 50257
    n_positions: int = 1024
    n_ctx: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    dropout: float = 0.0
    layer_norm_epsilon: float = 1e-5
    use_bias: bool = True


@dataclass
class TokenizerConfig:
    """Configuration for the tokenizer (e.g., BPE)."""

    vocab_size: int = 50257
    special_tokens: Optional[List[str]] = None


@dataclass
class TrainingConfig:
    """Training configuration (no implementation)."""

    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.0
    total_steps: int = 100_000
    warmup_steps: int = 2_000
    gradient_accumulation: int = 1
    max_grad_norm: float = 1.0
    log_interval: int = 50
    eval_interval: int = 1_000
    save_interval: int = 1_000
    device: str = "cuda"
