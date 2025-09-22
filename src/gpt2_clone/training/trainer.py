from __future__ import annotations

from typing import Any, Optional

from ..config import TrainingConfig


class Trainer:
    """Training/evaluation loop and checkpointing stub."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        train_dataset: Any | None = None,
        eval_dataset: Any | None = None,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.config = config or TrainingConfig()

    def train(self) -> None:
        """Run training for `total_steps`."""
        pass

    def evaluate(self) -> dict:
        """Evaluate the model on the validation set."""
        pass

    def save_checkpoint(self, path: str) -> None:
        """Save weights/optimizer state/tokenizer etc."""
        pass

    def load_checkpoint(self, path: str) -> None:
        """Load weights/optimizer state/tokenizer etc."""
        pass
