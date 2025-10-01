from __future__ import annotations

import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict

import torch

from gpt2_clone.config import ModelConfig
from gpt2_clone.utils.logging import get_logger

class Trainer:
    """Training/evaluation loop and checkpointing."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        train_loader: Any,
        val_loader: Any,
        device: Any,
        num_epochs: Any,
        eval_freq: Any,
        eval_iter: Any,
        start_context: Any,
        optimizer: Any
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.eval_freq = eval_freq
        self.eval_iter = eval_iter
        self.start_context = start_context
        self.optimizer = optimizer
        self.logger = get_logger("trainer")
        self.global_step = -1
        self.tokens_seen = 0

    def train(self) -> None:
        train_losses, val_losses, track_tokens_seen = [], [], []
        tokens_seen = getattr(self, "tokens_seen", 0)
        if tokens_seen is None:
            tokens_seen = 0
        global_step = getattr(self, "global_step", -1)
        if global_step is None:
            global_step = -1
        self.tokens_seen = tokens_seen
        self.global_step = global_step

        for epoch in range(self.num_epochs):
            self.model.train()

            for input_batch, target_batch in self.train_loader:
                self.optimizer.zero_grad()
                loss = self.calc_loss_batch(input_batch, target_batch)
                loss.backward()
                self.optimizer.step()
                tokens_seen += input_batch.numel()
                global_step += 1
                self.tokens_seen = tokens_seen
                self.global_step = global_step

                if global_step % self.eval_freq == 0:
                    train_loss, val_loss = self.evaluate()
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    track_tokens_seen.append(tokens_seen)
                    self.logger.info(f"Ep {epoch+1} (Step {global_step:06d}): "
                        f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        return train_losses, val_losses, track_tokens_seen

    def evaluate(self) -> dict:
        self.model.eval()
        with torch.no_grad():
            train_loss = self.calc_loss_loader(self.train_loader)
            val_loss = self.calc_loss_loader(self.val_loader)
        self.model.train()
        return train_loss, val_loss

    def save_checkpoint(self, path: str) -> None:
        """Save weights/optimizer state/tokenizer etc."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        trainer_state: Dict[str, Any] = {
            "num_epochs": self.num_epochs,
            "eval_freq": self.eval_freq,
            "eval_iter": self.eval_iter,
            "start_context": self.start_context,
            "device": str(self.device),
            "global_step": getattr(self, "global_step", None),
            "tokens_seen": getattr(self, "tokens_seen", None),
        }

        model_config = getattr(self.model, "config", None)
        if model_config is not None:
            if is_dataclass(model_config):
                model_config = asdict(model_config)
            elif hasattr(model_config, "__dict__"):
                model_config = dict(model_config.__dict__)

        checkpoint = {
            "model_state": self.model.state_dict(),
            "model_config": model_config,
            "optimizer_state": self.optimizer.state_dict() if self.optimizer else None,
            "tokenizer_name": getattr(self.tokenizer, "name", None),
            "trainer_state": trainer_state,
        }

        torch.save(checkpoint, str(checkpoint_path))
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, path: str) -> None:
        """Load weights/optimizer state/tokenizer etc."""
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        try:
            checkpoint = torch.load(str(checkpoint_path), map_location=self.device)
        except pickle.UnpicklingError:
            torch.serialization.add_safe_globals([ModelConfig])
            checkpoint = torch.load(
                str(checkpoint_path),
                map_location=self.device,
                weights_only=False,
            )

        model_state = checkpoint.get("model_state")
        if model_state is None:
            raise ValueError("Checkpoint does not contain model weights")
        self.model.load_state_dict(model_state)

        if self.optimizer and checkpoint.get("optimizer_state") is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(self.device)

        tokenizer_name = checkpoint.get("tokenizer_name")
        if tokenizer_name:
            try:
                import tiktoken
            except ImportError:
                self.logger.warning(
                    "tiktoken not available; keeping current tokenizer instance"
                )
            else:
                if getattr(self.tokenizer, "name", None) != tokenizer_name:
                    self.tokenizer = tiktoken.get_encoding(tokenizer_name)

        trainer_state = checkpoint.get("trainer_state", {})
        for attr in ("num_epochs", "eval_freq", "eval_iter", "start_context"):
            if attr in trainer_state:
                setattr(self, attr, trainer_state[attr])
        if "global_step" in trainer_state:
            self.global_step = trainer_state["global_step"]
        if "tokens_seen" in trainer_state:
            self.tokens_seen = trainer_state["tokens_seen"]

        if "model_config" in checkpoint and checkpoint["model_config"] is not None:
            model_config_data = checkpoint["model_config"]
            if isinstance(model_config_data, dict):
                self.model.config = ModelConfig(**model_config_data)
            elif isinstance(model_config_data, ModelConfig):
                self.model.config = model_config_data

        self.logger.info(f"Checkpoint loaded from {checkpoint_path}")

    def calc_loss_batch(self, input_batch, target_batch):
        input_batch, target_batch = input_batch.to(self.device), target_batch.to(self.device)
        logits = self.model(input_batch)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
        return loss

    def calc_loss_loader(self, data_loader):
        total_loss = 0.
        num_batches=self.eval_iter
        if len(data_loader) == 0:
            return float("nan")
        elif num_batches is None:
            num_batches = len(data_loader)
        else:
            num_batches = min(num_batches, len(data_loader))
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if i < num_batches:
                loss = self.calc_loss_batch(input_batch, target_batch)
                total_loss += loss.item()
            else:
                break
        return total_loss / num_batches
