from __future__ import annotations

import torch

from typing import Any

from gpt2_clone.utils.text_tools import generate_text_simple, text_to_token_ids, token_ids_to_text
from gpt2_clone.utils.logging import get_logger


class Trainer:
    """Training/evaluation loop and checkpointing stub."""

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

    def train(self) -> None:
        train_losses, val_losses, track_tokens_seen = [], [], []
        tokens_seen, global_step = 0, -1

        for epoch in range(self.num_epochs):
            self.model.train()

            for input_batch, target_batch in self.train_loader:
                self.optimizer.zero_grad()
                loss = self.calc_loss_batch(input_batch, target_batch)
                loss.backward()
                self.optimizer.step()
                tokens_seen += input_batch.numel()
                global_step += 1

                if global_step % self.eval_freq == 0:
                    train_loss, val_loss = self.evaluate()
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    track_tokens_seen.append(tokens_seen)
                    self.logger.info(f"Ep {epoch+1} (Step {global_step:06d}): "
                        f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        self.generate_and_print_sample()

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
        pass

    def load_checkpoint(self, path: str) -> None:
        """Load weights/optimizer state/tokenizer etc."""
        pass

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

    def generate_and_print_sample(self):
        self.model.eval()
        context_size = self.model.pos_emb.weight.shape[0]
        encoded = text_to_token_ids(self.start_context, self.tokenizer).to(self.device)
        with torch.no_grad():
            token_ids = generate_text_simple(
                model=self.model, idx=encoded,
                max_new_tokens=50, context_size=context_size
            )
        decoded_text = token_ids_to_text(token_ids, self.tokenizer)
        self.logger.info(decoded_text.replace("\n", " "))
        self.model.train()
