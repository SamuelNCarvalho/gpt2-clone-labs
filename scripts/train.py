#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import tiktoken
import torch

from gpt2_clone.config import ModelConfig
from gpt2_clone.data.dataset import create_dataloader
from gpt2_clone.model.transformer import GPT2Model
from gpt2_clone.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 clone training")
    p.add_argument("--data", type=str, help="Path to data")
    p.add_argument("--out", type=str, default="./runs", help="Output directory for artifacts")
    p.add_argument("--epochs", type=int, default=10, help="Training epochs")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data:
        raise SystemExit("--data path is required to start training.")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path!s}")

    num_epochs = args.epochs

    raw_text = data_path.read_text(encoding="utf-8")

    tokenizer = tiktoken.get_encoding("gpt2")

    total_tokens = len(tokenizer.encode(raw_text))

    model_config = ModelConfig()
    model_config.n_ctx = 256

    train_ratio = 0.80
    split_idx = int(train_ratio * len(raw_text))
    train_data = raw_text[:split_idx]
    val_data = raw_text[split_idx:]

    train_loader = create_dataloader(
        train_data,
        batch_size=2,
        max_length=model_config.n_ctx,
        stride=model_config.n_ctx,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader(
        val_data,
        batch_size=2,
        max_length=model_config.n_ctx,
        stride=model_config.n_ctx,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    if total_tokens * (train_ratio) < model_config.n_ctx:
        print("Not enough tokens for the training loader. "
            "Try to lower the `model_config.n_ctx` or "
            "increase the `training_ratio`")

    if total_tokens * (1-train_ratio) < model_config.n_ctx:
        print("Not enough tokens for the validation loader. "
            "Try to lower the `model_config.n_ctx` or "
            "decrease the `training_ratio`")

    train_tokens = 0
    for input_batch, target_batch in train_loader:
        train_tokens += input_batch.numel()

    val_tokens = 0
    for input_batch, target_batch in val_loader:
        val_tokens += input_batch.numel()

    print("Training tokens:", train_tokens)
    print("Validation tokens:", val_tokens)
    print("All tokens:", train_tokens + val_tokens)

    model = GPT2Model(model_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

    trainer = Trainer(
        model, tokenizer, train_loader, val_loader, device,
        num_epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", optimizer=optimizer
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_checkpoints = sorted(
        (p for p in output_dir.glob("step_*") if p.is_file()),
        key=lambda path: path.stat().st_mtime,
    )
    if existing_checkpoints:
        latest_checkpoint = existing_checkpoints[-1]
        trainer.load_checkpoint(str(latest_checkpoint))
        print(f"Resumed training from checkpoint: {latest_checkpoint}")

    trainer.train()

    checkpoint_name = f"step_{trainer.global_step}"
    trainer.save_checkpoint(str(output_dir / checkpoint_name))


if __name__ == "__main__":
    main()
