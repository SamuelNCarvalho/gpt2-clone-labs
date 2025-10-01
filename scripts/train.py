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
    p.add_argument(
        "--context",
        type=int,
        default=256,
        help="Context window (tokens) used by the model and datasets",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Token stride between consecutive training windows",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for training and validation dataloaders",
    )
    p.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Fraction of text used for training split (remaining for validation)",
    )
    p.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability applied across the model",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data:
        raise SystemExit("--data path is required to start training.")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path!s}")

    num_epochs = args.epochs

    if args.context <= 0:
        raise SystemExit("--context must be a positive integer")
    if args.stride <= 0:
        raise SystemExit("--stride must be a positive integer")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer")
    if not 0.0 < args.train_ratio < 1.0:
        raise SystemExit("--train-ratio must be between 0 and 1 (exclusive)")
    if not 0.0 <= args.dropout < 1.0:
        raise SystemExit("--dropout must be in [0, 1)")

    raw_text = data_path.read_text(encoding="utf-8")

    tokenizer = tiktoken.get_encoding("gpt2")

    total_tokens = len(tokenizer.encode(raw_text))

    model_config = ModelConfig()
    model_config.n_ctx = args.context
    model_config.dropout = args.dropout

    stride = min(args.stride, model_config.n_ctx)

    train_ratio = args.train_ratio
    split_idx = int(train_ratio * len(raw_text))
    train_data = raw_text[:split_idx]
    val_data = raw_text[split_idx:]

    train_loader = create_dataloader(
        train_data,
        batch_size=args.batch_size,
        max_length=model_config.n_ctx,
        stride=stride,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader(
        val_data,
        batch_size=args.batch_size,
        max_length=model_config.n_ctx,
        stride=stride,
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
