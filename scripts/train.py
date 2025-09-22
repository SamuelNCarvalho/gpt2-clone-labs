#!/usr/bin/env python3
from __future__ import annotations

import argparse

from gpt2_clone.config import ModelConfig, TrainingConfig, TokenizerConfig
from gpt2_clone.model.transformer import GPT2Model
from gpt2_clone.tokenizer import BytePairTokenizer
from gpt2_clone.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 clone training (stub)")
    p.add_argument("--data", type=str, required=False, help="Path to data")
    p.add_argument("--out", type=str, default="./runs", help="Output directory for artifacts")
    return p.parse_args()


def main() -> None:
    _ = parse_args()

    model = GPT2Model(ModelConfig())
    tokenizer = BytePairTokenizer(TokenizerConfig())
    trainer = Trainer(model=model, tokenizer=tokenizer, train_dataset=None, eval_dataset=None, config=TrainingConfig())

    # To implement: load data, train, save checkpoints
    # trainer.train()
    print("Training stub ready. Implement logic in Trainer and other modules.")


if __name__ == "__main__":
    main()
