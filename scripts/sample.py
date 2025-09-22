#!/usr/bin/env python3
from __future__ import annotations

import argparse

from gpt2_clone.config import ModelConfig, TokenizerConfig
from gpt2_clone.model.transformer import GPT2Model
from gpt2_clone.tokenizer import BytePairTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 clone sampling (stub)")
    p.add_argument("--prompt", type=str, default="Hello", help="Initial text")
    p.add_argument("--max_new_tokens", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = GPT2Model(ModelConfig())
    tokenizer = BytePairTokenizer(TokenizerConfig())

    # To implement: encode prompt, generation loop, decode
    print(f"Sampling stub ready. Prompt: {args.prompt}")


if __name__ == "__main__":
    main()
