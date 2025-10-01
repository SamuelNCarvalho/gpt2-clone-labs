#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch
import tiktoken

from gpt2_clone.config import ModelConfig
from gpt2_clone.model.transformer import GPT2Model
from gpt2_clone.utils.text_tools import (
    generate_text,
    text_to_token_ids,
    token_ids_to_text,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 clone sampling")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to a saved checkpoint")
    p.add_argument("--prompt", type=str, default="Hello", help="Initial text")
    p.add_argument("--max_new_tokens", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; must be > 0")
    p.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Number of tokens to sample from. Set to 0 to disable top-k filtering.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.temperature <= 0:
        raise SystemExit("Temperature must be positive")
    if args.top_k < 0:
        raise SystemExit("top_k must be non-negative")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location=device)
    except pickle.UnpicklingError:
        torch.serialization.add_safe_globals([ModelConfig])
        checkpoint = torch.load(
            str(checkpoint_path),
            map_location=device,
            weights_only=False,
        )

    model_config = checkpoint.get("model_config")
    if model_config is None:
        model_config = ModelConfig()
    elif isinstance(model_config, dict):
        model_config = ModelConfig(**model_config)
    elif isinstance(model_config, ModelConfig):
        pass

    model = GPT2Model(model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    tokenizer_name = checkpoint.get("tokenizer_name") or "gpt2"
    tokenizer = tiktoken.get_encoding(tokenizer_name)

    context_size = model.config.n_ctx
    encoded_prompt = text_to_token_ids(args.prompt, tokenizer).to(device)

    with torch.no_grad():
        generated_tokens = generate_text(
            model=model,
            idx=encoded_prompt,
            max_new_tokens=args.max_new_tokens,
            context_size=context_size,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    decoded = token_ids_to_text(generated_tokens, tokenizer)
    print(decoded)


if __name__ == "__main__":
    main()
