from __future__ import annotations

from typing import Iterable, List, Sequence

from .config import TokenizerConfig


class BytePairTokenizer:
    """Byte-level/BPE-style tokenizer stub.

    Methods are defined without implementation for you to complete.
    """

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()

    def train(self, texts: Iterable[str]) -> None:
        """Train vocabulary/merges from a corpus of texts."""
        pass

    def encode(self, text: str) -> List[int]:
        """Convert a string into a sequence of token IDs."""
        pass

    def decode(self, ids: Sequence[int]) -> str:
        """Convert a sequence of token IDs back to a string."""
        pass

    def save(self, path: str) -> None:
        """Save vocabulary/merge tables to `path`."""
        pass

    def load(self, path: str) -> None:
        """Load vocabulary/merge tables from `path`."""
        pass
