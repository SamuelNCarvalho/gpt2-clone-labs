from __future__ import annotations

from typing import Any, Iterable, List, Sequence


class TextDataset:
    """Simple dataset stub for tokenized text.

    Framework-agnostic. Adapt for PyTorch/TF if desired.
    """

    def __init__(self, token_ids_sequences: Iterable[Sequence[int]], block_size: int) -> None:
        self.block_size = int(block_size)
        self._data: List[List[int]] = [list(seq) for seq in token_ids_sequences]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Any:
        """Return raw item; adapt to (input, target) when implementing."""
        return self._data[idx]


class DataCollator:
    """Stub for collation/batching.

    Fill in padding, causal masking, etc.
    """

    def __call__(self, batch: Sequence[Sequence[int]]) -> Any:
        """Convert a list of sequences into a batch (tensors, masks, ...)."""
        pass
