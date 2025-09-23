GPT-2 Clone (Educational Skeleton)
=================================

An educational PyTorch project that mirrors the structure of GPT-2. The modules
are intentionally minimal so you can study language modeling, tokenization,
training loops, and checkpointing by filling in the details yourself.

Project Structure
-----------------
- `src/gpt2_clone/`
  - `config.py`: dataclasses for model and training configuration.
  - `model/`: Transformer building blocks (`attention.py`, `mlp.py`, `block.py`, `transformer.py`).
  - `data/`: dataset and dataloader utilities.
  - `training/`: training loop (`Trainer`).
  - `utils/`: small helpers (e.g., logging).
- `scripts/`
  - `train.py`: CLI entry point for training and checkpoint export.

Requirements
------------
- Python 3.10+
- PyTorch
- tiktoken

Quickstart
----------
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Running Training
----------------
```bash
python scripts/train.py --data path/to/corpus.txt --out ./runs
```

The script reads the provided text file, creates a 90/10 train/validation split
(where possible), runs the training loop, and saves the resulting checkpoint in
`--out`.

