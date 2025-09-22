GPT-2 Clone (Educational Skeleton)

An educational Python project with the structure of a GPT-2 clone.
Classes and modules are defined but contain no implementation logic
(inference, training, tokenization), so you can fill in the details
as you learn the concepts.

Structure
- `pyproject.toml`: project metadata (setuptools)
- `src/gpt2_clone/`: main package
  - `config.py`: configuration dataclasses
  - `tokenizer.py`: BPE/Byte-Level tokenizer stub
  - `model/`: GPT-2 model modules
    - `embeddings.py`, `attention.py`, `mlp.py`, `block.py`, `transformer.py`
  - `data/`: data utilities
  - `training/`: trainer stub
  - `utils/`: simple utilities (e.g., logging)
- `scripts/`: command-line scripts (training and sampling)
- `tests/`: minimal tests to validate imports

Requirements
- No mandatory dependencies. Add as you implement:
  PyTorch, NumPy, tqdm, etc.

Getting Started
1. Fill in methods currently with `pass`/`NotImplementedError` in the desired modules.
2. If you choose PyTorch, implement layers in the classes under `model/`.
3. Implement your algorithm in `tokenizer.py` (e.g., BPE/Byte-Level BPE).
4. Wire everything in `training/trainer.py` and the scripts under `scripts/`.

Have fun exploring and learning!
