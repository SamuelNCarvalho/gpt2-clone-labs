GPT-2 Clone (Educational Skeleton)

An educational Python project with the structure of a GPT-2 clone.
Classes and modules are defined but contain no implementation logic
(inference, training, tokenization), so you can fill in the details
as you learn the concepts.

Structure
- `pyproject.toml`: project metadata (setuptools)
- `src/gpt2_clone/`: main package
  - `config.py`: configuration dataclasses
  - `model/`: GPT-2 model modules
    - `attention.py`, `mlp.py`, `block.py`, `transformer.py`
  - `data/`: data utilities
  - `training/`: trainer stub
  - `utils/`: simple utilities (e.g., logging)
- `scripts/`: command-line scripts (training and sampling)


