GPT-2 Clone (Educational Skeleton)
=================================

An educational PyTorch project that mirrors the structure of GPT-2. The modules
are intentionally minimal so you can study language modeling, tokenization,
training loops, and checkpointing by filling in the details yourself. The
project is designed as a learning exercise guided by the book *Build a Large
Language Model (From Scratch)* by Sebastian Raschka.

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
  - `sample.py`: Load a saved checkpoint and generate text completions.

Requirements
------------
- Python 3.10+
- PyTorch (install the build recommended for your OS / CUDA setup from [pytorch.org](https://pytorch.org/get-started/locally/))
- tiktoken

Quickstart
----------
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# install PyTorch per the command suggested at https://pytorch.org/get-started/locally/
pip install -e .
```

Running Training
----------------
```bash
python scripts/train.py --data the-verdict.txt --out ./runs --epochs 10
```

Opções úteis:
- `--context`: tamanho da janela de contexto (tokens) usada pelo modelo
- `--stride`: deslocamento entre janelas consecutivas; reduza para gerar mais lotes
- `--batch-size`: tamanho do batch para treino/validação
- `--dropout`: probabilidade de dropout aplicada em todo o modelo
- `--train-ratio`: fração do texto reservada ao conjunto de treino

- `the-verdict.txt` (included here) is a small, plain-text sample corpus. Point
  `--data` to any UTF-8 text file to train on your own material. Very short
  files might not cover the 256-token context window configured in
  `ModelConfig`.
- `--out` defaults to `./runs`; the directory is created automatically and the
  trainer resumes from the most recent `step_*` file it finds there.
- `--epochs` controls how many passes over the training split run (default 10).
- The script performs an 80/20 split, reports the number of tokens used for
  train/validation, and stores checkpoints such as `runs/step_0019`.
- To adjust context length, vocab size, layers, etc., edit `ModelConfig` in
  `src/gpt2_clone/config.py` before launching training.

Sampling From A Checkpoint
--------------------------
```bash
python scripts/sample.py --checkpoint ./runs/step_0019 --prompt "Every effort" --max_new_tokens 80 --temperature 0.8 --top_k 40
```

- `--checkpoint` must point to a file exported by the training script; the
  stored `ModelConfig` and tokenizer name are loaded automatically.
- `--prompt` is tokenised with the same tokenizer used during training and the
  generated completion is printed to stdout.
- `--max_new_tokens` limits how many tokens are sampled beyond the prompt.
- `--temperature` controla a aleatoriedade das amostras (1.0 mantém o padrão,
  valores menores deixam a saída mais determinística).
- `--top_k` restringe a seleção aos `k` tokens com maior probabilidade
  (use 0 para desativar o filtro e permitir toda a distribuição).

Additional Notes
----------------
- There is no automated test suite yet; run a short training job and sampling
  pass to spot issues after making changes.
- Training runs on CPU or GPU. GPU (CUDA) significantly accelerates experiments,
  but the reference configuration (256-token context, small batches) fits on CPU.
