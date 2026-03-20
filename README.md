# Hex Go

Pygame hexagonal Go variant. Run from the repo root:

```bash
python main.py
```

## Optional native AI (C++20, multi-core)

Builds a **pybind11** module that runs **root-parallel MCTS** (one search tree per CPU core, then majority vote). Hyperparameters are passed from Python (`src/mcts_config.py`) so they are not duplicated in C++.

```bash
pip install pybind11 setuptools
python setup.py build_ext --inplace
```

Use the **same** `python` you run `main.py` with (e.g. if you play with 3.13, build with `python3.13 setup.py build_ext --inplace`). Otherwise you may get “Python version mismatch” on import.

This produces `hexgo_native{EXT_SUFFIX}` under `src/` (e.g. `.cpython-313-darwin.so`). The game loads it automatically if present.

- **Ko / hashing**: `Board.state_hash()` uses portable **FNV-1a** (must match the C++ implementation).
- **Details**: see `native/README.md`.

If the extension is missing or fails to load, the game falls back to pure-Python MCTS.
