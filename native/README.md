# Native MCTS (`hexgo_native`)

Optional **C++20** module: root-parallel MCTS (one independent search per CPU core, then vote on the best move). Uses the same rules, FNV-1a `state_hash` as `src/board.py`, scoring/heuristics as `src/rules.py` + `src/positional.py`.

## Build

```bash
pip install pybind11
python setup.py build_ext --inplace
```

This places `hexgo_native*.so` in the **repository root**. Run the game from that directory (`python main.py`) so `import hexgo_native` works.

## Behaviour

- **Parameters** are passed from Python each call (`src/mcts_config.py`) — no duplicated tuning constants in C++.
- **Small boards** (`size <= 5`): defaults use a **lighter** search budget and `native_parallel_threads=0` so native search uses **all cores** for lower latency. Set `native_parallel_threads=1` in a custom `MCTSConfig` for one tree only. See `mcts_config_for_size`.
- **Ko / hashing** must stay in sync with `Board.state_hash()` (FNV-1a over occupied cells in `all_cells()` order).
- **Cancel**: cooperative cancel is checked in Python **before** starting native search; in-flight native work is not interrupted.

## Source of truth

| Logic              | Python reference        |
|--------------------|-------------------------|
| Grid + adjacency   | `src/board.py`          |
| Play / capture / Ko| `src/rules.py`          |
| Influence heuristic| `src/positional.py`     |
| MCTS hyperparams   | `src/mcts_config.py`    |
