"""
MCTS tuning — single source of truth for Python and C++ search.

``mcts_config_for_size(n)`` tunes search by board size. Size ≤5 uses a lighter budget
and native **multi-thread** root-parallel by default for lower latency; raise
``native_parallel_threads=1`` if you prefer one stronger tree.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MCTSConfig:
    # Tree: max vertex plays sampled per node (Ko-filtered).
    tree_sample_legals: int = 140
    # Rollout: random play depth before heuristic / terminal.
    max_rollout_plies: int = 28
    rollout_try_vertices: int = 18
    rollout_scan_vertices: int = 42
    # Heuristic blend (sum ≈ 1.0): area + influence + 打吃-shaped tactical pressure
    heuristic_w_score: float = 0.34
    heuristic_w_influence: float = 0.48
    heuristic_w_tactics: float = 0.18
    influence_distance_scale: float = 0.22
    tactics_stone_scale: float = 0.11
    exploration: float = 1.38
    # Native only: 0 = all cores (root-parallel). 1 = one tree (stronger on small boards).
    native_parallel_threads: int = 0


DEFAULT_MCTS_CONFIG = MCTSConfig()


def mcts_config_for_size(board_size: int) -> MCTSConfig:
    """Stronger, size-aware defaults when caller does not pass a custom ``MCTSConfig``."""
    n = board_size
    base_tac = dict(
        heuristic_w_score=0.34,
        heuristic_w_influence=0.46,
        heuristic_w_tactics=0.20,
        influence_distance_scale=0.22,
        tactics_stone_scale=0.12,
        exploration=1.34,
    )
    if n <= 5:
        # Smaller per-iteration work + fewer total sims → snappy UI; multi-core splits budget.
        return MCTSConfig(
            tree_sample_legals=220,
            max_rollout_plies=36,
            rollout_try_vertices=22,
            rollout_scan_vertices=48,
            native_parallel_threads=0,
            **base_tac,
        )
    if n <= 9:
        return MCTSConfig(
            tree_sample_legals=220,
            max_rollout_plies=46,
            rollout_try_vertices=26,
            rollout_scan_vertices=56,
            native_parallel_threads=1,
            **base_tac,
        )
    return DEFAULT_MCTS_CONFIG


def recommended_iterations_native(board_size: int) -> int:
    """Default simulation budget when using the native module."""
    if board_size <= 5:
        return 1800
    if board_size <= 9:
        return 4800
    return 3200


def recommended_iterations_python(board_size: int) -> int:
    if board_size <= 5:
        return 280
    if board_size <= 9:
        return 340
    return 240
