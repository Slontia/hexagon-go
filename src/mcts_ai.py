"""
Pure MCTS (no neural net).

Actions: vertex id or PASS (-1). Value ±1 / 0 from the sim root player's view; negate along the path.

If ``hexgo_native`` is built, search runs in C++ (root-parallel when
``native_parallel_threads=0``). Small-board defaults favor latency; see ``mcts_config``.
Parameters come from ``mcts_config`` (see ``mcts_config_for_size``).
"""

from __future__ import annotations

import math
import random
from threading import Event
from typing import Any, Optional

from .board import BLACK, WHITE, Board, opponent
from .game import Game, GameOver
from .mcts_config import (
    MCTSConfig,
    mcts_config_for_size,
    recommended_iterations_native,
    recommended_iterations_python,
)
from .positional import atari_tactics_signal, influence_advantage
from .rules import IllegalMoveError, apply_move, apply_move_no_ko, score


def _try_load_hexgo_native():
    import importlib.util
    import sysconfig
    from pathlib import Path

    # Only load ``hexgo_native`` built for *this* interpreter. A glob of all ``*.so``
    # can pick e.g. ``.cpython-314-`` while running 3.13 → ImportError version mismatch.
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    for d in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
        if ext_suffix:
            exact = d / f"hexgo_native{ext_suffix}"
            so_iter = [exact] if exact.is_file() else []
        else:
            so_iter = sorted(d.glob("hexgo_native*.so"))
        for so in so_iter:
            spec = importlib.util.spec_from_file_location("hexgo_native", so)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception:
                continue
            return mod
    try:
        import hexgo_native as mod  # type: ignore[import-not-found]

        return mod
    except ImportError:
        return None


_hexgo_native = _try_load_hexgo_native()

# distinct from non-negative vertex ids
PASS_ACTION = -1


class MCTSCancelled(Exception):
    """Worker should stop and discard the job (e.g. user undid or turned AI off)."""


def _raise_if_cancelled(ev: Optional[Event]) -> None:
    if ev is not None and ev.is_set():
        raise MCTSCancelled()


def _cfg(c: Optional[MCTSConfig], board_size: int) -> MCTSConfig:
    if c is not None:
        return c
    return mcts_config_for_size(board_size)


def _ordered_vertex_candidates(board: Board, rng: random.Random) -> list[int]:
    """Interior vertices first (shuffled), then outline — better rollout / tree coverage."""
    raw = [v for v in board.vertices() if board.empty_cells_of_vertex(v)]
    interior = [v for v in raw if not board.vertex_on_board_outline(v)]
    outline = [v for v in raw if board.vertex_on_board_outline(v)]
    rng.shuffle(interior)
    rng.shuffle(outline)
    return interior + outline


def legal_actions(game: Game) -> list[int]:
    """Full legal moves with Ko (small boards / debug); large boards use legal_actions_tree."""
    if game.over:
        return []
    return game.legal_vertices() + [PASS_ACTION]


def legal_actions_tree(
    game: Game,
    rng: random.Random,
    cancel_event: Optional[Event] = None,
    cfg: Optional[MCTSConfig] = None,
    *,
    include_pass: bool = True,
) -> list[int]:
    """
    MCTS tree edges: Ko-respecting sample of vertex plays, optionally + PASS.

    When ``include_pass`` is False and there is at least one vertex move, PASS is
    omitted so the root does not spuriously explore “pass while stones can still
    be played”. Deeper nodes still use ``include_pass=True`` (opponent may pass).
    Use ``include_pass=True`` after the opponent has passed (``consecutive_passes > 0``)
    so the second pass can end the game.
    """
    cfg = _cfg(cfg, game.size)
    if game.over:
        return []
    board = game.board
    color = game.current_player
    history_hashes = set(game.history)
    cands = _ordered_vertex_candidates(board, rng)
    legal: list[int] = []
    for i, vid in enumerate(cands):
        if i % 16 == 0:
            _raise_if_cancelled(cancel_event)
        if len(legal) >= cfg.tree_sample_legals:
            break
        try:
            apply_move(board, vid, color, history_hashes)
            legal.append(vid)
        except IllegalMoveError:
            pass
    if not legal:
        return [PASS_ACTION]
    if not include_pass:
        rng.shuffle(legal)
        return legal
    out = legal + [PASS_ACTION]
    rng.shuffle(out)
    return out


def step_game(game: Game, action: int) -> None:
    if action == PASS_ACTION:
        game.pass_turn()
    else:
        game.play(action)


def _legal_actions_rollout(
    game: Game,
    rng: random.Random,
    cancel_event: Optional[Event] = None,
    cfg: Optional[MCTSConfig] = None,
) -> list[int]:
    cfg = _cfg(cfg, game.size)
    if game.over:
        return []
    board = game.board
    color = game.current_player
    cands = _ordered_vertex_candidates(board, rng)
    legal: list[int] = []
    for i, vid in enumerate(cands[: cfg.rollout_scan_vertices]):
        if i % 8 == 0:
            _raise_if_cancelled(cancel_event)
        try:
            apply_move_no_ko(board, vid, color)
            legal.append(vid)
            if len(legal) >= cfg.rollout_try_vertices:
                break
        except IllegalMoveError:
            pass
    return legal + [PASS_ACTION]


def _step_rollout(game: Game, action: int) -> None:
    """Rollout step: no history growth, no Ko."""
    if action == PASS_ACTION:
        game.pass_turn()
    else:
        game.board = apply_move_no_ko(game.board, action, game.current_player)
        game.current_player = opponent(game.current_player)
        game.consecutive_passes = 0


def _heuristic_outcome(g: Game, starter: str, cfg: MCTSConfig) -> float:
    s = score(g.board)
    opp = opponent(starter)
    denom = s[BLACK] + s[WHITE] + 1e-6
    score_signal = (s[starter] - s[opp]) / denom
    score_signal = max(-1.0, min(1.0, score_signal))

    inf_signal = influence_advantage(
        g.board, starter, distance_scale=cfg.influence_distance_scale
    )

    tac = atari_tactics_signal(
        g.board, starter, stone_scale=cfg.tactics_stone_scale
    )
    v = (
        cfg.heuristic_w_score * score_signal
        + cfg.heuristic_w_influence * inf_signal
        + cfg.heuristic_w_tactics * tac
    )
    return max(-1.0, min(1.0, v))


def _rollout_from_state(
    state: Game,
    rng: random.Random,
    cancel_event: Optional[Event] = None,
    cfg: Optional[MCTSConfig] = None,
) -> float:
    cfg = _cfg(cfg, state.size)
    starter = state.current_player
    g = state.copy_state()
    if g.over:
        if g.winner is None:
            return 0.0
        return 1.0 if g.winner == starter else -1.0
    for _ in range(cfg.max_rollout_plies):
        _raise_if_cancelled(cancel_event)
        if g.over:
            break
        acts = _legal_actions_rollout(g, rng, cancel_event, cfg)
        if not acts:
            break
        _step_rollout(g, rng.choice(acts))
    if g.over:
        if g.winner is None:
            return 0.0
        return 1.0 if g.winner == starter else -1.0
    return _heuristic_outcome(g, starter, cfg)


def _game_colors_buffer(game: Game) -> bytes:
    """Uint8 flat buffer: 0 empty, 1 black, 2 white — ``all_cells()`` order (must match native)."""
    b = game.board
    return bytes(
        0 if b.get(c) is None else (1 if b.get(c) == BLACK else 2) for c in b.all_cells()
    )


def _choose_move_native(
    game: Game,
    iterations: int,
    rng: random.Random,
    cancel_event: Optional[Event],
    cfg: MCTSConfig,
) -> int:
    _raise_if_cancelled(cancel_event)
    assert _hexgo_native is not None
    params: dict[str, Any] = {
        "tree_sample_legals": cfg.tree_sample_legals,
        "max_rollout_plies": cfg.max_rollout_plies,
        "rollout_try_vertices": cfg.rollout_try_vertices,
        "rollout_scan_vertices": cfg.rollout_scan_vertices,
        "heuristic_w_score": cfg.heuristic_w_score,
        "heuristic_w_influence": cfg.heuristic_w_influence,
        "heuristic_w_tactics": cfg.heuristic_w_tactics,
        "tactics_stone_scale": cfg.tactics_stone_scale,
        "influence_distance_scale": cfg.influence_distance_scale,
        "exploration": cfg.exploration,
    }
    colors = _game_colors_buffer(game)
    seed = rng.getrandbits(64)
    return int(
        _hexgo_native.choose_move(
            game.size,
            colors,
            game.current_player,
            list(game.history),
            game.consecutive_passes,
            game.over,
            game.winner,
            iterations,
            seed,
            cancel_event,
            params,
            cfg.native_parallel_threads,
        )
    )


def _choose_move_python(
    game: Game,
    iterations: int,
    exploration: float,
    rng: random.Random,
    cancel_event: Optional[Event],
    cfg: MCTSConfig,
) -> int:
    if game.over:
        raise GameOver("Game over")

    _raise_if_cancelled(cancel_event)

    root_snapshot = game.copy_state()
    root_include_pass = root_snapshot.consecutive_passes > 0
    acts0 = legal_actions_tree(
        root_snapshot, rng, cancel_event, cfg, include_pass=root_include_pass
    )
    if not acts0:
        raise RuntimeError("No legal actions")

    root = MCTSNode(parent=None, action=None, untried=list(acts0))

    for _ in range(iterations):
        _raise_if_cancelled(cancel_event)
        node = root
        state = root_snapshot.copy_state()
        path: list[MCTSNode] = [root]

        while not state.over:
            _raise_if_cancelled(cancel_event)
            if node.untried:
                a = node.untried.pop(rng.randrange(len(node.untried)))
                child = MCTSNode(parent=node, action=a)
                node.children.append(child)
                step_game(state, a)
                path.append(child)
                node = child
                if not state.over:
                    ua = legal_actions_tree(state, rng, cancel_event, cfg, include_pass=True)
                    if ua:
                        child.untried = list(ua)
                break
            if node.children:
                node = max(node.children, key=lambda ch: _uct(node, ch, exploration))
                assert node.action is not None
                step_game(state, node.action)
                path.append(node)
            else:
                break

        z = _rollout_from_state(state, rng, cancel_event, cfg)

        v = z
        for n in reversed(path):
            n.visits += 1
            n.value_sum += v
            v = -v

    if not root.children:
        return acts0[0]

    best = max(root.children, key=lambda ch: (ch.visits, ch.value_sum))
    assert best.action is not None
    return best.action


class MCTSNode:
    __slots__ = ("parent", "action", "children", "untried", "visits", "value_sum")

    def __init__(
        self,
        parent: Optional[MCTSNode],
        action: Optional[int],
        untried: Optional[list[int]] = None,
    ) -> None:
        self.parent = parent
        self.action = action
        self.children: list[MCTSNode] = []
        self.untried: list[int] = untried if untried is not None else []
        self.visits = 0
        self.value_sum = 0.0


def _uct(parent: MCTSNode, child: MCTSNode, c_puct: float) -> float:
    if child.visits == 0:
        return float("inf")
    exploit = -child.value_sum / child.visits
    explore = c_puct * math.sqrt(math.log(parent.visits + 1) / child.visits)
    return exploit + explore


def choose_move_mcts(
    game: Game,
    iterations: Optional[int] = None,
    exploration: Optional[float] = None,
    rng: Optional[random.Random] = None,
    cancel_event: Optional[Event] = None,
    cfg: Optional[MCTSConfig] = None,
) -> int:
    """
    MCTS for the side to move (vertex id or PASS_ACTION).

    Uses native parallel search when ``hexgo_native`` is importable; otherwise pure Python.
    ``cfg`` defaults to ``mcts_config_for_size(game.size)`` (deeper search on small boards).
    If ``iterations`` is None, uses ``recommended_iterations_native/python`` by board size.
    """
    cfg = _cfg(cfg, game.size)
    if iterations is None:
        iterations = (
            recommended_iterations_native(game.size)
            if _hexgo_native is not None
            else recommended_iterations_python(game.size)
        )
    if exploration is None:
        exploration = cfg.exploration

    if rng is None:
        rng = random.Random()

    if game.over:
        raise GameOver("Game over")

    _raise_if_cancelled(cancel_event)

    if _hexgo_native is not None:
        try:
            return _choose_move_native(game, iterations, rng, cancel_event, cfg)
        except MCTSCancelled:
            raise
        except Exception as e:
            import warnings

            warnings.warn(
                f"hexgo_native MCTS failed ({e!r}); falling back to Python.",
                RuntimeWarning,
                stacklevel=1,
            )

    return _choose_move_python(game, iterations, exploration, rng, cancel_event, cfg)
