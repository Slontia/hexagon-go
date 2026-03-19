"""
Pure MCTS (no neural net).

Actions: vertex id or PASS (-1). Value ±1 / 0 from the sim root player's view; negate along the path.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from threading import Event
from typing import Optional

from .board import opponent
from .game import Game, GameOver
from .rules import IllegalMoveError, apply_move, apply_move_no_ko, score


# distinct from non-negative vertex ids
PASS_ACTION = -1

# Tree: full legal enumeration is slow on large boards (~600+ moves); sample with Ko
_TREE_SAMPLE_LEGALS = 80  # max non-pass moves per node; PASS always included

# Rollout: ply cap + score if unfinished; cap trials per step (apply copies the board)
_MAX_ROLLOUT_PLIES = 16
_ROLLOUT_TRY_VERTICES = 12
_ROLLOUT_SCAN_VERTICES = 24


class MCTSCancelled(Exception):
    """Worker should stop and discard the job (e.g. user undid or turned AI off)."""


def _raise_if_cancelled(ev: Optional[Event]) -> None:
    if ev is not None and ev.is_set():
        raise MCTSCancelled()


def legal_actions(game: Game) -> list[int]:
    """Full legal moves with Ko (small boards / debug); large boards use legal_actions_tree."""
    if game.over:
        return []
    return game.legal_vertices() + [PASS_ACTION]


def legal_actions_tree(
    game: Game,
    rng: random.Random,
    cancel_event: Optional[Event] = None,
) -> list[int]:
    """MCTS tree edges: Ko-respecting sample of up to _TREE_SAMPLE_LEGALS plays + PASS."""
    if game.over:
        return []
    board = game.board
    color = game.current_player
    history_hashes = set(game.history)
    cands = [v for v in board.vertices() if board.empty_cells_of_vertex(v)]
    rng.shuffle(cands)
    legal: list[int] = []
    for i, vid in enumerate(cands):
        if i % 16 == 0:
            _raise_if_cancelled(cancel_event)
        if len(legal) >= _TREE_SAMPLE_LEGALS:
            break
        try:
            apply_move(board, vid, color, history_hashes)
            legal.append(vid)
        except IllegalMoveError:
            pass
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
) -> list[int]:
    """Rollout: sample plays + PASS without full enumeration."""
    if game.over:
        return []
    board = game.board
    color = game.current_player
    cands = [v for v in board.vertices() if board.empty_cells_of_vertex(v)]
    rng.shuffle(cands)
    legal: list[int] = []
    for i, vid in enumerate(cands[:_ROLLOUT_SCAN_VERTICES]):
        if i % 8 == 0:
            _raise_if_cancelled(cancel_event)
        try:
            apply_move_no_ko(board, vid, color)
            legal.append(vid)
            if len(legal) >= _ROLLOUT_TRY_VERTICES:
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


def _heuristic_outcome(g: Game, starter: str) -> float:
    """If rollout stops early, use area score as rough utility for starter (~±1)."""
    s = score(g.board)
    opp = opponent(starter)
    if s[starter] > s[opp]:
        return 1.0
    if s[starter] < s[opp]:
        return -1.0
    return 0.0


def _rollout_from_state(
    state: Game,
    rng: random.Random,
    cancel_event: Optional[Event] = None,
) -> float:
    """Random rollout from state; value for state.current_player: win 1, loss -1, draw 0."""
    starter = state.current_player
    g = state.copy_state()
    if g.over:
        if g.winner is None:
            return 0.0
        return 1.0 if g.winner == starter else -1.0
    for _ in range(_MAX_ROLLOUT_PLIES):
        _raise_if_cancelled(cancel_event)
        if g.over:
            break
        acts = _legal_actions_rollout(g, rng, cancel_event)
        if not acts:
            break
        _step_rollout(g, rng.choice(acts))
    if g.over:
        if g.winner is None:
            return 0.0
        return 1.0 if g.winner == starter else -1.0
    return _heuristic_outcome(g, starter)


@dataclass
class MCTSNode:
    parent: Optional[MCTSNode]
    action: Optional[int]
    children: list[MCTSNode] = field(default_factory=list)
    untried: list[int] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0


def _uct(parent: MCTSNode, child: MCTSNode, c_puct: float) -> float:
    if child.visits == 0:
        return float("inf")
    exploit = -child.value_sum / child.visits
    explore = c_puct * math.sqrt(math.log(parent.visits + 1) / child.visits)
    return exploit + explore


def choose_move_mcts(
    game: Game,
    iterations: int = 450,
    exploration: float = 1.4,
    rng: Optional[random.Random] = None,
    cancel_event: Optional[Event] = None,
) -> int:
    """
    MCTS for the side to move (vertex id or PASS_ACTION).
    Large boards: sampled legals per node; rollout uses a fast approximate rule set.
    If cancel_event.is_set(), raises MCTSCancelled (cooperative stop for lower CPU).
    """
    if rng is None:
        rng = random.Random()

    if game.over:
        raise GameOver("Game over")

    _raise_if_cancelled(cancel_event)

    root_snapshot = game.copy_state()
    acts0 = legal_actions_tree(root_snapshot, rng, cancel_event)
    if not acts0:
        raise RuntimeError("No legal actions")

    root = MCTSNode(parent=None, action=None, untried=list(acts0))

    for _ in range(iterations):
        _raise_if_cancelled(cancel_event)
        node = root
        state = root_snapshot.copy_state()
        path: list[MCTSNode] = [root]

        # select / expand
        while not state.over:
            _raise_if_cancelled(cancel_event)
            if node.untried:
                a = node.untried.pop(rng.randrange(len(node.untried)))
                child = MCTSNode(parent=node, action=a)
                node.children.append(child)
                step_game(state, a)
                path.append(child)
                node = child
                # child must get untried moves for this position or search stalls
                if not state.over:
                    ua = legal_actions_tree(state, rng, cancel_event)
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

        # simulate
        z = _rollout_from_state(state, rng, cancel_event)

        # backprop (negate per ply)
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
