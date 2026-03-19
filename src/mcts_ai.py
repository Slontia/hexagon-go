"""
纯 MCTS（蒙特卡洛树搜索）AI，无神经网络。

动作：顶点 id 或 PASS（-1）。效用从「模拟起点」方视角 ±1 / 0，回传时沿路径交替取反。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .board import opponent
from .game import Game, GameOver
from .rules import IllegalMoveError, apply_move, apply_move_no_ko, score


# 与顶点 id 不冲突（顶点为非负 int）
PASS_ACTION = -1

# 树搜索：全盘枚举合法点在大棋盘极慢（如 n=14 可达 600+ 点），抽样扩展仍含 Ko
_TREE_SAMPLE_LEGALS = 80  # 每节点最多保留这么多「非 pass」候选；必含 PASS

# rollout：步数上限 + 未终局用 score；每步严格限制试子次数（apply 会整盘拷贝）
_MAX_ROLLOUT_PLIES = 16
_ROLLOUT_TRY_VERTICES = 12  # 每步最多收集这么多合法落点
_ROLLOUT_SCAN_VERTICES = 24  # 每步最多试这么多候选顶点（含非法）


def legal_actions(game: Game) -> list[int]:
    """含 Ko 的完整合法着法（小棋盘/调试）；大棋盘请用 legal_actions_tree。"""
    if game.over:
        return []
    return game.legal_vertices() + [PASS_ACTION]


def legal_actions_tree(game: Game, rng: random.Random) -> list[int]:
    """MCTS 树节点：带 Ko，抽样至多 _TREE_SAMPLE_LEGALS 个落点 + PASS。"""
    if game.over:
        return []
    board = game.board
    color = game.current_player
    history_hashes = set(game.history)
    cands = [v for v in board.vertices() if board.empty_cells_of_vertex(v)]
    rng.shuffle(cands)
    legal: list[int] = []
    for vid in cands:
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


def _legal_actions_rollout(game: Game, rng: random.Random) -> list[int]:
    """随机模拟：抽样若干可下点 + Pass，避免全盘枚举。"""
    if game.over:
        return []
    board = game.board
    color = game.current_player
    cands = [v for v in board.vertices() if board.empty_cells_of_vertex(v)]
    rng.shuffle(cands)
    legal: list[int] = []
    for vid in cands[:_ROLLOUT_SCAN_VERTICES]:
        try:
            apply_move_no_ko(board, vid, color)
            legal.append(vid)
            if len(legal) >= _ROLLOUT_TRY_VERTICES:
                break
        except IllegalMoveError:
            pass
    return legal + [PASS_ACTION]


def _step_rollout(game: Game, action: int) -> None:
    """随机模拟：不更新 history，不做 Ko。"""
    if action == PASS_ACTION:
        game.pass_turn()
    else:
        game.board = apply_move_no_ko(game.board, action, game.current_player)
        game.current_player = opponent(game.current_player)
        game.consecutive_passes = 0


def _heuristic_outcome(g: Game, starter: str) -> float:
    """未终局时用 score 粗估形势，返回对 starter 的效用（约 ±1）。"""
    s = score(g.board)
    opp = opponent(starter)
    if s[starter] > s[opp]:
        return 1.0
    if s[starter] < s[opp]:
        return -1.0
    return 0.0


def _rollout_from_state(state: Game, rng: random.Random) -> float:
    """从 state 开始随机模拟，返回对 state.current_player（行棋方）的效用：胜 1、负 -1、平 0。"""
    starter = state.current_player
    g = state.copy_state()
    if g.over:
        if g.winner is None:
            return 0.0
        return 1.0 if g.winner == starter else -1.0
    for _ in range(_MAX_ROLLOUT_PLIES):
        if g.over:
            break
        acts = _legal_actions_rollout(g, rng)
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
) -> int:
    """
    在「当前局面、当前行棋方」下用 MCTS 选一手（顶点 id 或 PASS_ACTION）。
    大棋盘上对每个节点抽样部分合法着法以控制耗时；rollout 仍用快速近似规则。
    """
    if rng is None:
        rng = random.Random()

    if game.over:
        raise GameOver("Game over")

    root_snapshot = game.copy_state()
    acts0 = legal_actions_tree(root_snapshot, rng)
    if not acts0:
        raise RuntimeError("No legal actions")

    root = MCTSNode(parent=None, action=None, untried=list(acts0))

    for _ in range(iterations):
        node = root
        state = root_snapshot.copy_state()
        path: list[MCTSNode] = [root]

        # 选择与扩展
        while not state.over:
            if node.untried:
                a = node.untried.pop(rng.randrange(len(node.untried)))
                child = MCTSNode(parent=node, action=a)
                node.children.append(child)
                step_game(state, a)
                path.append(child)
                node = child
                # 新节点必须带上「当前局面」的待尝试着法，否则后续只能停在叶子无法继续展开
                if not state.over:
                    ua = legal_actions_tree(state, rng)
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

        # 模拟
        z = _rollout_from_state(state, rng)

        # 回传（路径上交替取反）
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
