"""
Positional judgment overlay: influence-style empty-cell hints and atari markers.

Influence: multi-source BFS from each color’s stones through empty and same-color
cells; opponent stones block. An empty triangle is marked only if it is clearly
closer to one side than the other (distance margin). Contested / symmetric cells
are not marked.

Dead / atari hint: 1 liberty, or 2 liberties that share a play vertex (共顶点或共边；
一次落子可同时消掉这两气).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

from .board import BLACK, WHITE, Board, CellKey, opponent

_INF = 10**9


def _min_dist_from_color_network(board: Board, source_color: str) -> dict[CellKey, int]:
    """
    Shortest step count from the nearest `source_color` stone, moving only through
    empty triangles and `source_color` triangles. Opponent stones are impassable.
    All source_color cells have distance 0.
    """
    opp = opponent(source_color)
    dist: dict[CellKey, int] = {c: _INF for c in board.all_cells()}
    q: deque[CellKey] = deque()

    for c in board.all_cells():
        if board.get(c) == source_color:
            dist[c] = 0
            q.append(c)

    while q:
        cur = q.popleft()
        d = dist[cur]
        for nb in board.neighbors(cur):
            stone = board.get(nb)
            if stone == opp:
                continue
            nd = d + 1
            if stone is None:
                if dist[nb] > nd:
                    dist[nb] = nd
                    q.append(nb)
            elif stone == source_color:
                if dist[nb] > 0:
                    dist[nb] = 0
                    q.append(nb)

    return dist


def influence_ownership_per_cell(board: Board, margin: int = 1) -> dict[CellKey, Optional[str]]:
    """
    Empty cells only. BLACK / WHITE if that side’s network is at least `margin`
    steps closer than the other; otherwise omitted (neutral, no overlay).
    """
    if margin < 0:
        margin = 0
    d_black = _min_dist_from_color_network(board, BLACK)
    d_white = _min_dist_from_color_network(board, WHITE)
    ownership: dict[CellKey, Optional[str]] = {}

    for cell in board.all_cells():
        if board.get(cell) is not None:
            continue
        b = d_black[cell]
        w = d_white[cell]
        if b >= _INF and w >= _INF:
            continue
        if b + margin <= w:
            ownership[cell] = BLACK
        elif w + margin <= b:
            ownership[cell] = WHITE

    return ownership


def influence_advantage(board: Board, for_color: str, *, distance_scale: float = 0.22) -> float:
    """
    Continuous estimate in [-1, 1]: positive favors ``for_color``.

    For each empty triangle, compare BFS distances to Black vs White networks
    (same propagation rules as the overlay). Uses tanh of the gap so contested
    points contribute weakly; clearly one-sided empties contribute strongly.
    """
    d_black = _min_dist_from_color_network(board, BLACK)
    d_white = _min_dist_from_color_network(board, WHITE)
    acc = 0.0
    n = 0
    for cell in board.all_cells():
        if board.get(cell) is not None:
            continue
        b = d_black[cell]
        w = d_white[cell]
        if b >= _INF and w >= _INF:
            continue
        if for_color == BLACK:
            acc += math.tanh((w - b) * distance_scale)
        else:
            acc += math.tanh((b - w) * distance_scale)
        n += 1
    if n == 0:
        return 0.0
    return max(-1.0, min(1.0, acc / n))


def _liberty_cells(board: Board, group: set[CellKey]) -> set[CellKey]:
    """Empty triangles adjacent to the group (each liberty cell once)."""
    lib: set[CellKey] = set()
    for cell in group:
        for nb in board.neighbors(cell):
            if board.get(nb) is None:
                lib.add(nb)
    return lib


def _is_atari_threat_for_overlay(board: Board, group: set[CellKey]) -> bool:
    """
    打吃提示：
    - 一口气：算打吃；
    - 两口气：当两口所在空三角 **共顶点**（因而共边或仅尖角相接）时算打吃——
      与「共边」一致且覆盖「两气相邻」的常见棋形；两口无公共落子点则不标。
    """
    lib = _liberty_cells(board, group)
    n = len(lib)
    if n == 1:
        return True
    if n == 2:
        a, b = tuple(lib)
        return board.cells_share_play_vertex(a, b)
    return False


def atari_tactics_signal(board: Board, for_color: str, *, stone_scale: float = 0.11) -> float:
    """
    Rough tactical lean in [-1, 1] for MCTS leaves: positive when the opponent has
    more stones in 打吃-shaped groups than we do (same rule as the overlay).
    """
    opp_c = opponent(for_color)

    def stones_in_atari_shaped_groups(c: str) -> int:
        visited: set[CellKey] = set()
        n = 0
        for cell in board.all_cells():
            if board.get(cell) != c or cell in visited:
                continue
            grp = board.connected_group(cell)
            visited |= grp
            if _is_atari_threat_for_overlay(board, grp):
                n += len(grp)
        return n

    own = stones_in_atari_shaped_groups(for_color)
    op = stones_in_atari_shaped_groups(opp_c)
    return max(-1.0, min(1.0, math.tanh((op - own) * stone_scale)))


def dead_stone_dot_owner(board: Board) -> dict[CellKey, str]:
    """
    Map stones in groups that count as 打吃 (1 liberty, or 2 liberties sharing a
    play vertex) to the opponent dot color.
    """
    result: dict[CellKey, str] = {}
    visited: set[CellKey] = set()

    for cell in board.all_cells():
        color = board.get(cell)
        if color not in (BLACK, WHITE) or cell in visited:
            continue
        group = board.connected_group(cell)
        visited |= group
        if not _is_atari_threat_for_overlay(board, group):
            continue
        opp = opponent(color)
        for c in group:
            result[c] = opp

    return result


def compute_positional_overlay(board: Board) -> tuple[dict[CellKey, Optional[str]], dict[CellKey, str]]:
    """(empty_cell -> BLACK/WHITE or absent if neutral, stone_cell -> dot color = opponent)."""
    return influence_ownership_per_cell(board), dead_stone_dot_owner(board)
