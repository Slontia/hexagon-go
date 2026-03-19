"""
Positional judgment overlay: influence-style empty-cell hints and atari markers.

Influence: multi-source BFS from each color’s stones through empty and same-color
cells; opponent stones block. An empty triangle is marked only if it is clearly
closer to one side than the other (distance margin). Contested / symmetric cells
are not marked.

Dead / atari hint: groups with <= 1 liberty get the opponent’s dot on each stone.
"""

from __future__ import annotations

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


def dead_stone_dot_owner(board: Board) -> dict[CellKey, str]:
    """
    Map each cell that is part of a group with <= 1 liberty to the opponent
    color (the dot color to draw — captor / threat side).
    """
    result: dict[CellKey, str] = {}
    visited: set[CellKey] = set()

    for cell in board.all_cells():
        color = board.get(cell)
        if color not in (BLACK, WHITE) or cell in visited:
            continue
        group = board.connected_group(cell)
        visited |= group
        if board.liberties(group) > 1:
            continue
        opp = opponent(color)
        for c in group:
            result[c] = opp

    return result


def compute_positional_overlay(board: Board) -> tuple[dict[CellKey, Optional[str]], dict[CellKey, str]]:
    """(empty_cell -> BLACK/WHITE or absent if neutral, stone_cell -> dot color = opponent)."""
    return influence_ownership_per_cell(board), dead_stone_dot_owner(board)
