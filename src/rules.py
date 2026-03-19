"""
Game rules module

实现：
  - 落子逻辑
  - 死子判断与提子
  - Ko（全局同形再现）检测
  - 终局计分
"""

from __future__ import annotations
from typing import Optional
from .board import Board, BLACK, WHITE, opponent


class IllegalMoveError(Exception):
    pass


def apply_move(board: Board, vertex_id: int, color: str,
               history_hashes: set[int]) -> Board:
    """
    在 board 上执行一手棋，返回新棋盘状态。
    若落子非法则抛出 IllegalMoveError。

    落子流程：
      1. 找到顶点周围所有空格
      2. 若没有空格，非法
      3. 在临时棋盘上落子
      4. 先提对方死子，再提己方死子
      5. Ko 检测：若新盘面在历史中出现过，非法
      6. 返回新棋盘
    """
    empty = board.empty_cells_of_vertex(vertex_id)
    if not empty:
        raise IllegalMoveError("No empty cells adjacent to this vertex")

    # 在副本上落子
    new_board = board.copy()
    for cell in empty:
        new_board.set(cell, color)

    # 先提对方死子
    _remove_dead(new_board, opponent(color))
    # 再提己方死子
    _remove_dead(new_board, color)

    # Ko 检测（用 set，避免模拟时 O(历史长度) 拖慢）
    h = new_board.state_hash()
    if h in history_hashes:
        raise IllegalMoveError("Forbidden: repeated board position (Ko rule)")

    return new_board


def apply_move_no_ko(board: Board, vertex_id: int, color: str) -> Board:
    """
    与 apply_move 相同但不检查 Ko，供 MCTS 随机模拟等高频路径使用。
    """
    empty = board.empty_cells_of_vertex(vertex_id)
    if not empty:
        raise IllegalMoveError("No empty cells adjacent to this vertex")

    new_board = board.copy()
    for cell in empty:
        new_board.set(cell, color)

    _remove_dead(new_board, opponent(color))
    _remove_dead(new_board, color)
    return new_board


def get_legal_vertices_fast(board: Board, color: str) -> list[int]:
    """合法点枚举（不做 Ko），用于 rollout。"""
    legal = []
    for vid in board.vertices():
        if not board.empty_cells_of_vertex(vid):
            continue
        try:
            apply_move_no_ko(board, vid, color)
            legal.append(vid)
        except IllegalMoveError:
            pass
    return legal


def _remove_dead(board: Board, color: str):
    """提掉指定颜色的所有死子（原地修改）。"""
    visited = set()
    for cell in board.all_cells():
        if board.get(cell) == color and cell not in visited:
            group = board.connected_group(cell)
            visited |= group
            if board.liberties(group) == 0:
                for c in group:
                    board.set(c, None)


def get_legal_vertices(board: Board, color: str, history: list[int]) -> list[int]:
    """
    返回当前局面下，color 方可以合法落子的所有顶点 id 列表。
    """
    history_hashes = set(history)
    legal = []
    for vid in board.vertices():
        if not board.empty_cells_of_vertex(vid):
            continue
        try:
            apply_move(board, vid, color, history_hashes)
            legal.append(vid)
        except IllegalMoveError:
            pass
    return legal


def score(board: Board) -> dict[str, int]:
    """
    终局计分：连子带空。

    对每片空白连通块，判断其归属：
      - 若只与 BLACK 相邻 → 归 BLACK
      - 若只与 WHITE 相邻 → 归 WHITE
      - 否则 → 中立（不计分）

    返回 {BLACK: int, WHITE: int}
    """
    counts = {BLACK: 0, WHITE: 0}

    # 统计棋子数
    for cell in board.all_cells():
        c = board.get(cell)
        if c in counts:
            counts[c] += 1

    # 统计围住的空格
    visited_empty: set[tuple[int,int]] = set()
    for cell in board.all_cells():
        if board.get(cell) is not None or cell in visited_empty:
            continue
        # BFS 空白连通块
        group: set[tuple[int,int]] = set()
        queue = [cell]
        border_colors: set[str] = set()
        while queue:
            cur = queue.pop()
            if cur in group:
                continue
            group.add(cur)
            for nb in board.neighbors(cur):
                nb_color = board.get(nb)
                if nb_color is None:
                    if nb not in group:
                        queue.append(nb)
                elif nb_color in (BLACK, WHITE):
                    border_colors.add(nb_color)
        visited_empty |= group
        if len(border_colors) == 1:
            owner = border_colors.pop()
            counts[owner] += len(group)

    return counts
