"""
Rules: play, capture, Ko (global repetition), scoring.
"""

from __future__ import annotations
from .board import Board, BLACK, WHITE, opponent


class IllegalMoveError(Exception):
    pass


def apply_move(board: Board, vertex_id: int, color: str,
               history_hashes: set[int]) -> Board:
    """
    Play at vertex_id for color; return a new board.
    Raises IllegalMoveError if illegal.

    Steps:
      1. Adjacent empty cells for this vertex
      2. If none, illegal
      3. Copy board, fill those cells with color
      4. Remove dead opponent groups, then dead own groups
      5. Ko: if resulting hash is in history_hashes, illegal
      6. Return new board
    """
    empty = board.empty_cells_of_vertex(vertex_id)
    if not empty:
        raise IllegalMoveError("No empty cells adjacent to this vertex")

    new_board = board.copy()
    for cell in empty:
        new_board.set(cell, color)

    _remove_dead(new_board, opponent(color))
    _remove_dead(new_board, color)

    h = new_board.state_hash()
    if h in history_hashes:
        raise IllegalMoveError("Forbidden: repeated board position (Ko rule)")

    return new_board


def apply_move_no_ko(board: Board, vertex_id: int, color: str) -> Board:
    """Same as apply_move but no Ko check (fast path for MCTS rollout)."""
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
    """Enumerate legals without Ko (rollout helper)."""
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
    """Remove all dead groups of color (in place)."""
    visited = set()
    for cell in board.all_cells():
        if board.get(cell) == color and cell not in visited:
            group = board.connected_group(cell)
            visited |= group
            if board.liberties(group) == 0:
                for c in group:
                    board.set(c, None)


def get_legal_vertices(board: Board, color: str, history: list[int]) -> list[int]:
    """All vertex ids where color can legally play (with Ko)."""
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
    Territory: stones plus empty regions touching only one color.

    Each empty connected region:
      - only adjacent to BLACK -> BLACK
      - only adjacent to WHITE -> WHITE
      - otherwise neutral

    Returns {BLACK: int, WHITE: int}.
    """
    counts = {BLACK: 0, WHITE: 0}

    for cell in board.all_cells():
        c = board.get(cell)
        if c in counts:
            counts[c] += 1

    visited_empty: set[tuple[int,int]] = set()
    for cell in board.all_cells():
        if board.get(cell) is not None or cell in visited_empty:
            continue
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
