"""
Game state machine: board, side to move, Ko history hashes, pass count, phase.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from .board import Board, BLACK, WHITE, opponent
from .rules import apply_move, get_legal_vertices, score, IllegalMoveError


class GameOver(Exception):
    pass


@dataclass
class Game:
    size: int = 15

    board: Board = field(default_factory=lambda: None)  # type: ignore
    current_player: str = BLACK
    history: list[int] = field(default_factory=list)  # board hashes for Ko
    consecutive_passes: int = 0
    over: bool = False
    winner: Optional[str] = None
    scores: Optional[dict[str, int]] = None
    # cells filled on last play (highlight)
    last_placed: list[tuple[int,int]] = field(default_factory=list)
    # last played vertex id (ring marker)
    last_move_vertex: Optional[int] = None

    def __post_init__(self):
        if self.board is None:
            self.board = Board(size=self.size)
        self.history.append(self.board.state_hash())

    def _count_color(self, board: Board, color: str) -> int:
        return sum(1 for c in board.all_cells() if board.get(c) == color)

    def play(self, vertex_id: int) -> tuple[list[tuple[int, int]], int]:
        """
        Play at vertex_id for the side to move.
        Returns (cells filled, opponent stones captured).
        Raises IllegalMoveError / GameOver when illegal or already over.
        """
        if self.over:
            raise GameOver("Game is already over")

        opp = opponent(self.current_player)
        opp_before = self._count_color(self.board, opp)

        new_board = apply_move(
            self.board, vertex_id, self.current_player, set(self.history)
        )

        opp_after = self._count_color(new_board, opp)
        captured_opp = opp_before - opp_after

        placed = self.board.empty_cells_of_vertex(vertex_id)
        self.board = new_board
        self.history.append(new_board.state_hash())
        self.consecutive_passes = 0
        self.last_placed = placed
        self.last_move_vertex = vertex_id

        self.current_player = opponent(self.current_player)
        return placed, captured_opp

    def pass_turn(self):
        """Pass; two consecutive passes end the game."""
        if self.over:
            raise GameOver("Game is already over")
        self.consecutive_passes += 1
        self.last_placed = []
        self.last_move_vertex = None
        if self.consecutive_passes >= 2:
            self._end_game()
        else:
            self.current_player = opponent(self.current_player)

    def _end_game(self):
        self.over = True
        self.scores = score(self.board)
        b = self.scores[BLACK]
        w = self.scores[WHITE]
        if b > w:
            self.winner = BLACK
        elif w > b:
            self.winner = WHITE
        else:
            self.winner = None  # draw

    def legal_vertices(self) -> list[int]:
        """All legal vertex ids for the side to move."""
        return get_legal_vertices(self.board, self.current_player, self.history)

    def has_legal_move(self) -> bool:
        return len(self.legal_vertices()) > 0

    def copy_state(self) -> "Game":
        """Deep copy for MCTS (does not run __post_init__ / duplicate initial history)."""
        g = Game.__new__(Game)
        g.size = self.size
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.history = list(self.history)
        g.consecutive_passes = self.consecutive_passes
        g.over = self.over
        g.winner = self.winner
        g.scores = dict(self.scores) if self.scores else None
        g.last_placed = list(self.last_placed)
        g.last_move_vertex = self.last_move_vertex
        return g

    def restore_snapshot(self, src: "Game") -> None:
        """Overwrite this instance from src (same object id for UI references)."""
        self.size = src.size
        self.board = src.board.copy()
        self.current_player = src.current_player
        self.history = list(src.history)
        self.consecutive_passes = src.consecutive_passes
        self.over = src.over
        self.winner = src.winner
        self.scores = dict(src.scores) if src.scores else None
        self.last_placed = list(src.last_placed)
        self.last_move_vertex = src.last_move_vertex
