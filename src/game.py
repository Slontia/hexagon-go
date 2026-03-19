"""
游戏状态机模块

管理：
  - 当前棋盘状态
  - 当前玩家（轮次）
  - 历史盘面（用于 Ko 检测）
  - 连续 pass 计数（双方均 pass 则终局）
  - 游戏阶段（进行中 / 结束）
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
    history: list[int] = field(default_factory=list)   # 历史盘面 hash
    consecutive_passes: int = 0
    over: bool = False
    winner: Optional[str] = None
    scores: Optional[dict[str, int]] = None
    # 上一手落子的格子（用于高亮）
    last_placed: list[tuple[int,int]] = field(default_factory=list)
    # 上一手点击的顶点 id（醒目标记落子位置）
    last_move_vertex: Optional[int] = None

    def __post_init__(self):
        if self.board is None:
            self.board = Board(size=self.size)
        # 记录初始盘面
        self.history.append(self.board.state_hash())

    def _count_color(self, board: Board, color: str) -> int:
        return sum(1 for c in board.all_cells() if board.get(c) == color)

    def play(self, vertex_id: int) -> tuple[list[tuple[int, int]], int]:
        """
        当前玩家在 vertex_id 落子。
        返回 (本次落下的格子列表, 提掉的对方棋子数)。
        若非法则抛出 IllegalMoveError。
        若游戏已结束则抛出 GameOver。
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
        """当前玩家 pass。连续两次 pass 则终局。"""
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
            self.winner = None  # 平局

    def legal_vertices(self) -> list[int]:
        """返回当前玩家的所有合法顶点。"""
        return get_legal_vertices(self.board, self.current_player, self.history)

    def has_legal_move(self) -> bool:
        return len(self.legal_vertices()) > 0

    def copy_state(self) -> "Game":
        """深拷贝局面，供 MCTS 等模拟使用（不会再次执行 __post_init__ 写入 history）。"""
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
        """用 src 的局面覆盖当前实例（保持对象 id，供 UI 引用同一 Game）。"""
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
