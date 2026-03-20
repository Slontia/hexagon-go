"""
Pygame rendering.

Grid: vertex integer coords (gx, gy) at 2x scale -> pixels
  px = origin_x + gx * unit_w / 2
  py = origin_y + gy * unit_h
  unit_h = unit_w * sqrt(3) / 2 (equilateral triangle height)

Board: flat-top hex outline, gx: 0 .. 4*size, gy: 0 .. 2*size (2x scale).
"""

from __future__ import annotations
import math
import pygame
from typing import Optional

from .board import Board, BLACK, WHITE
from .game import Game
from .positional import compute_positional_overlay

# -----------------------------------------------------------------------
# Color constants
# -----------------------------------------------------------------------
C_BG         = (95,  58,  22)
C_BOARD_BG   = (185, 130,  60)
C_LINE       = (90,  52,  18)
C_BOUNDARY   = (55,  28,   8)
C_BLACK_P    = (20,  20,  20)
C_WHITE_P    = (240, 240, 230)
C_BLACK_OUT  = (60,  60,  60)
C_WHITE_OUT  = (150, 140, 130)
C_LAST_FILL  = (255, 180,  40, 90)
C_LAST_VERTEX_RING = (80, 200, 255)  # last-move vertex ring (distinct from cell highlight)
C_VERTEX_DOT = (90,  52,  18)
C_STAR_DOT   = (50,  25,   5)
# Territory overlay: must read clearly on C_BOARD_BG (tan); off-white alone is invisible.
C_TERR_WHITE_FILL = (255, 252, 248)
C_TERR_WHITE_RING = (40,  65, 140)  # navy outline so white territory pops on wood
C_TERR_BLACK_RING = (210, 190, 160)  # light halo so black dots aren’t confused with neutral
C_TEXT       = (230, 215, 185)
C_TEXT_DIM   = (160, 130,  80)
C_BTN_BG     = (120,  80,  30)
C_BTN_HOV    = (155, 110,  50)
C_BTN_BORDER = (160, 115,  55)
C_BLACK_IND  = (20,  20,  20)
C_WHITE_IND  = (240, 240, 230)
C_PANEL_BG   = (70,  42,  14)

# Board sizes offered in the new-game dialog
NEW_GAME_SIZE_OPTIONS = (5, 10, 15)

# Right panel: fixed Y positions (from top of window) so UI does not jump
PANEL_PAD_X = 15
PANEL_Y_TITLE = 26
PANEL_Y_LINE1 = 64
PANEL_Y_STATUS1 = 76
PANEL_Y_STATUS2 = 98
PANEL_Y_LINE2 = 124
PANEL_Y_BOARDSZ = 138
PANEL_Y_MOVE = 162
PANEL_Y_LINE3 = 188
PANEL_Y_RULE_TOP = 202
PANEL_RULE_DY = 20
PANEL_RULE_COUNT = 6
PANEL_BTN_H = 40
PANEL_BTN_GAP = 12
PANEL_BTN_BOTTOM_MARGIN = 20


class Renderer:
    def __init__(self, screen: pygame.Surface, game: Game):
        self.screen = screen
        self.game = game

        W, H = screen.get_size()
        self.panel_w = 220
        self.board_area_w = W - self.panel_w
        self.board_area_h = H

        self._compute_layout()
        self._font_large = pygame.font.SysFont("Arial", 28, bold=True)
        self._font_med   = pygame.font.SysFont("Arial", 20)
        self._font_small = pygame.font.SysFont("Arial", 16)

        self._hover_vid: Optional[int] = None
        self._precompute_pixel()

        self.vs_ai = False  # if True, White is played by MCTS
        self.ai_thinking = False  # main loop: True while AI thread runs on White's turn
        self.undo_enabled = False  # main loop: True when undo snapshot exists and allowed
        self.show_positional_judgment = False  # territory + atari/dead hints on triangles
        self._positional_hash: Optional[int] = None
        self._positional_territory: dict = {}
        self._positional_dead: dict = {}
        self._btn_pass = pygame.Rect(0, 0, 0, 0)
        self._btn_undo = pygame.Rect(0, 0, 0, 0)
        self._btn_new  = pygame.Rect(0, 0, 0, 0)
        self._btn_positional = pygame.Rect(0, 0, 0, 0)
        self._btn_ai = pygame.Rect(0, 0, 0, 0)
        self._panel_buttons_top = 0
        # new-game confirmation modal
        self.confirm_new_game = False
        self.new_game_board_size: int = NEW_GAME_SIZE_OPTIONS[-1]
        self._dlg_size_btns: dict[int, pygame.Rect] = {}
        self._dlg_confirm_box = pygame.Rect(0, 0, 0, 0)
        self._dlg_confirm_yes = pygame.Rect(0, 0, 0, 0)
        self._dlg_confirm_no = pygame.Rect(0, 0, 0, 0)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _compute_layout(self):
        board = self.game.board
        s = board.size

        # Vertex grid (2x scale): gx 0 .. 4s-2 at widest (gy=s), gy 0 .. 2s
        # px = origin_x + gx * unit_w / 2, py = origin_y + gy * unit_h
        # unit_h = unit_w * sqrt(3) / 2
        # board pixel width = (2s-1)*unit_w, height = s*sqrt(3)*unit_w

        margin = 40
        avail_w = self.board_area_w - 2 * margin
        avail_h = self.board_area_h - 2 * margin

        # flat-top hex bounding box: gx 0..4s, gy 0..2s
        unit_w_by_w = avail_w / (2 * s)
        unit_w_by_h = avail_h / (s * math.sqrt(3))
        unit_w = min(unit_w_by_w, unit_w_by_h)

        self.unit_w = unit_w
        self.unit_h = unit_w * math.sqrt(3) / 2

        board_px_w = 2 * s * unit_w
        board_px_h = 2 * s * self.unit_h

        self.origin_x = (self.board_area_w - board_px_w) / 2
        self.origin_y = (self.board_area_h - board_px_h) / 2

    def _grid_to_px(self, gx: int, gy: int) -> tuple[float, float]:
        """Map integer grid coords (2x scale) to pixel coords."""
        px = self.origin_x + gx * self.unit_w / 2
        py = self.origin_y + gy * self.unit_h
        return px, py

    def _precompute_pixel(self):
        board = self.game.board
        self._cell_poly: dict[tuple[int,int], list[tuple[float,float]]] = {}
        self._vertex_px: dict[int, tuple[float,float]] = {}

        # Cell polygons
        for cell in board.all_cells():
            corners_key = board._cell_corners_key(cell)
            poly = [self._grid_to_px(gx, gy) for gx, gy in corners_key]
            self._cell_poly[cell] = poly

        # Vertex positions
        for vid in board.vertices():
            gx, gy = board.vertex_pixel_key(vid)
            self._vertex_px[vid] = self._grid_to_px(gx, gy)

        # Ordered boundary polygon (pixel coords)
        self._boundary_poly_px: list[tuple[float, float]] = [
            self._grid_to_px(gx, gy)
            for gx, gy in board.boundary_polygon_keys()
        ]
        self._hex_poly_int = [(int(round(x)), int(round(y)))
                              for x, y in self._boundary_poly_px]

        # Exterior overlay
        W, H = self.screen.get_size()
        self._hex_exterior = pygame.Surface((W, H))
        self._hex_exterior.fill(C_BG)
        _KEY = ((C_BG[0] + 1) % 256, C_BG[1], C_BG[2])
        pygame.draw.polygon(self._hex_exterior, _KEY, self._hex_poly_int)
        self._hex_exterior.set_colorkey(_KEY)

    # ------------------------------------------------------------------
    # Main draw
    # ------------------------------------------------------------------

    def draw(self):
        self.screen.fill(C_BG)

        # 1. Fill the hexagonal region
        pygame.draw.polygon(self.screen, C_BOARD_BG, self._hex_poly_int)

        # 2. Draw grid lines
        self._draw_board_cells(self.screen)

        # 3. Clip exterior
        self.screen.blit(self._hex_exterior, (0, 0))

        # 4. Board outline
        self._draw_board_outline()

        # 5. Stars, pieces, last-move vertex, hover
        self._draw_stars(self.screen)
        self._draw_pieces(self.screen)
        self._draw_last_move_vertex()
        self._draw_hover(self.screen)

        # 6. Clip again
        self.screen.blit(self._hex_exterior, (0, 0))

        # 7. Re-draw outline
        self._draw_board_outline()

        # 8. Territory / atari overlay (after mask so dots are not covered)
        self._draw_positional_judgment(self.screen)

        # 9. Vertex dots and UI
        self._draw_vertices()
        self._draw_panel()
        if self.game.over:
            self._draw_game_over()
        if self.confirm_new_game:
            self._draw_confirm_new_game_dialog()
        pygame.display.flip()

    # ------------------------------------------------------------------
    # Board
    # ------------------------------------------------------------------

    def _draw_board_cells(self, surf: pygame.Surface):
        board = self.game.board
        for cell in board.all_cells():
            poly = self._cell_poly[cell]
            pygame.draw.polygon(surf, C_LINE, poly, 1)

    def _draw_board_outline(self):
        if len(self._boundary_poly_px) >= 3:
            pygame.draw.polygon(self.screen, C_BOUNDARY,
                                self._boundary_poly_px, 3)

    # ------------------------------------------------------------------
    # Pieces
    # ------------------------------------------------------------------

    def _draw_pieces(self, surf: pygame.Surface):
        board = self.game.board
        last_set = set(self.game.last_placed)

        for cell in board.all_cells():
            color = board.get(cell)
            if color is None:
                continue
            poly = self._cell_poly[cell]

            fill    = C_BLACK_P if color == BLACK else C_WHITE_P
            outline = C_BLACK_OUT if color == BLACK else C_WHITE_OUT

            if cell in last_set:
                hi = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
                pygame.draw.polygon(hi, (*C_LAST_FILL[:3], 120), poly)
                surf.blit(hi, (0, 0))

            pygame.draw.polygon(surf, fill, poly)
            pygame.draw.polygon(surf, outline, poly, 2)

    def _draw_positional_judgment(self, surf: pygame.Surface):
        """
        Dots per triangle: influence (BFS through empty / same color, blocked by
        opponent) on empty cells, plus 打吃 dots (1 lib, or 2 **adjacent** lib cells).
        Contested empties unmarked.
        """
        if not self.show_positional_judgment:
            return
        board = self.game.board
        h = board.state_hash()
        if self._positional_hash != h:
            self._positional_territory, self._positional_dead = compute_positional_overlay(board)
            self._positional_hash = h

        r_owned = max(4, int(self.unit_w * 0.15))
        r_dead = max(5, int(self.unit_w * 0.16))

        for cell in board.all_cells():
            poly = self._cell_poly.get(cell)
            if not poly:
                continue
            cx = sum(p[0] for p in poly) / len(poly)
            cy = sum(p[1] for p in poly) / len(poly)
            ix, iy = int(round(cx)), int(round(cy))

            if cell in self._positional_dead:
                dc = self._positional_dead[cell]
                if dc == BLACK:
                    pygame.draw.circle(surf, C_BLACK_P, (ix, iy), r_dead)
                    pygame.draw.circle(
                        surf,
                        C_TERR_BLACK_RING,
                        (ix, iy),
                        r_dead,
                        max(1, (r_dead + 2) // 5),
                    )
                else:
                    pygame.draw.circle(surf, C_TERR_WHITE_FILL, (ix, iy), r_dead)
                    pygame.draw.circle(
                        surf,
                        C_TERR_WHITE_RING,
                        (ix, iy),
                        r_dead,
                        max(2, (r_dead + 2) // 4),
                    )
                continue

            if board.get(cell) is not None:
                continue

            owner = self._positional_territory.get(cell)
            ring_w = max(2, (r_owned + 2) // 4)
            if owner == BLACK:
                pygame.draw.circle(surf, C_BLACK_P, (ix, iy), r_owned)
                pygame.draw.circle(
                    surf, C_TERR_BLACK_RING, (ix, iy), r_owned, max(1, ring_w - 1)
                )
            elif owner == WHITE:
                pygame.draw.circle(surf, C_TERR_WHITE_FILL, (ix, iy), r_owned)
                pygame.draw.circle(surf, C_TERR_WHITE_RING, (ix, iy), r_owned, ring_w)

    # ------------------------------------------------------------------
    # Hover preview
    # ------------------------------------------------------------------

    def _show_hover_preview(self) -> bool:
        """Hover preview off when game over, AI thinking, or vs-AI on White's turn."""
        if self.game.over or self._hover_vid is None:
            return False
        if self.ai_thinking:
            return False
        if self.vs_ai and self.game.current_player == WHITE:
            return False
        return True

    def _draw_hover(self, surf: pygame.Surface):
        if not self._show_hover_preview():
            return
        board = self.game.board
        empty = board.empty_cells_of_vertex(self._hover_vid)
        if not empty:
            return

        pl = self.game.current_player
        fill_rgb = C_BLACK_P if pl == BLACK else C_WHITE_P
        out_rgb = C_BLACK_OUT if pl == BLACK else C_WHITE_OUT
        hi = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for cell in empty:
            pygame.draw.polygon(hi, (*fill_rgb, 150), self._cell_poly[cell])
            pygame.draw.polygon(hi, (*out_rgb, 200), self._cell_poly[cell], 2)
        surf.blit(hi, (0, 0))

    # ------------------------------------------------------------------
    # Star points
    # ------------------------------------------------------------------

    def _draw_last_move_vertex(self):
        """Draw a ring at the last played vertex (with last_placed cell tint)."""
        if self.game.over:
            return
        vid = self.game.last_move_vertex
        if vid is None or vid not in self._vertex_px:
            return
        px, py = self._vertex_px[vid]
        r = max(6, int(self.unit_w * 0.55))
        pygame.draw.circle(self.screen, C_LAST_VERTEX_RING, (int(px), int(py)), r, 3)

    def _draw_stars(self, surf: pygame.Surface):
        board = self.game.board
        star_ids = board.star_vertex_ids()
        r = max(3, int(self.unit_w * 0.22))
        for vid in star_ids:
            if board.vertex_on_board_outline(vid):
                continue
            px, py = self._vertex_px[vid]
            pygame.draw.circle(surf, C_STAR_DOT, (int(px), int(py)), r)

    # ------------------------------------------------------------------
    # Vertex dots
    # ------------------------------------------------------------------

    def _draw_vertices(self):
        """Highlight vertex under cursor for a legal placement."""
        if not self._show_hover_preview():
            return
        board = self.game.board
        vid = self._hover_vid
        assert vid is not None
        if not board.empty_cells_of_vertex(vid):
            return
        pl = self.game.current_player
        fill_rgb = C_BLACK_P if pl == BLACK else C_WHITE_P
        out_rgb = C_BLACK_OUT if pl == BLACK else C_WHITE_OUT
        px, py = self._vertex_px[vid]
        r_hover = max(5, int(self.unit_w * 0.50))
        pygame.draw.circle(self.screen, fill_rgb, (int(px), int(py)), r_hover)
        pygame.draw.circle(self.screen, out_rgb, (int(px), int(py)), r_hover, 2)

    # ------------------------------------------------------------------
    # Right panel
    # ------------------------------------------------------------------

    def _layout_panel_buttons(self, panel_x: int, H: int) -> None:
        """Anchor the four buttons from the bottom so they never shift vertically."""
        x = panel_x + PANEL_PAD_X
        btn_w = self.panel_w - 2 * PANEL_PAD_X
        y = H - PANEL_BTN_BOTTOM_MARGIN - PANEL_BTN_H
        self._btn_new = pygame.Rect(x, y, btn_w, PANEL_BTN_H)
        y -= PANEL_BTN_H + PANEL_BTN_GAP
        self._btn_undo = pygame.Rect(x, y, btn_w, PANEL_BTN_H)
        y -= PANEL_BTN_H + PANEL_BTN_GAP
        self._btn_pass = pygame.Rect(x, y, btn_w, PANEL_BTN_H)
        y -= PANEL_BTN_H + PANEL_BTN_GAP
        self._btn_positional = pygame.Rect(x, y, btn_w, PANEL_BTN_H)
        y -= PANEL_BTN_H + PANEL_BTN_GAP
        self._btn_ai = pygame.Rect(x, y, btn_w, PANEL_BTN_H)
        self._panel_buttons_top = y

    def _draw_panel(self):
        W, H = self.screen.get_size()
        panel_x = self.board_area_w
        self._layout_panel_buttons(panel_x, H)

        pygame.draw.rect(self.screen, C_PANEL_BG,
                         pygame.Rect(panel_x, 0, self.panel_w, H))
        pygame.draw.line(self.screen, C_BOUNDARY, (panel_x, 0), (panel_x, H), 2)

        x = panel_x + PANEL_PAD_X
        x_right = W - PANEL_PAD_X

        t = self._font_large.render("Hex Go", True, C_TEXT)
        self.screen.blit(t, (x, PANEL_Y_TITLE))

        pygame.draw.line(
            self.screen, C_LINE, (panel_x + 10, PANEL_Y_LINE1), (x_right, PANEL_Y_LINE1), 1
        )

        if not self.game.over:
            player_label = "Black to play" if self.game.current_player == BLACK else "White to play"
            ind_color = C_BLACK_IND if self.game.current_player == BLACK else C_WHITE_IND
            ind_rect = pygame.Rect(x, PANEL_Y_STATUS1 + 2, 16, 16)
            pygame.draw.rect(self.screen, ind_color, ind_rect, border_radius=3)
            pygame.draw.rect(self.screen, C_LINE, ind_rect, 1, border_radius=3)
            t = self._font_med.render(player_label, True, C_TEXT)
            self.screen.blit(t, (x + 24, PANEL_Y_STATUS1))
            if self.ai_thinking:
                t2 = self._font_small.render("AI thinking…", True, C_TEXT_DIM)
                self.screen.blit(t2, (x, PANEL_Y_STATUS2))
        else:
            t = self._font_med.render("Game over", True, C_TEXT)
            self.screen.blit(t, (x, PANEL_Y_STATUS1))
            scores = self.game.scores or {}
            b = scores.get(BLACK, 0)
            w = scores.get(WHITE, 0)
            winner = self.game.winner
            if winner == BLACK:
                sub = "Black wins"
            elif winner == WHITE:
                sub = "White wins"
            else:
                sub = "Draw"
            t2 = self._font_small.render(f"{sub}  ({b} – {w})", True, C_TEXT_DIM)
            self.screen.blit(t2, (x, PANEL_Y_STATUS2))

        pygame.draw.line(
            self.screen, C_LINE, (panel_x + 10, PANEL_Y_LINE2), (x_right, PANEL_Y_LINE2), 1
        )

        t = self._font_small.render(f"Board size: {self.game.size}", True, C_TEXT_DIM)
        self.screen.blit(t, (x, PANEL_Y_BOARDSZ))

        t = self._font_small.render(f"Move: {len(self.game.history) - 1}", True, C_TEXT_DIM)
        self.screen.blit(t, (x, PANEL_Y_MOVE))

        pygame.draw.line(
            self.screen, C_LINE, (panel_x + 10, PANEL_Y_LINE3), (x_right, PANEL_Y_LINE3), 1
        )

        rules = [
            "Click a vertex to",
            "place stones in all",
            "empty adjacent cells.",
            "",
            "Two passes in a row",
            "ends the game.",
        ]
        for i, line in enumerate(rules[:PANEL_RULE_COUNT]):
            ry = PANEL_Y_RULE_TOP + i * PANEL_RULE_DY
            t = self._font_small.render(line, True, C_TEXT_DIM)
            self.screen.blit(t, (x, ry))

        sep_y = max(PANEL_Y_RULE_TOP + PANEL_RULE_COUNT * PANEL_RULE_DY + 8, self._panel_buttons_top - 14)
        pygame.draw.line(self.screen, C_LINE, (panel_x + 10, sep_y), (x_right, sep_y), 1)

        mouse_pos = pygame.mouse.get_pos()

        pj_on = self.show_positional_judgment
        btn_color = C_BTN_HOV if self._btn_positional.collidepoint(mouse_pos) else C_BTN_BG
        pygame.draw.rect(self.screen, btn_color, self._btn_positional, border_radius=6)
        pygame.draw.rect(self.screen, C_BTN_BORDER, self._btn_positional, 1, border_radius=6)
        pj_label = "Territory: ON" if pj_on else "Territory: OFF"
        t = self._font_med.render(pj_label, True, C_TEXT)
        self.screen.blit(t, t.get_rect(center=self._btn_positional.center))

        ai_on = self.vs_ai
        btn_color = C_BTN_HOV if self._btn_ai.collidepoint(mouse_pos) else C_BTN_BG
        pygame.draw.rect(self.screen, btn_color, self._btn_ai, border_radius=6)
        pygame.draw.rect(self.screen, C_BTN_BORDER, self._btn_ai, 1, border_radius=6)
        ai_label = "vs AI (White): ON" if ai_on else "vs AI (White): OFF"
        t = self._font_med.render(ai_label, True, C_TEXT)
        self.screen.blit(t, t.get_rect(center=self._btn_ai.center))

        pass_off = self._pass_disabled()
        if pass_off:
            btn_color = (75, 50, 20)
            lbl_col = C_TEXT_DIM
        else:
            btn_color = C_BTN_HOV if self._btn_pass.collidepoint(mouse_pos) else C_BTN_BG
            lbl_col = C_TEXT
        pygame.draw.rect(self.screen, btn_color, self._btn_pass, border_radius=6)
        pygame.draw.rect(self.screen, C_BTN_BORDER, self._btn_pass, 1, border_radius=6)
        t = self._font_med.render("Pass", True, lbl_col)
        self.screen.blit(t, t.get_rect(center=self._btn_pass.center))

        if self.undo_enabled:
            btn_color = C_BTN_HOV if self._btn_undo.collidepoint(mouse_pos) else C_BTN_BG
            lbl_col = C_TEXT
        else:
            btn_color = (75, 50, 20)
            lbl_col = C_TEXT_DIM
        pygame.draw.rect(self.screen, btn_color, self._btn_undo, border_radius=6)
        pygame.draw.rect(self.screen, C_BTN_BORDER, self._btn_undo, 1, border_radius=6)
        t = self._font_med.render("Undo", True, lbl_col)
        self.screen.blit(t, t.get_rect(center=self._btn_undo.center))

        btn_color = C_BTN_HOV if self._btn_new.collidepoint(mouse_pos) else C_BTN_BG
        pygame.draw.rect(self.screen, btn_color, self._btn_new, border_radius=6)
        pygame.draw.rect(self.screen, C_BTN_BORDER, self._btn_new, 1, border_radius=6)
        t = self._font_med.render("New Game", True, C_TEXT)
        self.screen.blit(t, t.get_rect(center=self._btn_new.center))

    # ------------------------------------------------------------------
    # New game confirmation
    # ------------------------------------------------------------------

    def sync_new_game_size_default(self) -> None:
        """When opening the dialog, default size = current if allowed, else 15."""
        s = self.game.size
        self.new_game_board_size = s if s in NEW_GAME_SIZE_OPTIONS else NEW_GAME_SIZE_OPTIONS[-1]

    def _draw_confirm_new_game_dialog(self):
        W, H = self.screen.get_size()
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (0, 0))

        box_w, box_h = 400, 300
        box = pygame.Rect(W // 2 - box_w // 2, H // 2 - box_h // 2, box_w, box_h)
        self._dlg_confirm_box = box
        pygame.draw.rect(self.screen, (80, 50, 20), box, border_radius=12)
        pygame.draw.rect(self.screen, C_BTN_BORDER, box, 2, border_radius=12)

        cx = W // 2
        y = box.top + 22
        for line in ("Start a new game?", "The current game will be lost."):
            t = self._font_med.render(line, True, C_TEXT)
            self.screen.blit(t, t.get_rect(centerx=cx, top=y))
            y += 26

        t = self._font_small.render("Board size", True, C_TEXT_DIM)
        self.screen.blit(t, t.get_rect(centerx=cx, top=y))
        y += 22

        self._dlg_size_btns = {}
        sw, sh = 96, 36
        sgap = 10
        row_w = len(NEW_GAME_SIZE_OPTIONS) * sw + (len(NEW_GAME_SIZE_OPTIONS) - 1) * sgap
        x_sz = cx - row_w // 2
        mouse_pos = pygame.mouse.get_pos()
        for i, sz in enumerate(NEW_GAME_SIZE_OPTIONS):
            rect = pygame.Rect(x_sz + i * (sw + sgap), y, sw, sh)
            self._dlg_size_btns[sz] = rect
            selected = sz == self.new_game_board_size
            hov = rect.collidepoint(mouse_pos)
            if selected:
                bg = C_BTN_HOV if hov else C_BTN_BG
                border_w = 2
            else:
                bg = (95, 65, 30) if hov else (75, 50, 22)
                border_w = 1
            pygame.draw.rect(self.screen, bg, rect, border_radius=8)
            pygame.draw.rect(self.screen, C_BTN_BORDER, rect, border_w, border_radius=8)
            t = self._font_med.render(str(sz), True, C_TEXT)
            self.screen.blit(t, t.get_rect(center=rect.center))
        y += sh + 16

        t = self._font_small.render("Enter confirm · Esc cancel", True, C_TEXT_DIM)
        self.screen.blit(t, t.get_rect(centerx=cx, top=y))
        y += 20

        btn_w, btn_h = 140, 40
        gap = 24
        total_w = btn_w * 2 + gap
        x0 = cx - total_w // 2
        y_btn = box.bottom - btn_h - 20

        self._dlg_confirm_no = pygame.Rect(x0, y_btn, btn_w, btn_h)
        self._dlg_confirm_yes = pygame.Rect(x0 + btn_w + gap, y_btn, btn_w, btn_h)

        for rect, label, is_primary in (
            (self._dlg_confirm_no, "Cancel", False),
            (self._dlg_confirm_yes, "OK", True),
        ):
            hov = rect.collidepoint(mouse_pos)
            bg = C_BTN_HOV if hov else (C_BTN_BG if is_primary else (90, 60, 25))
            pygame.draw.rect(self.screen, bg, rect, border_radius=8)
            pygame.draw.rect(self.screen, C_BTN_BORDER, rect, 1, border_radius=8)
            t = self._font_med.render(label, True, C_TEXT)
            self.screen.blit(t, t.get_rect(center=rect.center))

    # ------------------------------------------------------------------
    # Game over overlay
    # ------------------------------------------------------------------

    def _draw_game_over(self):
        W, H = self.screen.get_size()
        # dim board only; keep right panel readable
        overlay = pygame.Surface((self.board_area_w, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))

        cx = self.board_area_w // 2

        scores = self.game.scores or {}
        b = scores.get(BLACK, 0)
        w = scores.get(WHITE, 0)
        winner = self.game.winner

        lines = ["Game Over"]
        if winner == BLACK:
            lines.append("Black wins!")
        elif winner == WHITE:
            lines.append("White wins!")
        else:
            lines.append("Draw!")
        lines.append(f"Black: {b}    White: {w}")

        total_h = len(lines) * 45 + 20
        box_w, box_h = 340, total_h + 20
        box = pygame.Rect(cx - box_w // 2, H // 2 - box_h // 2, box_w, box_h)
        pygame.draw.rect(self.screen, (80, 50, 20), box, border_radius=12)
        pygame.draw.rect(self.screen, C_BTN_BORDER, box, 2, border_radius=12)

        y = box.top + 20
        for i, line in enumerate(lines):
            font = self._font_large if i < 2 else self._font_med
            t = font.render(line, True, C_TEXT)
            self.screen.blit(t, t.get_rect(centerx=cx, top=y))
            y += 45

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def _pass_disabled(self) -> bool:
        """vs-AI: Pass disabled on White's turn or while AI is thinking."""
        if not self.vs_ai:
            return False
        return self.game.current_player == WHITE or self.ai_thinking

    def handle_mouse_motion(self, pos: tuple[int, int]):
        self._hover_vid = self._find_nearest_vertex(pos)

    def handle_click(self, pos: tuple[int, int]) -> Optional[str]:
        if self.confirm_new_game:
            if self._dlg_confirm_yes.collidepoint(pos):
                return "new_game_confirm"
            if self._dlg_confirm_no.collidepoint(pos):
                return "new_game_cancel"
            for sz, rect in self._dlg_size_btns.items():
                if rect.collidepoint(pos):
                    self.new_game_board_size = sz
                    return None
            if not self._dlg_confirm_box.collidepoint(pos):
                return "new_game_cancel"
            return None
        if self._btn_ai.collidepoint(pos):
            return "toggle_ai"
        if self._btn_positional.collidepoint(pos):
            return "toggle_positional"
        if self._btn_pass.collidepoint(pos):
            if self._pass_disabled():
                return None
            return "pass"
        if self._btn_undo.collidepoint(pos):
            if self.undo_enabled:
                return "undo"
            return None
        if self._btn_new.collidepoint(pos):
            return "new_game_prompt"
        if self.game.over:
            return None
        if self.ai_thinking:
            return None
        if self.vs_ai and self.game.current_player == WHITE:
            return None
        vid = self._find_nearest_vertex(pos)
        if vid is not None and self.game.board.empty_cells_of_vertex(vid):
            return ("move", vid)
        return None

    def _find_nearest_vertex(self, pos: tuple[int, int]) -> Optional[int]:
        mx, my = pos
        if mx >= self.board_area_w:
            return None

        threshold = self.unit_w * 1.0
        best_vid = None
        best_dist = float("inf")

        for vid, (px, py) in self._vertex_px.items():
            dist = math.hypot(mx - px, my - py)
            if dist < threshold and dist < best_dist:
                best_dist = dist
                best_vid = vid

        return best_vid

    def sync_cursor(self, pos: tuple[int, int]) -> None:
        """Show system 'no' cursor over the board while AI is thinking."""
        mx, _ = pos
        over_board = mx < self.board_area_w
        if (
            self.ai_thinking
            and over_board
            and not self.game.over
            and hasattr(pygame, "SYSTEM_CURSOR_NO")
        ):
            pygame.mouse.set_system_cursor(pygame.SYSTEM_CURSOR_NO)
        elif hasattr(pygame, "SYSTEM_CURSOR_ARROW"):
            pygame.mouse.set_system_cursor(pygame.SYSTEM_CURSOR_ARROW)
