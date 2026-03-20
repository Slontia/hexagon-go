"""Hexagonal Go variant — desktop entry point."""

import queue
import sys
import threading
import pygame
from src.audio_assets import GameSounds, load_game_sounds, play_move_feedback
from src.board import WHITE
from src.game import Game, GameOver
from src.mcts_ai import MCTSCancelled, PASS_ACTION, choose_move_mcts
from src.renderer import Renderer
from src.rules import IllegalMoveError

WINDOW_W = 1100
WINDOW_H = 800
FPS = 60
DEFAULT_BOARD_SIZE = 15


def new_game(size: int = DEFAULT_BOARD_SIZE) -> tuple[Game, Renderer, pygame.Surface]:
    game = Game(size=size)
    screen = pygame.display.get_surface()
    renderer = Renderer(screen, game)
    return game, renderer


class AiWorker:
    """Run MCTS on a worker thread; job_nonce drops stale results after new game / AI off."""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._cancel: threading.Event | None = None

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def cancel_current(self) -> None:
        """Signal the running search to exit early (cooperative; saves CPU)."""
        if self._cancel is not None:
            self._cancel.set()

    def start(self, snapshot: Game, job_nonce: int) -> None:
        if self.busy():
            return

        cancel_ev = threading.Event()
        self._cancel = cancel_ev

        def run() -> None:
            try:
                # iterations=None → board-size defaults (see mcts_config.recommended_iterations_*)
                action = choose_move_mcts(snapshot, cancel_event=cancel_ev)
                self._q.put((job_nonce, "ok", action))
            except MCTSCancelled:
                pass
            except Exception as e:  # noqa: BLE001
                self._q.put((job_nonce, "err", e))

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def poll(self):
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None


def main():
    pygame.init()
    pygame.display.set_caption("Hex Go")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    clock = pygame.time.Clock()
    sounds: GameSounds = load_game_sounds()

    game, renderer = new_game(DEFAULT_BOARD_SIZE)
    # undo: snapshot before each move (play / pass, both colors)
    undo_stack: list[Game] = []
    # transient error line in panel
    error_msg: str = ""
    error_timer: int = 0
    game_nonce: int = 0
    ai_worker = AiWorker()

    running = True
    while running:
        dt = clock.tick(FPS)
        if error_timer > 0:
            error_timer -= dt

        # apply finished AI moves before input (same-frame ordering)
        while True:
            got = ai_worker.poll()
            if got is None:
                break
            job_nonce, kind, data = got
            if job_nonce != game_nonce:
                continue
            if not renderer.vs_ai:
                continue
            if kind == "ok":
                action = data
                try:
                    undo_stack.append(game.copy_state())
                    if action == PASS_ACTION:
                        game.pass_turn()
                    else:
                        _placed, cap = game.play(action)
                        play_move_feedback(sounds, cap)
                except (GameOver, IllegalMoveError, RuntimeError):
                    if undo_stack:
                        undo_stack.pop()
                    pass
            # kind == "err": ignore

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                ai_worker.cancel_current()
                running = False

            elif event.type == pygame.MOUSEMOTION:
                renderer.handle_mouse_motion(event.pos)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                result = renderer.handle_click(event.pos)
                if result == "pass":
                    try:
                        undo_stack.append(game.copy_state())
                        game.pass_turn()
                    except GameOver:
                        if undo_stack:
                            undo_stack.pop()
                        pass
                elif result == "toggle_ai":
                    renderer.vs_ai = not renderer.vs_ai
                    if not renderer.vs_ai:
                        game_nonce += 1  # drop in-flight AI result
                        ai_worker.cancel_current()
                elif result == "toggle_positional":
                    renderer.show_positional_judgment = not renderer.show_positional_judgment
                elif result == "new_game_prompt":
                    renderer.confirm_new_game = True
                    renderer.sync_new_game_size_default()
                elif result == "new_game_confirm":
                    sz = renderer.new_game_board_size
                    vs_ai = renderer.vs_ai
                    pj = renderer.show_positional_judgment
                    renderer.confirm_new_game = False
                    game_nonce += 1
                    ai_worker.cancel_current()
                    game, renderer = new_game(sz)
                    renderer.vs_ai = vs_ai
                    renderer.show_positional_judgment = pj
                    undo_stack.clear()
                    error_msg = ""
                    error_timer = 0
                elif result == "new_game_cancel":
                    renderer.confirm_new_game = False
                elif result == "undo":
                    _can_undo = bool(undo_stack) and (
                        not renderer.vs_ai
                        or not ai_worker.busy()
                        or game.current_player == WHITE
                    )
                    if _can_undo:
                        game_nonce += 1
                        ai_worker.cancel_current()
                        if renderer.vs_ai:
                            if game.current_player == WHITE:
                                # You just moved / passed; AI not applied yet — one ply only
                                prev = undo_stack.pop()
                            elif len(undo_stack) >= 2:
                                undo_stack.pop()
                                prev = undo_stack.pop()
                            else:
                                prev = undo_stack.pop()
                        else:
                            prev = undo_stack.pop()
                        game.restore_snapshot(prev)
                        error_msg = ""
                        error_timer = 0
                elif isinstance(result, tuple) and result[0] == "move":
                    vid = result[1]
                    try:
                        undo_stack.append(game.copy_state())
                        _placed, cap = game.play(vid)
                        play_move_feedback(sounds, cap)
                        error_msg = ""
                        error_timer = 0
                    except IllegalMoveError as e:
                        if undo_stack:
                            undo_stack.pop()
                        error_msg = str(e)
                        error_timer = 2500  # ~2.5s

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    # P = pass; vs-AI: not on White's turn / while AI busy
                    if renderer.vs_ai and (
                        game.current_player == WHITE or ai_worker.busy()
                    ):
                        pass
                    else:
                        try:
                            undo_stack.append(game.copy_state())
                            game.pass_turn()
                        except GameOver:
                            if undo_stack:
                                undo_stack.pop()
                            pass
                elif event.key == pygame.K_n:
                    if not renderer.confirm_new_game:
                        renderer.confirm_new_game = True
                        renderer.sync_new_game_size_default()
                elif event.key == pygame.K_ESCAPE:
                    if renderer.confirm_new_game:
                        renderer.confirm_new_game = False
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if renderer.confirm_new_game:
                        sz = renderer.new_game_board_size
                        vs_ai = renderer.vs_ai
                        pj = renderer.show_positional_judgment
                        renderer.confirm_new_game = False
                        game_nonce += 1
                        ai_worker.cancel_current()
                        game, renderer = new_game(sz)
                        renderer.vs_ai = vs_ai
                        renderer.show_positional_judgment = pj
                        undo_stack.clear()
                        error_msg = ""
                        error_timer = 0
        # vs-AI: start MCTS for White when idle
        if (
            renderer.vs_ai
            and not game.over
            and not renderer.confirm_new_game
            and game.current_player == WHITE
            and not ai_worker.busy()
        ):
            ai_worker.start(game.copy_state(), game_nonce)
        # not "thinking" when vs-AI off (thread may still finish in background)
        # Only block input as "thinking" when it is actually White's turn; after Undo to
        # Black the old thread may still run briefly — ignore it for UI (result is dropped).
        renderer.ai_thinking = (
            ai_worker.busy()
            and renderer.vs_ai
            and game.current_player == WHITE
        )
        # vs AI on White's turn: allow undo even while AI is thinking (retract Black only)
        renderer.undo_enabled = bool(undo_stack) and (
            not renderer.vs_ai
            or not ai_worker.busy()
            or game.current_player == WHITE
        )
        renderer.sync_cursor(pygame.mouse.get_pos())
        renderer.draw()

        # transient illegal-move hint
        if error_msg and error_timer > 0:
            font = pygame.font.SysFont("Arial", 18)
            alpha = min(255, error_timer // 5)
            surf = font.render(f"⚠ {error_msg}", True, (255, 100, 80))
            surf.set_alpha(alpha)
            W, _ = screen.get_size()
            panel_x = renderer.board_area_w
            x = panel_x + (renderer.panel_w - surf.get_width()) // 2
            screen.blit(surf, (x, WINDOW_H - 60))
            pygame.display.update(pygame.Rect(panel_x, WINDOW_H - 80, renderer.panel_w, 60))

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
