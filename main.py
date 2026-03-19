"""
六边形围棋变种 - 单机版入口
"""

import queue
import sys
import threading
import pygame
from src.audio_assets import GameSounds, load_game_sounds, play_move_feedback
from src.board import WHITE
from src.game import Game, GameOver
from src.mcts_ai import PASS_ACTION, choose_move_mcts
from src.renderer import Renderer
from src.rules import IllegalMoveError

WINDOW_W = 1100
WINDOW_H = 800
FPS = 60
BOARD_SIZE = 14


def new_game() -> tuple[Game, Renderer, pygame.Surface]:
    game = Game(size=BOARD_SIZE)
    screen = pygame.display.get_surface()
    renderer = Renderer(screen, game)
    return game, renderer


class AiWorker:
    """后台线程跑 MCTS，避免主循环卡死；用 job_nonce 丢弃新开局后的过期结果。"""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, snapshot: Game, job_nonce: int) -> None:
        if self.busy():
            return

        def run() -> None:
            try:
                action = choose_move_mcts(snapshot, iterations=100)
                self._q.put((job_nonce, "ok", action))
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
    pygame.display.set_caption("六边形围棋变种")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    clock = pygame.time.Clock()
    sounds: GameSounds = load_game_sounds()

    game, renderer = new_game()
    # 悔棋：每步前的局面快照（含 pass / 双方落子）
    undo_stack: list[Game] = []
    # 错误提示信息（短暂显示）
    error_msg: str = ""
    error_timer: int = 0
    game_nonce: int = 0
    ai_worker = AiWorker()

    running = True
    while running:
        dt = clock.tick(FPS)
        if error_timer > 0:
            error_timer -= dt

        # 先处理已算完的 AI 着法（再处理输入，避免同一帧竞态）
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
            # kind == "err": 静默忽略

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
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
                        game_nonce += 1  # 取消尚未返回的 AI 着法
                elif result == "new_game":
                    game_nonce += 1
                    game, renderer = new_game()
                    undo_stack.clear()
                    error_msg = ""
                    error_timer = 0
                elif result == "undo":
                    if undo_stack and not ai_worker.busy():
                        game_nonce += 1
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
                        error_timer = 2500  # 显示 2.5 秒

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    # P 键 pass（人机模式下不可替白方 pass）
                    if renderer.vs_ai and game.current_player == WHITE:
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
                    # N 键新游戏
                    game_nonce += 1
                    game, renderer = new_game()
                    undo_stack.clear()
                    error_msg = ""
                    error_timer = 0
        # 人机：白方 MCTS 在后台跑，主循环继续刷新画面
        if (
            renderer.vs_ai
            and not game.over
            and game.current_player == WHITE
            and not ai_worker.busy()
        ):
            ai_worker.start(game.copy_state(), game_nonce)
        renderer.ai_thinking = ai_worker.busy()
        renderer.undo_enabled = bool(undo_stack) and not ai_worker.busy()
        renderer.sync_cursor(pygame.mouse.get_pos())
        renderer.draw()

        # 显示错误提示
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
