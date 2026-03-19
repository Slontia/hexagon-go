"""
六边形围棋变种 - 单机版入口
"""

import sys
import pygame
from src.game import Game, GameOver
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


def main():
    pygame.init()
    pygame.display.set_caption("六边形围棋变种")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    clock = pygame.time.Clock()

    game, renderer = new_game()
    # 错误提示信息（短暂显示）
    error_msg: str = ""
    error_timer: int = 0

    running = True
    while running:
        dt = clock.tick(FPS)
        if error_timer > 0:
            error_timer -= dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEMOTION:
                renderer.handle_mouse_motion(event.pos)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                result = renderer.handle_click(event.pos)
                if result == "pass":
                    try:
                        game.pass_turn()
                    except GameOver:
                        pass
                elif result == "new_game":
                    game, renderer = new_game()
                    error_msg = ""
                    error_timer = 0
                elif isinstance(result, tuple) and result[0] == "move":
                    vid = result[1]
                    try:
                        game.play(vid)
                        error_msg = ""
                        error_timer = 0
                    except IllegalMoveError as e:
                        error_msg = str(e)
                        error_timer = 2500  # 显示 2.5 秒

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    # P 键 pass
                    try:
                        game.pass_turn()
                    except GameOver:
                        pass
                elif event.key == pygame.K_n:
                    # N 键新游戏
                    game, renderer = new_game()
                    error_msg = ""
                    error_timer = 0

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
