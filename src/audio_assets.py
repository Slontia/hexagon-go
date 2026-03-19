"""
Place / capture sounds loaded from project sound/ directory; missing files are skipped.
See PLACE_CANDIDATES / CAPTURE_CANDIDATES for filenames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pygame

# hexagon_go/sound/
SOUND_DIR = Path(__file__).resolve().parent.parent / "sound"

# Default repo files: place.mp3, eat.mp3; other common names as fallbacks
PLACE_CANDIDATES = (
    "place.mp3",
    "place.wav",
    "place.ogg",
    "move.mp3",
    "move.wav",
    "move.ogg",
)
CAPTURE_CANDIDATES = (
    "eat.mp3",
    "capture.mp3",
    "capture.wav",
    "capture.ogg",
    "eat.wav",
    "eat.ogg",
)


@dataclass
class GameSounds:
    place: Optional[pygame.mixer.Sound]
    capture: Optional[pygame.mixer.Sound]


def _try_load_sound(filename: str) -> Optional[pygame.mixer.Sound]:
    path = SOUND_DIR / filename
    if not path.is_file():
        return None
    try:
        return pygame.mixer.Sound(str(path))
    except pygame.error:
        return None


def load_first_existing(candidates: tuple[str, ...]) -> Optional[pygame.mixer.Sound]:
    for name in candidates:
        s = _try_load_sound(name)
        if s is not None:
            return s
    return None


def load_game_sounds() -> GameSounds:
    """Call after pygame.init(); initializes pygame.mixer."""
    try:
        pygame.mixer.init()
    except pygame.error:
        return GameSounds(place=None, capture=None)
    return GameSounds(
        place=load_first_existing(PLACE_CANDIDATES),
        capture=load_first_existing(CAPTURE_CANDIDATES),
    )


def play_move_feedback(sounds: GameSounds, captured_opponent: int) -> None:
    """Play place sound; if opponent stones were captured, play capture sound too."""
    if sounds.place is not None:
        sounds.place.play()
    if captured_opponent > 0 and sounds.capture is not None:
        sounds.capture.play()
