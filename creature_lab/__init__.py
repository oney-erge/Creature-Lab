"""Creature Lab: a minimal, visual, backend-agnostic creature simulation lab."""

# Before anything imports MuJoCo: on Linux with no display, pick a way to draw that cannot abort.
from creature_lab.headless import choose_drawing

choose_drawing()

from creature_lab.schema import (  # noqa: E402
    CreatureSpec,
    EpisodeTrace,
    FrameState,
    TaskSpec,
)

VERSION = "0.9.0"

__all__ = [
    "VERSION",
    "CreatureSpec",
    "EpisodeTrace",
    "FrameState",
    "TaskSpec",
]
