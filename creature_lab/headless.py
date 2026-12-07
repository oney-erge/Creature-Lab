"""How MuJoCo draws on a computer with no display, chosen before MuJoCo is imported.

On Linux with no display, MuJoCo's default way to draw (a GLFW window) does not fail with an
error: it aborts the whole process the first time something is drawn, which no Python code can
catch. The browser app draws a thumbnail for every run, so on a server or a headless VM it would
die on its first page. MuJoCo reads ``MUJOCO_GL`` when it is imported, so the choice is made here,
from ``creature_lab/__init__.py``: OSMesa or EGL when one is installed, and otherwise drawing is
off (pictures are skipped, the rest works). Standard library only: no physics import here.
"""

from __future__ import annotations

import ctypes.util
import os
import sys

#: Libraries that draw without a display, in the order tried.
_BACKENDS = (("osmesa", "OSMesa"), ("egl", "EGL"))


def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def choose_drawing() -> str | None:
    """Set ``MUJOCO_GL`` on Linux with no display, when the person has not, to a library that is
    installed. Returns the choice (or the person's), None when nothing needs choosing or nothing
    can draw."""
    if not sys.platform.startswith("linux"):
        return None
    if os.environ.get("MUJOCO_GL"):
        return os.environ["MUJOCO_GL"]
    if _has_display():
        return None
    for backend, library in _BACKENDS:
        if ctypes.util.find_library(library):
            os.environ["MUJOCO_GL"] = backend
            os.environ.setdefault("PYOPENGL_PLATFORM", backend)
            return backend
    return None


def can_draw() -> bool:
    """False on Linux with no display and no way to draw without one: do not try (MuJoCo would
    abort the process)."""
    if not sys.platform.startswith("linux"):
        return True
    if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "osmesa"):
        return True
    return _has_display()


#: What to say when a picture cannot be drawn here.
CANNOT_DRAW = (
    "this computer has no display and no library to draw without one: install libosmesa6 "
    "(or libegl1), or set MUJOCO_GL"
)
