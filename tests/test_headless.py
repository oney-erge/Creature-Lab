"""Drawing on a computer with no display: chosen before MuJoCo is imported, never an abort."""

from __future__ import annotations

import pytest

from creature_lab import headless


@pytest.fixture
def linux(monkeypatch):
    """A Linux box with no display and no drawing library unless a test installs one."""
    monkeypatch.setattr(headless.sys, "platform", "linux")
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "DISPLAY", "WAYLAND_DISPLAY"):
        # Set first, so monkeypatch restores the original state of what choose_drawing() writes.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    installed: set[str] = set()
    monkeypatch.setattr(
        headless.ctypes.util, "find_library", lambda name: name if name in installed else None
    )
    return installed


def test_with_no_display_an_installed_library_is_chosen_osmesa_first(linux, monkeypatch):
    linux.update({"EGL", "OSMesa"})

    assert headless.choose_drawing() == "osmesa"
    assert headless.os.environ["MUJOCO_GL"] == "osmesa"
    assert headless.os.environ["PYOPENGL_PLATFORM"] == "osmesa"
    assert headless.can_draw()


def test_egl_when_it_is_the_only_one(linux):
    linux.add("EGL")

    assert headless.choose_drawing() == "egl" and headless.can_draw()


def test_with_nothing_to_draw_with_drawing_is_off_and_says_how_to_turn_it_on(linux):
    assert headless.choose_drawing() is None
    assert "MUJOCO_GL" not in headless.os.environ
    assert not headless.can_draw()
    assert "libosmesa6" in headless.CANNOT_DRAW


def test_a_display_or_the_persons_own_choice_is_left_alone(linux, monkeypatch):
    linux.add("OSMesa")
    monkeypatch.setenv("DISPLAY", ":0")
    assert headless.choose_drawing() is None and headless.can_draw()

    monkeypatch.delenv("DISPLAY")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    assert headless.choose_drawing() == "egl"
    assert headless.os.environ["MUJOCO_GL"] == "egl"


def test_other_systems_draw_as_they_always_did(monkeypatch):
    monkeypatch.setattr(headless.sys, "platform", "win32")
    monkeypatch.delenv("MUJOCO_GL", raising=False)

    assert headless.choose_drawing() is None and headless.can_draw()
