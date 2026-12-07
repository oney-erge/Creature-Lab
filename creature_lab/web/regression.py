"""Regression tests in the browser app: save one from a replay, open one from a file, rerun it.

The tests live in one folder per user (beside the download cache), so *the most recent test* is
still there after the app restarts. The browser never names a path: it sends a test's contents or
asks for one by its file name, which must be a plain name inside that folder.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.fetch import cache_root
from creature_lab.robots.recipe import RecipeError, RegressionTest, parse_test

_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,120}\.test\.json$")
#: A test is a small file; the browser may not send more than this.
MAX_BYTES = 200_000


def tests_dir() -> Path:
    return cache_root() / "tests"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "test"


def file_name(test: RegressionTest) -> str:
    """The same test is always the same file name, so saving it twice keeps one copy."""
    digest = hashlib.sha256(test.to_json().encode("utf-8")).hexdigest()[:8]
    return f"{_slug(test.name)}-{digest}.test.json"


def store(test: RegressionTest) -> str:
    folder = tests_dir()
    folder.mkdir(parents=True, exist_ok=True)
    name = file_name(test)
    atomic_write_text(folder / name, test.to_json())
    return name


def store_text(text: str | bytes) -> tuple[str, RegressionTest]:
    """Validate a test sent as text and keep it; a bad file raises ``RecipeError`` with words."""
    if len(text) > MAX_BYTES:
        raise RecipeError(f"that file is too big for a test (over {MAX_BYTES // 1000} kB)")
    test = parse_test(text)
    return store(test), test


def path_of(name: str) -> Path:
    """A stored test by file name; anything that is not a plain name in the folder is refused."""
    if not _NAME.match(name):
        raise RecipeError("that is not the name of a saved test")
    path = tests_dir() / name
    if not path.is_file():
        raise RecipeError(f"no saved test named {name}")
    return path


def read(name: str) -> RegressionTest:
    return parse_test(path_of(name).read_text(encoding="utf-8"))


def remove(name: str) -> None:
    """Delete a saved test (the file in the tests folder; nothing else)."""
    path_of(name).unlink()


def card(name: str, test: RegressionTest) -> dict:
    reference = test.reference
    return {
        "file": name,
        "name": test.name,
        "robot": test.robot,
        "rule": test.rule.text(),
        "ruleKind": test.rule.kind,
        "created": test.created,
        "referencePolicy": reference.policy if reference else None,
        "referencePassed": reference.passed if reference else None,
        "view": test.view,
    }


def listing(robot: str | None = None) -> list[dict]:
    """Saved tests, newest first (for ``robot`` only, when given)."""
    folder = tests_dir()
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.glob("*.test.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            test = parse_test(path.read_text(encoding="utf-8"))
        except (RecipeError, OSError, json.JSONDecodeError):
            continue
        if robot is None or test.robot == robot:
            found.append(card(path.name, test))
    return found
