#!/usr/bin/env python3
"""Real-browser check of an exported demo: the first screen at desktop and phone width, and with
WebGL switched off.

The exported demo is what a visitor meets first (``creature-lab app --export-static``). It opens on
one recorded crash test: a headline sentence, a still of each run and the numbers behind it. This
script serves an exported folder, opens it in headless Chromium three ways and checks that the
sentence, the stills and the numbers are there and readable, that nothing scrolls sideways on a
phone, and that no unexpected error reaches the console. At desktop width it also plays the crash
test from the keyboard alone, and once more with the system asking for reduced motion, where
nothing may move until asked. It saves a screenshot of each.

Usage
-----
    uv run creature-lab app --checkups outputs/checkup --export-static _site \
        --robot unitree_g1_29dof
    uv sync --inexact --extra browser && uv run playwright install chromium    # once
    uv run python scripts/demo_smoke.py _site --shots demo-shots

Like ``browser_smoke.py`` it is not part of the default ``pytest`` suite (no browser there).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
from pathlib import Path

from _process_utils import free_port

#: Console noise from software rendering, not from the page.
_NOISE = (
    "GPU stall",
    "THREE.",
    "KHR_parallel_shader_compile",
    "Software mode",
    "WebGL",
    "webgl",
    "Detected chrome",
    "favicon",
)

#: (name, viewport, extra Chromium arguments, whether the page has WebGL, reduced motion)
CASES = [
    ("desktop", {"width": 1280, "height": 800}, [], True, False),
    ("phone", {"width": 390, "height": 844}, [], True, False),
    (
        "phone-no-webgl",
        {"width": 390, "height": 844},
        ["--disable-3d-apis", "--disable-webgl"],
        False,
        False,
    ),
    ("desktop-reduced-motion", {"width": 1280, "height": 800}, [], True, True),
]


def keyboard(page, name: str) -> list[str]:
    """Tab to *Play the crash test* (every stop showing its focus) and play it with Enter."""
    problems: list[str] = []
    for _ in range(80):
        page.keyboard.press("Tab")
        info = page.evaluate(
            """() => { const e = document.activeElement; const s = getComputedStyle(e);
            return {text: (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 40),
                    ring: (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0)
                          || s.boxShadow !== 'none',
                    control: e.matches('a[href], button, input, select')}; }"""
        )
        if info["control"] and not info["ring"]:
            problems.append(f"{name}: no visible focus on {info['text']!r}")
        if "Play the crash test" in info["text"]:
            page.keyboard.press("Enter")
            page.wait_for_timeout(2000)
            play = page.locator(".timeline .play")
            if not play.count() or play.get_attribute("aria-label") != "Pause":
                problems.append(f"{name}: Enter on 'Play the crash test' did not play it")
            return problems
    return [*problems, f"{name}: Tab never reached 'Play the crash test'"]


def still(page, name: str) -> list[str]:
    """With reduced motion: nothing plays or animates until the visitor asks."""
    problems: list[str] = []
    page.wait_for_timeout(2500)
    play = page.locator(".timeline .play")
    if play.count() and play.get_attribute("aria-label") != "Play":
        problems.append(f"{name}: the replay plays by itself")
    running = page.evaluate(
        "document.getAnimations().filter(a => a.playState === 'running').length"
    )
    if running:
        problems.append(f"{name}: {running} animations keep running")
    return problems


def _serve(folder: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    handler.log_message = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    port = free_port()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def check(page, name: str, webgl: bool) -> list[str]:
    """What is wrong with the first screen in this browser, in words (empty when nothing)."""
    problems: list[str] = []
    banner = page.locator('[data-testid="demo-banner"]')
    try:
        banner.wait_for(state="visible", timeout=30_000)
    except Exception:
        return [f"{name}: the demo banner never appeared"]
    headline = banner.locator("h1").inner_text()
    if "the same" not in headline.lower() or " N shove" not in headline:
        problems.append(f"{name}: the headline does not say what the recording shows: {headline!r}")
    evidence = banner.locator(".demo-evidence li").all_inner_texts()
    if len(evidence) < 2 or not any(" of " in line for line in evidence):
        problems.append(f"{name}: the numbers behind the headline are missing: {evidence!r}")
    stills = banner.locator("img")
    page.wait_for_timeout(1500)
    for index in range(stills.count()):
        if not stills.nth(index).evaluate("el => el.complete && el.naturalWidth > 0"):
            problems.append(f"{name}: still {index + 1} did not load")
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    if overflow > 1:
        problems.append(f"{name}: the page scrolls sideways by {overflow}px")
    for button in ("Play the crash test", "Open the measurements"):
        if not banner.get_by_role("button", name=button).is_visible():
            problems.append(f"{name}: the button {button!r} is not visible")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="An exported demo folder (index.html inside).")
    parser.add_argument("--shots", type=Path, default=Path("demo-shots"))
    options = parser.parse_args()
    if not (options.site / "index.html").is_file():
        print(f"{options.site} has no index.html: export the demo first", file=sys.stderr)
        return 2
    options.shots.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    server, port = _serve(options.site)
    failures: list[str] = []
    try:
        with sync_playwright() as playwright:
            for name, viewport, args, webgl, calm in CASES:
                browser = playwright.chromium.launch(args=args)
                context = browser.new_context(
                    viewport=viewport,
                    is_mobile=viewport["width"] < 600,
                    has_touch=viewport["width"] < 600,
                    reduced_motion="reduce" if calm else "no-preference",
                )
                page = context.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda error, sink=errors: sink.append(str(error)))
                page.on(
                    "console",
                    lambda message, sink=errors: (
                        sink.append(message.text)
                        if message.type == "error" and not any(n in message.text for n in _NOISE)
                        else None
                    ),
                )
                page.goto(f"http://127.0.0.1:{port}/index.html")
                problems = check(page, name, webgl)
                if calm:
                    problems += still(page, name)
                page.screenshot(path=str(options.shots / f"{name}.png"))
                if name == "desktop":
                    problems += keyboard(page, name)
                # Without WebGL the browser itself logs that it cannot make a context (filtered as
                # noise above); nothing else may go wrong, and the page must still say its piece.
                problems += [f"{name}: console error: {text}" for text in errors]
                if not webgl and not page.locator('[data-testid="no-webgl"]').count():
                    problems.append(f"{name}: no note says the 3D view cannot be drawn")
                failures += problems
                print(f"{name}: {'ok' if not problems else 'FAILED'}")
                browser.close()
    finally:
        server.shutdown()
    for line in failures:
        print(f"  - {line}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
