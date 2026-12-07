#!/usr/bin/env python3
"""Real-browser check that the app's first minute works from the keyboard, with less motion and
without relying on colour.

It starts ``creature-lab app`` on an empty robot cache and drives it in headless Chromium:

1. **Keyboard only.** Tab to *Try the sample test* and press Enter; every stop on the way must
   show a focus ring. On the replay that opens: the Play button with Space, the K and arrow-key
   shortcuts, the position slider, the first-difference pin when two runs are shown, and the
   regression panel's rule and save button, all reached with Tab.
2. **Less motion.** With the system asking for reduced motion, a replay opens paused and nothing
   on the page keeps animating.
3. **Without colour.** Every outcome label has words; the second run's line is dashed, a get-up
   mark dotted, and a fall-and-got-up dot half filled, so none of them is told apart by colour
   alone.

Usage
-----
    uv sync --inexact --extra app --extra browser && uv run playwright install chromium   # once
    uv run python scripts/app_access_smoke.py --shots access-shots

Like ``demo_smoke.py`` it is not part of the default ``pytest`` suite (no browser there). The
sample needs no download: its robot ships in the package.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from _process_utils import free_port, taskkill_tree, wait_for_port

#: How a focused control shows its focus: an outline or a ring drawn with a shadow.
_FOCUS = """el => {
  const s = getComputedStyle(el);
  const ring = (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0)
    || (s.boxShadow && s.boxShadow !== 'none');
  const name = (el.getAttribute('aria-label') || el.innerText || el.value || el.tagName).trim();
  return {tag: el.tagName, name: name.slice(0, 50), ring: !!ring,
          interactive: el.matches('a[href], button, input, select, textarea, [tabindex]')};
}"""


class Check:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def that(self, ok: bool, what: str) -> bool:
        print(f"  {'ok ' if ok else 'FAILED'} {what}", flush=True)
        if not ok:
            self.failures.append(what)
        return ok


def tab_to(page, check: Check, matches: str, *, limit: int = 160) -> bool:
    """Press Tab until the focused element satisfies ``matches`` (a JS predicate on it), checking
    that every interactive stop on the way shows its focus."""
    unringed: set[str] = set()
    for _ in range(limit):
        page.keyboard.press("Tab")
        focused = page.evaluate_handle("document.activeElement")
        info = focused.evaluate(_FOCUS)
        if info["interactive"] and not info["ring"]:
            unringed.add(f"{info['tag'].lower()} {info['name']!r}")
        if focused.evaluate(matches):
            for name in sorted(unringed):
                check.that(False, f"focus is visible on {name}")
            return True
    for name in sorted(unringed):
        check.that(False, f"focus is visible on {name}")
    return False


def clock(page) -> float:
    text = page.locator('[data-testid="clock"]').inner_text()
    return float(re.match(r"\s*([\d.]+)", text).group(1))


def play_label(page) -> str:
    return page.locator(".timeline .play").get_attribute("aria-label") or ""


def _becomes(page, label: str, within_s: float = 1.0) -> bool:
    """Whether the Play button reads ``label`` within ``within_s`` seconds."""
    for _ in range(int(within_s * 10)):
        page.wait_for_timeout(100)
        if play_label(page) == label:
            return True
    return False


def _pause(page) -> None:
    """Pause the replay (set-up for a check, so with the mouse)."""
    if play_label(page) == "Pause":
        page.locator(".timeline .play").click()
        _becomes(page, "Play")
    page.evaluate("document.activeElement && document.activeElement.blur()")


def keyboard_case(page, check: Check, url: str) -> None:
    print("keyboard only", flush=True)
    page.goto(url)
    page.locator("button", has_text="Try the sample test").wait_for(timeout=60_000)
    found = tab_to(page, check, "el => (el.innerText || '').includes('Try the sample test')")
    if not check.that(found, "Tab reaches 'Try the sample test'"):
        return
    page.keyboard.press("Enter")
    page.locator('[data-testid="test-result"]').wait_for(timeout=180_000)
    page.locator('[data-testid="clock"]').wait_for(timeout=60_000)
    # The replay starts playing once its frames are in; only then is pausing it for good.
    check.that(_becomes(page, "Pause", within_s=20), "Enter runs the sample and plays its replay")

    # The position slider: Home takes the replay back to its start, the arrows step it.
    page.evaluate("document.activeElement && document.activeElement.blur()")
    _pause(page)
    if check.that(
        tab_to(page, check, "el => el.getAttribute('aria-label') === 'Playback position'"),
        "Tab reaches the position slider",
    ):
        page.keyboard.press("Home")
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(200)
        check.that(
            0 < float(page.evaluate("document.activeElement.value")) < 0.5,
            "Home and the arrow keys move the position slider",
        )

    # The Play button, with Space, from the start of the replay (so it cannot reach the end).
    if check.that(
        tab_to(page, check, "el => el.matches('.timeline .play')"),
        "Tab reaches the Play button",
    ):
        page.keyboard.press("Space")
        check.that(_becomes(page, "Pause"), "Space on the Play button plays")
        page.keyboard.press("Space")
        check.that(_becomes(page, "Play"), "Space again pauses")

    # The shortcuts, with nothing focused.
    page.evaluate("document.activeElement && document.activeElement.blur()")
    page.keyboard.press("k")
    check.that(_becomes(page, "Pause"), "K plays the replay")
    page.keyboard.press("k")
    check.that(_becomes(page, "Play"), "K again pauses it")
    start = clock(page)
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(300)
    check.that(abs(clock(page) - start - 1) < 0.05, "the right arrow moves the replay a second")

    # The sample's two runs side by side (the test's reference is the replay's twin), then the
    # first-difference pin on the shared timeline.
    page.evaluate("window.scrollTo(0, 0); document.activeElement && document.activeElement.blur()")
    both = page.get_by_role("button", name="See both side by side")
    try:  # the twin is fetched after the replay: its panel can come a moment later
        both.wait_for(timeout=15_000)
    except Exception:
        pass
    if both.count():
        if check.that(
            tab_to(page, check, "el => (el.innerText || '').trim() === 'See both side by side'"),
            "Tab reaches 'See both side by side'",
        ):
            page.keyboard.press("Enter")
            page.wait_for_timeout(1500)
    page.evaluate("document.activeElement && document.activeElement.blur()")
    _pause(page)
    pin = page.get_by_text("The runs part at")
    try:  # the second run's frames arrive after the button is pressed
        pin.wait_for(timeout=15_000)
    except Exception:
        pass
    page.wait_for_load_state("networkidle")
    _pause(page)  # side by side starts both runs again, from just before the shove
    if check.that(pin.count() > 0, "the two runs show their pin"):
        if check.that(
            tab_to(page, check, "el => !!el.closest('.legend') && el.tagName === 'BUTTON'"),
            "Tab reaches the first-difference pin",
        ):
            pinned = float(
                re.match(r"([\d.]+)", page.evaluate("document.activeElement.innerText")).group(1)
            )
            page.keyboard.press("Enter")
            page.wait_for_timeout(300)
            check.that(abs(clock(page) - pinned) < 0.1, "Enter on the pin moves the replay there")

    # The regression panel.
    page.evaluate("window.scrollTo(0, 0); document.activeElement && document.activeElement.blur()")
    check.that(
        tab_to(page, check, "el => el.getAttribute('aria-label') === 'Rule for passing'"),
        "Tab reaches the regression panel's rule",
    )
    check.that(
        tab_to(
            page, check, "el => (el.innerText || '').trim() === 'Save as regression test'", limit=8
        ),
        "Tab reaches 'Save as regression test'",
    )


def reduced_motion_case(page, check: Check, url: str) -> None:
    print("less motion", flush=True)
    page.goto(url)
    sample = page.locator("button", has_text="Try the sample test")
    sample.wait_for(timeout=60_000)
    sample.click()  # quick now: the first case prepared it
    page.locator('[data-testid="clock"]').wait_for(timeout=120_000)
    # The robot's page may open one run before the sample's replaces it, and loading a replay moves
    # its clock to just before the shove: wait until nothing more is loading, then it must stay put.
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(1000)
    last = clock(page)
    page.wait_for_timeout(2000)
    now = clock(page)
    check.that(play_label(page) == "Play", "the replay opens paused")
    check.that(now == last, f"the replay does not move until asked ({last} s, then {now} s)")
    running = page.evaluate(
        "document.getAnimations().filter(a => a.playState === 'running').length"
    )
    check.that(running == 0, f"nothing keeps animating ({running} animations running)")


def colour_case(page, check: Check) -> None:
    print("without colour", flush=True)
    chips = page.locator(".chip, .hud.tr").all_inner_texts()
    check.that(bool(chips) and all(t.strip() for t in chips), "every outcome label has words")
    styles = page.evaluate(
        """() => {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      const second = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
      second.setAttribute('class', 'tilt b');
      const up = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      up.setAttribute('class', 'up-line');
      svg.append(second, up);
      const dot = document.createElement('span');
      dot.className = 'dot got';
      document.body.append(svg, dot);
      const out = {
        second: getComputedStyle(second).strokeDasharray,
        up: getComputedStyle(up).strokeDasharray,
        got: getComputedStyle(dot).backgroundImage,
      };
      svg.remove(); dot.remove();
      return out;
    }"""
    )
    check.that(styles["second"] not in ("", "none"), "the second run's line is dashed")
    check.that(styles["up"] not in ("", "none"), "the back-on-its-feet mark is dotted")
    check.that("gradient" in styles["got"], "a fell-and-got-up dot is half filled")


def _executable() -> str:
    folder = Path(sys.executable).parent
    for name in ("creature-lab.exe", "creature-lab"):
        if (folder / name).is_file():
            return str(folder / name)
    return shutil.which("creature-lab") or "creature-lab"


def _stop(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        taskkill_tree(proc.pid)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, default=Path("access-shots"))
    parser.add_argument("--headed", action="store_true")
    options = parser.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: uv sync --inexact --extra browser", file=sys.stderr)
        return 2
    options.shots.mkdir(parents=True, exist_ok=True)

    home = Path(tempfile.mkdtemp(prefix="creature-lab-access-"))
    env = {**os.environ, "CREATURE_LAB_ROBOTS_DIR": str(home / "cache")}
    port = free_port()
    command = [_executable(), "app", "--port", str(port), "--no-open-browser"]
    command += ["--checkups", str(home / "checkups")]
    log_path = options.shots / "app.log"  # the server's own output, kept for a failure
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=sys.platform != "win32",
    )
    url = f"http://127.0.0.1:{port}/"
    check = Check()
    try:
        if not wait_for_port(port, open_state=True, timeout=60):
            print("the app did not open its port within 60 seconds", file=sys.stderr)
            return 1
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(url + "api/health", timeout=2)  # noqa: S310 (loopback)
                break
            except OSError:
                time.sleep(0.5)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=not options.headed)
            page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()
            keyboard_case(page, check, url)
            page.screenshot(path=str(options.shots / "keyboard.png"))
            colour_case(page, check)
            calm = browser.new_context(
                viewport={"width": 1280, "height": 900}, reduced_motion="reduce"
            ).new_page()
            reduced_motion_case(calm, check, url)
            calm.screenshot(path=str(options.shots / "reduced-motion.png"))
            browser.close()
    finally:
        died = proc.poll()
        _stop(proc)
        log.close()
        shutil.rmtree(home, ignore_errors=True)
    for line in check.failures:
        print(f"  - {line}", file=sys.stderr)
    if check.failures or died is not None:
        if died is not None:
            print(f"the app exited during the checks (code {died})", file=sys.stderr)
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("the app's last lines:", *tail, sep="\n  ", file=sys.stderr)
    return 1 if check.failures or died is not None else 0


if __name__ == "__main__":
    sys.exit(main())
