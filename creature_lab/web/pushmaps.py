"""Push-recovery maps for the app: find them on disk, or search for one in a background thread.

A search takes a couple of minutes and can simply be run again, so it is not one of the durable
jobs in ``jobs.py``: if the server stops, nothing is left half done. Results are the same files
``creature-lab robots weakest`` writes (``outputs/weakest/*/push_map.json``), so a map made in the
terminal shows in the app and the other way round. One search runs at a time.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path

from creature_lab.io_utils import atomic_write_text


class PushMaps:
    def __init__(self, root: Path, search: Callable | None = None) -> None:
        self._root = Path(root)
        self._search = search
        self._lock = threading.Lock()
        #: (robot, policy) -> {"state", "progress", "message"} while searching or after failing.
        self._running: dict[tuple[str, str], dict] = {}

    def _saved(self, robot: str, policy: str) -> tuple[dict, Path] | None:
        found = sorted(
            self._root.glob("*/push_map.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        for path in found:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if data.get("robot") == robot and data.get("policy") == policy:
                return data, path.parent
        return None

    def status(self, robot: str, policy: str) -> dict:
        """``none``, ``running``, ``failed`` or ``done`` (with the summary and the chart)."""
        with self._lock:
            running = self._running.get((robot, policy))
            if running is not None:
                return dict(running)
        saved = self._saved(robot, policy)
        if saved is None:
            return {"state": "none"}
        data, folder = saved
        chart = folder / "push_map.svg"
        return {
            "state": "done",
            "summary": data.get("summary", ""),
            "svg": chart.read_text(encoding="utf-8") if chart.is_file() else None,
            "tests": len(list(folder.glob("*.test.json"))),
            "folder": folder.name,
        }

    def start(self, robot: str, policy: str) -> dict:
        """Begin a search unless one is running (for any robot: one at a time)."""
        with self._lock:
            busy = next((k for k, v in self._running.items() if v["state"] == "running"), None)
            if busy is not None:
                if busy == (robot, policy):
                    return dict(self._running[busy])
                return {
                    "state": "busy",
                    "message": f"Another search is running ({busy[0].replace('_', ' ')}).",
                }
            record = {"state": "running", "progress": 0.0, "message": "Starting."}
            self._running[(robot, policy)] = record
        threading.Thread(target=self._work, args=(robot, policy), daemon=True).start()
        return dict(record)

    def _work(self, robot: str, policy: str) -> None:
        from creature_lab.robots.weakest import DIRECTIONS, push_map_svg, save_weakest_tests

        key = (robot, policy)
        done = 0

        def progress(message: str) -> None:
            nonlocal done
            with self._lock:
                self._running[key].update(
                    progress=min(done / len(DIRECTIONS), 0.95), message=message
                )
            done += 1

        try:
            search = self._search
            if search is None:
                from creature_lab.robots.weakest import push_map

                search = partial(push_map, workers=None)
            found = search(robot, policy, progress=progress)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            safe = re.sub(r"[^a-z0-9_-]+", "-", f"{robot}-{policy}".lower())
            folder = self._root / f"{safe}-{stamp}"
            folder.mkdir(parents=True, exist_ok=True)
            # The two tests also join the app's saved tests, to watch and rerun on a checkpoint.
            from creature_lab.web.regression import store_text

            for test in save_weakest_tests(found, folder):
                store_text(test.read_text(encoding="utf-8"))
            atomic_write_text(folder / "push_map.svg", push_map_svg(found))
            atomic_write_text(folder / "push_map.json", json.dumps(found.to_dict(), indent=2))
        except Exception as error:  # a failed search is shown, not raised into the thread
            with self._lock:
                self._running[key] = {"state": "failed", "message": str(error)}
            return
        with self._lock:
            del self._running[key]
