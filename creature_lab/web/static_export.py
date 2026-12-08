"""Write the app and a recorded check-up as plain files, so a web site can host it without Python.

The exporter calls the app's own endpoints in-process and saves each answer, so the files hold
exactly what the live app would send. The front end reads them in "static mode" (see
``web-ui/src/api.ts``): the same page, with a banner, and without the buttons that need a server
(download, check-up, what-if, design, add a robot).

    creature-lab app --export-static demo/ --robot unitree_g1 --robot unitree_h1

Only robots with saved check-ups are exported, and a robot whose files are non-commercial
(Microduck's meshes are CC BY-NC-SA) only with ``include_non_commercial=True``. The license
texts of the exported robots' files go with them, in ``LICENSES.txt`` (linked from the page).
"""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from creature_lab.web.server import STATIC_DIR, create_app

#: Set in the exported ``index.html``; the front end checks it before every request.
STATIC_FLAG = "<script>window.CREATURE_LAB_STATIC = true;</script>"


class ExportError(RuntimeError):
    """Nothing to export, or the app could not answer for a robot it listed."""


class _Local:
    """Asks a FastAPI app for a path without a server or an HTTP client library."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._loop = asyncio.new_event_loop()

    def close(self) -> None:
        self._loop.close()

    def get(self, path: str) -> tuple[int, bytes]:
        return self._loop.run_until_complete(self._get(path))

    async def _get(self, path: str) -> tuple[int, bytes]:
        status, body = 0, bytearray()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"localhost")],
            "client": ("127.0.0.1", 1),
            "server": ("localhost", 80),
        }

        async def receive() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                body.extend(message.get("body", b""))

        await self._app(scope, receive, send)
        return status, bytes(body)


def _check_destination(out: Path) -> None:
    """Only an empty folder, a new one, or the exporter's own earlier output may be written to.

    The exporter replaces its own ``data/`` and ``assets/`` on a repeat run, so it must never be
    pointed at a folder that holds anything else.
    """
    if out.exists() and not out.is_dir():
        raise ExportError(f"{out} is a file, not a folder")
    if out.is_dir() and any(out.iterdir()) and not (out / "data" / "robots.json").is_file():
        raise ExportError(
            f"{out} is not empty and does not hold an earlier export; use a new or empty folder"
        )


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def export_static(
    checkups: Path,
    out: Path,
    *,
    robots: list[str] | None = None,
    include_non_commercial: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Export the newest check-up of each chosen robot, and the app, into ``out``.

    Returns a summary: the robots written, the number of files and their total size.
    """
    say = progress or (lambda message: None)
    out = Path(out)
    _check_destination(out)
    app = create_app(Path(checkups), static_dir=STATIC_DIR)
    local = _Local(app)
    try:
        return _export(local, out, robots, include_non_commercial, say)
    finally:
        local.close()


def _export(
    local: _Local,
    out: Path,
    wanted: list[str] | None,
    include_non_commercial: bool,
    say: Callable[[str], None],
) -> dict:
    def fetch(path: str) -> bytes:
        status, body = local.get(path)
        if status != 200:
            raise ExportError(f"{path} answered {status}")
        return body

    listing = json.loads(fetch("/api/robots"))
    chosen = [
        r
        for r in listing["robots"]
        if r["hasResults"]
        and (wanted is None or r["key"] in wanted)
        and (include_non_commercial or not r["nonCommercial"])
    ]
    if not chosen:
        raise ExportError(
            "no robot to export: run a check-up first (robots checkup ROBOT) and, for a "
            "non-commercial robot such as Microduck, pass include_non_commercial"
        )
    skipped = [r["key"] for r in listing["robots"] if r["hasResults"] and r not in chosen]

    data = out / "data"
    if data.exists():
        shutil.rmtree(data)  # only ever the exporter's own folder inside ``out``
    all_runs: dict[str, list[dict]] = {}
    for robot in chosen:
        key = robot["key"]
        say(f"{key}: meshes and runs")
        scene = json.loads(fetch(f"/api/robots/{key}/scene"))
        _write(data / "robots" / key / "scene.json", json.dumps(scene))
        for mesh in scene["meshes"]:
            _write(
                data / "robots" / key / "mesh" / f"{mesh['id']}.bin",
                fetch(f"/api/robots/{key}/mesh/{mesh['id']}"),
            )
        for policy in robot.get("policies", []):
            found = json.loads(fetch(f"/api/robots/{key}/weakest/{policy['key']}"))
            if found.get("state") == "done":
                _write(data / "robots" / key / f"weakest-{policy['key']}.json", json.dumps(found))
        runs = json.loads(fetch(f"/api/robots/{key}/runs"))
        all_runs[key] = runs["runs"]
        _write(data / "robots" / key / "runs.json", json.dumps(runs))
        for run in runs["runs"]:
            run_id = run["id"]
            detail = json.loads(fetch(f"/api/runs/{run_id}"))
            detail["whatIfs"] = []  # a recorded demo cannot run a new "what if"
            detail.pop("shoveRange", None)  # nor your own shove
            _write(data / "runs" / run_id / "detail.json", json.dumps(detail))
            _write(data / "runs" / run_id / "poses.bin", fetch(f"/api/runs/{run_id}/poses"))
            _write(data / "runs" / run_id / "overlay.bin", fetch(f"/api/runs/{run_id}/overlay"))
            _picture(
                local, f"/api/runs/{run_id}/thumbnail", data / "runs" / run_id / "thumbnail.jpg"
            )
        _picture(local, f"/api/robots/{key}/thumbnail", data / "robots" / key / "thumbnail.jpg")
        _followed_runs(local, key, data)
        # What the page needs to list the robot: ready on any machine, nothing local.
        robot["installed"] = True
        robot["introClip"] = None
        robot["preview"] = None  # every robot in a recorded demo is "installed"
        robot["custom"] = False
        robot["folder"] = None
        if robot.get("checkup"):
            robot["checkup"]["folder"] = ""
    _write(data / "robots.json", json.dumps({"robots": chosen, "missingPackages": []}))
    featured = featured_case(chosen, all_runs)
    if featured is not None:
        _write(data / "featured.json", json.dumps(featured))
    _write(out / "LICENSES.txt", _licenses(chosen))

    say("the app")
    _copy_app(out)
    files = [p for p in out.rglob("*") if p.is_file()]
    return {
        "robots": [r["key"] for r in chosen],
        "skipped": skipped,
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
    }


def _count_text(up: int, total: int) -> str:
    return f"{up} of {total}"


def featured_case(robots: list[dict], runs_by_robot: dict[str, list[dict]]) -> dict | None:
    """The case the exported demo opens on: the weakest shove that one policy falls to and another
    walks through, as a pair of recorded runs, with the numbers in plain words.

    None when no robot has such a pair (the page then opens as it always did).
    """
    for robot in sorted(robots, key=lambda r: (r["key"] != "unitree_g1_29dof", r["key"])):
        cards = {c["id"]: c for c in runs_by_robot.get(robot["key"], [])}
        disputed = []
        for card in cards.values():
            if card["kind"] != "shove" or card["outcome"] == "walked" or not card["pushN"]:
                continue
            ok = next(
                (
                    cards[i]
                    for i in card.get("pairs") or ([card["pair"]] if card.get("pair") else [])
                    if i in cards and cards[i]["outcome"] == "walked"
                ),
                None,
            )
            if ok is not None:
                disputed.append((card["pushN"], card["id"], card, ok))
        if not disputed:
            continue
        force, _, fell, walked = min(disputed, key=lambda d: (d[0], d[1]))
        policies = {p["policy"]: p for p in (robot.get("checkup") or {}).get("policies", [])}
        rows = {key: {r["force"]: r for r in policy["shoves"]} for key, policy in policies.items()}
        evidence = []
        for card in (walked, fell):
            row = rows.get(card["policy"], {}).get(force)
            if row:
                evidence.append(
                    f"At {force:g} N, {_count_text(row['stayedUp'], row['total'])} shoves leave "
                    f"the {card['policyTitle'].lower()} on its feet."
                )
        # From this strength up, every tested shove: how many each policy stayed up through.
        totals = {}
        for key, ladder in rows.items():
            strong = [r for f, r in ladder.items() if f >= force]
            if len(strong) >= 2:
                totals[key] = (sum(r["stayedUp"] for r in strong), sum(r["total"] for r in strong))
        if fell["policy"] in totals and walked["policy"] in totals:
            a, b = totals[walked["policy"]], totals[fell["policy"]]
            evidence.append(
                f"From {force:g} N up: {_count_text(*a)} shoves stayed up with the "
                f"{walked['policyTitle'].lower()}, {_count_text(*b)} with the "
                f"{fell['policyTitle'].lower()}."
            )
        return {
            "robot": robot["key"],
            "robotTitle": robot["title"],
            "run": fell["id"],
            "pair": walked["id"],
            "force": force,
            "headline": (
                f"The same {force:g} N shove: the {fell['policyTitle'].lower()} falls, "
                f"the {walked['policyTitle'].lower()} keeps walking."
            ),
            "evidence": evidence,
            "fellPolicy": fell["policyTitle"],
            "walkedPolicy": walked["policyTitle"],
        }
    return None


#: License texts of built-in robots whose files have no ``LICENSE.txt`` beside them.
_BUILT_IN_LICENSES = {"unitree_g1": "UNITREE_RL_GYM_LICENSE.txt"}


def _license_text(key: str) -> str | None:
    """The license text of a robot's files: beside them, in its packaged data, or built in."""
    from creature_lab.robots.fetch import robot_dir

    data = Path(__file__).resolve().parents[1] / "robots" / "data"
    candidates = [data / "packs" / key / "LICENSE.txt"]
    try:
        candidates.insert(0, robot_dir(key) / "LICENSE.txt")
    except KeyError:
        pass
    if key in _BUILT_IN_LICENSES:
        candidates.append(data / _BUILT_IN_LICENSES[key])
    found = next((path for path in candidates if path.is_file()), None)
    return found.read_text(encoding="utf-8") if found is not None else None


def _licenses(robots: list[dict]) -> str:
    """One file with the credit, notice and license text of every exported robot's files."""
    title = "Licenses of the robot models, meshes and policies in this demo"
    parts = [
        f"{title}\n{'=' * len(title)}\n\n"
        "The page itself is Creature Lab (Apache-2.0, github.com/oney-erge/Creature-Lab). The\n"
        "robots' files it shows belong to their makers, under these licenses. Every run shown\n"
        "is a simulation. Creature Lab is not affiliated with or endorsed by any of the makers.\n"
    ]
    for robot in robots:
        header = f"{robot['title']} ({robot['key']})"
        parts.append(f"\n\n{header}\n{'-' * len(header)}\n\n")
        parts.append(f"{robot.get('credit') or ''}\n\n{robot.get('licenseNotice') or ''}\n")
        text = _license_text(robot["key"])
        if text is not None:  # else the notice above is all the robot provides
            parts.append(f"\n{text.strip()}\n")
    return "".join(parts)


def _picture(local: _Local, path: str, target: Path) -> None:
    """A thumbnail, when this machine can render one; the page has a drawing for the rest."""
    status, body = local.get(path)
    if status == 200 and body:
        _write(target, body)


def _followed_runs(local: _Local, key: str, data: Path) -> None:
    """Training runs followed with ``robots watch`` for this robot, when there are any: the
    summary the panel reads (names and verdicts, no file paths) and each chart."""
    status, body = local.get(f"/api/robots/{key}/watch")
    if status != 200:
        return
    # Written even when empty: the page asks for it for every robot, and a 404 is noise.
    _write(data / "robots" / key / "watch.json", body)
    for run in json.loads(body)["runs"]:
        status, chart = local.get(f"/api/watch/{run['name']}/history.svg")
        if status == 200:
            _write(data / "watch" / run["name"] / "history.svg", chart)


def _copy_app(out: Path) -> None:
    """The built front end, made to work from any folder and told it is static."""
    assets = out / "assets"
    if assets.exists():
        shutil.rmtree(assets)  # the exporter's own previous copy of the bundle
    shutil.copytree(STATIC_DIR / "assets", assets)
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    page = page.replace('"/assets/', '"./assets/')  # relative, so /demo/ works as well as /
    page = page.replace("</head>", f"    {STATIC_FLAG}\n  </head>", 1)
    _write(out / "index.html", page)
