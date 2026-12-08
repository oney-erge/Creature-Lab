"""A public page of checked policies: one row per robot and policy, from saved check-ups.

``creature-lab robots scoreboard outputs/checkup --out scoreboard.html`` writes one self-contained
HTML page: how hard a shove each policy takes, its weakest point (when ``robots weakest`` was run),
uneven ground, other stresses, commands followed, real sensors and motors, ready for hardware, and
how it walks. Every number is from a saved run that anyone can reproduce with the command shown.
It is a simulation, and the page says that it does not certify any robot.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

from creature_lab import VERSION
from creature_lab.robots.catalog import robot_info
from creature_lab.robots.checkup import Checkup, read_checkup

#: The groups of a check-up's other tests, by the start of their keys.
GROUPS = (
    ("Uneven ground", ("terrain_",)),
    ("Motors, delays, floors, loads", ("damage_", "grip_", "payload_", "battery_")),
    ("Commands followed", ("command_",)),
    ("Real sensors and motors", ("sensors_", "motors_")),
)

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}
main{max-width:1200px;margin:auto;padding:1.5rem}
h1{margin:0 0 .25rem}a{color:#fdba74}.muted{color:#94a3b8}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:900px}
th,td{padding:.5rem .6rem;border-bottom:1px solid #334155;text-align:left;vertical-align:top}
thead th{color:#94a3b8;font-weight:600}.ok{color:#4ade80}.check{color:#facc15}.risk{color:#f87171}
.maps{display:flex;flex-wrap:wrap;gap:1rem;margin:1rem 0}figure{margin:0;width:min(100%,34rem)}
figure img{width:100%;border-radius:.6rem}
code{background:#1e293b;padding:.1rem .3rem;border-radius:.3rem}
"""


@dataclass
class Row:
    robot: str
    policy: str
    folder: Path
    checkup: Checkup


def _e(value) -> str:
    return html.escape(str(value))


def collect(roots: list[Path]) -> list[Row]:
    """The newest check-up of every robot and policy under ``roots``."""
    newest: dict[tuple[str, str], tuple[float, Row]] = {}
    for root in roots:
        files = [Path(root) / "checkup.json"] if (Path(root) / "checkup.json").is_file() else []
        files += list(Path(root).glob("*/checkup.json")) + list(Path(root).glob("*/*/checkup.json"))
        for file in files:
            try:
                checkup = read_checkup(file.parent)
                robot_info(checkup.robot).policy(checkup.policy)
            except (OSError, ValueError, KeyError):
                continue
            if checkup.disturbances or checkup.techniques:
                continue  # a sandbox check-up is an experiment, not the policy's result
            key = (checkup.robot, checkup.policy)
            stamp = file.stat().st_mtime
            if key not in newest or stamp > newest[key][0]:
                newest[key] = (stamp, Row(checkup.robot, checkup.policy, file.parent, checkup))
    return [row for _, row in sorted(newest.values(), key=lambda item: item[1].robot)]


def _push_maps(root: Path | None) -> dict[tuple[str, str], tuple[str, str | None]]:
    """(robot, policy) -> (summary, chart) from the newest push maps under ``root``."""
    found: dict[tuple[str, str], tuple[str, str | None]] = {}
    if root is None:
        return found
    for path in sorted(Path(root).glob("*/push_map.json"), key=lambda p: p.stat().st_mtime):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            chart = path.parent / "push_map.svg"
            found[(data["robot"], data["policy"])] = (
                data.get("summary", ""),
                chart.read_text(encoding="utf-8") if chart.is_file() else None,
            )
        except (OSError, ValueError, KeyError):
            continue
    return found


def _count(checkup: Checkup, prefixes: tuple[str, ...]) -> str:
    cases = [c for c in checkup.conditions if c.key.startswith(prefixes)]
    if not cases:
        return "-"
    passed = sum(c.passed for c in cases)
    tone = "ok" if passed == len(cases) else "check" if passed >= len(cases) / 2 else "risk"
    return f"<span class='{tone}'>{passed} of {len(cases)}</span>"


def _hardware_cell(folder: Path) -> str:
    from creature_lab.robots.hardware import hardware_check

    try:
        check = hardware_check(folder)
    except (FileNotFoundError, ValueError, KeyError):
        return "-"
    statuses = {item.status for item in check.items}
    if check.missing or not check.items:
        return "-"
    word, tone = (
        ("A risk flagged", "risk")
        if "risk" in statuses
        else ("Worth a look", "check")
        if "check" in statuses
        else ("Nothing stands out", "ok")
    )
    return f"<span class='{tone}'>{word}</span>"


def _gait_cell(folder: Path) -> str:
    from creature_lab.robots.gait import gait_of

    try:
        gait = gait_of(folder)
    except (FileNotFoundError, ValueError, KeyError):
        return "-"
    return "-" if gait.missing else _e(", ".join([gait.pattern, *gait.faults]))


def scoreboard_html(rows: list[Row], push_root: Path | None = None) -> str:
    maps = _push_maps(push_root)
    body_rows, figures, credits = [], [], []
    for row in rows:
        info = robot_info(row.robot)
        policy = info.policy(row.policy)
        checkup = row.checkup
        limit = checkup.never_falls_up_to_n
        shoves = "none" if limit is None else f"up to {limit:g} N"
        weakest = maps.get((row.robot, row.policy))
        weak_text = "-"
        if weakest:  # "101 N from its left", without the moment within the stride
            words = weakest[0].split(" (")[0].removeprefix("Weakest point: ")
            weak_text = _e(re.sub(r" at [0-9.]+ s$", "", words))
        body_rows.append(
            f"<tr><td>{_e(info.title)}<br><span class='muted'>{_e(policy.title)}</span></td>"
            f"<td>{_e(shoves)}</td><td>{weak_text}</td>"
            + "".join(f"<td>{_count(checkup, prefixes)}</td>" for _, prefixes in GROUPS)
            + f"<td>{_hardware_cell(row.folder)}</td><td>{_gait_cell(row.folder)}</td></tr>"
        )
        if weakest and weakest[1]:
            from urllib.parse import quote

            figures.append(
                f"<figure><img alt='{_e(info.title)} {_e(policy.title)} push map' "
                f"src='data:image/svg+xml;charset=utf-8,{quote(weakest[1])}'>"
                f"<figcaption class='muted'>{_e(info.title)}, {_e(policy.title)}</figcaption>"
                "</figure>"
            )
        if info.credit not in credits:
            credits.append(info.credit)
    heads = "".join(f"<th>{_e(name)}</th>" for name, _ in GROUPS)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Creature Lab: walking policies, checked</title><style>{_CSS}</style></head><body>"
        "<main><h1>Walking policies, checked</h1>"
        "<p class='muted'>The same crash tests were run on each policy in simulation (MuJoCo), to "
        "compare policies and see what each cannot do yet. Note that a simulation does not certify "
        "any robot, and a policy trained only on flat ground is expected to fail on uneven ground. "
        f"Creature Lab {_e(VERSION)}.</p>"
        "<div class='wrap'><table><thead><tr><th>Robot and policy</th><th>Side shoves it never "
        f"falls to</th><th>Weakest point</th>{heads}<th>Hardware readiness</th><th>Gait</th>"
        f"</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
        + (f"<h2>Push maps</h2><div class='maps'>{''.join(figures)}</div>" if figures else "")
        + '<h2>Reproduce it</h2><p><code>pip install "creature-lab[app]"</code>, then '
        "<code>creature-lab robots checkup ROBOT</code> and <code>creature-lab robots weakest "
        "ROBOT</code>. <a href='https://github.com/oney-erge/Creature-Lab'>Creature Lab on "
        "GitHub</a> · <a href='./'>The 3D demo</a></p>"
        f"<p class='muted'>{'<br>'.join(_e(c) for c in credits)}<br>Creature Lab is not "
        "affiliated with or endorsed by the robots' makers.</p></main></body></html>"
    )


def write_scoreboard(roots: list[Path], out: Path, push_root: Path | None = None) -> int:
    """Write the page; returns how many policies it lists."""
    rows = collect(roots)
    if not rows:
        raise FileNotFoundError("no check-ups found: give folders that hold checkup.json files")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(scoreboard_html(rows, push_root), encoding="utf-8")
    return len(rows)
