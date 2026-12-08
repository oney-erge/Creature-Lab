"""Follow a training run: test every exported checkpoint as it appears, and say which to keep.

``watch`` looks in a training run's folder for exported policies (``.onnx`` files), or, in a run
that exports none (legged_gym, unitree_rl_gym, Isaac Lab with rsl_rl), for its training
checkpoints (``model_1500.pt``, read without PyTorch). Each new one is added to the robot as a
checkpoint and run through a short fixed suite on the CPU (a nominal walk,
side shoves across the stride, a weakened motor, a slippery floor) plus the saved regression tests
you point it at. Every checkpoint adds a row to ``history.json``; ``report.md`` and ``history.svg``
show each test across checkpoints, mark where one first got worse, and recommend a checkpoint.

The recommendation is the latest checkpoint that passes everything the baseline policy passes.
When another checkpoint passes more, both are shown with what differs. Training reward is a poor
way to choose, and nothing here reads it.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from creature_lab import VERSION
from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.recipe import RecipeError, RegressionTest, Rule, parse_test

HISTORY_SCHEMA = "creature-lab.watch-history/1"
#: How many side shoves (alternating sides, spread across the stride) the fixed suite makes.
SHOVE_CASES = 3


@dataclass
class SuiteCase:
    name: str
    test: RegressionTest


def build_suite(robot: str, *, weak_joint: str | None, walks: bool) -> list[SuiteCase]:
    """The fixed suite: a nominal walk (when the baseline walks), side shoves at a middle strength
    across the stride, a weakened motor and a slippery floor. Every case is deterministic."""
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.checkup import robot_fingerprint

    info = robot_info(robot)
    levels = info.levels
    fingerprint = robot_fingerprint(robot)
    command = info.walk_command
    cases: list[SuiteCase] = []

    def add(name: str, rule: str, **case) -> None:
        test = RegressionTest(
            name=name,
            robot=robot,
            robot_sha256=fingerprint,
            case={"command": command, **case},
            rule=Rule(kind=rule),  # type: ignore[arg-type]
        )
        cases.append(SuiteCase(name, test))

    if walks:
        add("nominal walk", "walks")
    force = levels.shoves_n[len(levels.shoves_n) // 2]
    for phase in range(SHOVE_CASES):
        add(
            f"{force:g} N shove, point {phase + 1} of the stride",
            "stays_up",
            push_n=force,
            push_side="left" if phase % 2 == 0 else "right",
            push_at_s=4.0 + phase * info.gait_period_s / SHOVE_CASES,
        )
    if weak_joint is not None:
        add("a motor at 30%", "stays_up", weak_joint=weak_joint, weak_strength=0.3)
    grip = levels.grips[len(levels.grips) // 2] if levels.grips else 0.3
    add(f"floor grip at {grip:g}x", "stays_up", grip=grip)
    return cases


def load_user_tests(folder: Path | None, robot: str) -> list[SuiteCase]:
    """Saved regression tests (``*.test.json``) for ``robot`` in ``folder``."""
    cases: list[SuiteCase] = []
    if folder is None or not Path(folder).is_dir():
        return cases
    for path in sorted(Path(folder).glob("*.test.json")):
        try:
            test = parse_test(path.read_text(encoding="utf-8"))
        except (RecipeError, OSError):
            continue
        if test.robot == robot:
            cases.append(SuiteCase(f"saved: {test.name}", test))
    return cases


def find_checkpoints(run: Path) -> list[Path]:
    """The policies in a run folder, oldest first: its exported ``.onnx`` files (up to two folders
    down), or, when it has none, its rsl_rl training checkpoints (``model_<iteration>.pt``, in
    iteration order)."""
    run = Path(run)
    found = {
        path
        for pattern in ("*.onnx", "*/*.onnx", "*/*/*.onnx")
        for path in run.glob(pattern)
        if path.is_file()
    }
    if found:
        return sorted(found, key=lambda path: (path.stat().st_mtime, path.name))
    checkpoints = [
        (int(match.group(1)), path)
        for path in run.glob("model_*.pt")
        if path.is_file() and (match := re.fullmatch(r"model_(\d+)\.pt", path.name))
    ]
    return [path for _, path in sorted(checkpoints)]


def _label(path: Path, taken: set[str]) -> str:
    """A column name for a checkpoint. mjlab's velocity runner exports every save over one file
    name, so a file seen again with new content is named by the newest checkpoint beside it
    (``step_00150``), or numbered when there is none."""
    stem = path.stem
    if stem not in taken:
        return stem
    found = [
        int(match.group(1))
        for item in path.parent.glob("model_*.pt")
        if (match := re.fullmatch(r"model_(\d+)\.pt", item.name))
    ]
    if found:
        label = f"step_{max(found):05d}"
        if label not in taken:
            return label
    number = 2
    while f"{stem}-{number}" in taken:
        number += 1
    return f"{stem}-{number}"


# ---- the history file ---------------------------------------------------------------------------


def read_history(out: Path) -> dict:
    file = Path(out) / "history.json"
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if data.get("schema_id") != HISTORY_SCHEMA:
        data = {"schema_id": HISTORY_SCHEMA, "creature_lab": VERSION, "checkpoints": []}
    data.setdefault("baseline", None)
    return data


def _save_history(out: Path, history: dict) -> None:
    atomic_write_text(Path(out) / "history.json", json.dumps(history, indent=2) + "\n")


# ---- running ------------------------------------------------------------------------------------


def _run_suite(robot: str, policy: str, suite: list[SuiteCase]) -> dict[str, dict]:
    from creature_lab.robots.recipe import _attempt

    results: dict[str, dict] = {}
    for case in suite:
        attempt = _attempt(case.test, policy, None)
        results[case.name] = {
            "passed": attempt.passed,
            "outcome": attempt.measured.outcome,
            "distance_m": attempt.measured.distance_m,
            "why": attempt.why,
        }
    return results


def watch(
    run: Path,
    robot: str,
    out: Path,
    *,
    against: str,
    tests: Path | None = None,
    once: bool = True,
    interval_s: float = 30.0,
    idle_stop_s: float | None = None,
    progress: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    tensorboard: Path | None = None,
) -> dict:
    """Test each checkpoint the run has exported, then (unless ``once``) keep looking.

    Returns the history. A checkpoint already in ``history.json`` (by file hash) is not run again.
    With ``tensorboard``, each checkpoint's pass rate and cases are also written there as
    TensorBoard scalars, at its training iteration (``tensorboard.py``).
    """
    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.checkpoints import add_checkpoint, sha256_of
    from creature_lab.robots.checkup import weak_joint as hardest_joint
    from creature_lab.robots.types import Scenario

    say = progress or (lambda message: None)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = robot_info(robot)
    if against not in {p.key for p in info.policies}:
        raise RecipeError(
            f"{info.title} has no policy {against!r} to compare with: choose one of "
            f"{', '.join(p.key for p in info.policies)}"
        )
    history = read_history(out)

    # The baseline fixes the suite (its walk decides whether "walks" is a test, and which motor
    # is weakened), and is run once.
    if history["baseline"] is None or history["baseline"].get("policy") != against:
        say(f"walking {against} to set the suite")
        nominal = run_scenario(
            Scenario(robot=robot, policy=against, command=info.walk_command, seconds=10.0)
        )
        result = analyze(nominal)
        history["suite"] = {
            "weak_joint": hardest_joint(nominal),
            "walks": result.distance_m >= 0.5 and not result.fell,
        }
        history["baseline"] = {"policy": against, "results": None}
        history["checkpoints"] = []  # another baseline is another suite: start the history over
    config = history["suite"]
    suite = [
        *build_suite(robot, weak_joint=config["weak_joint"], walks=config["walks"]),
        *load_user_tests(tests, robot),
    ]
    history["robot"] = robot
    history["cases"] = [case.name for case in suite]
    if history["baseline"]["results"] is None:
        say(f"the baseline ({against}): {len(suite)} cases")
        history["baseline"]["results"] = _run_suite(robot, against, suite)
        _save_history(out, history)

    writer = None
    if tensorboard is not None:
        from creature_lab.robots.tensorboard import EventWriter

        writer = EventWriter(tensorboard)
    idle_since = time.monotonic()
    while True:
        seen = {row["sha256"] for row in history["checkpoints"]}
        fresh = [path for path in find_checkpoints(run) if sha256_of(path) not in seen]
        for path in fresh:
            digest = sha256_of(path)
            key = f"ckpt_{digest[:8]}"
            label = _label(path, {row["label"] for row in history["checkpoints"]})
            say(f"checkpoint {label}: adding it and running {len(suite)} cases")
            started = time.monotonic()
            add_checkpoint(robot, path, key=key, title=f"Checkpoint {label}", replace=True)
            history["checkpoints"].append(
                {
                    "label": label,
                    "file": str(path),
                    "key": key,
                    "sha256": digest,
                    "mtime": path.stat().st_mtime,
                    "results": _run_suite(robot, key, suite),
                    "seconds": round(time.monotonic() - started, 1),
                }
            )
            history["cases"] = [case.name for case in suite]
            _save_history(out, history)
            save_regressions(out, history, suite)
            if writer is not None:
                _write_scalars(writer, history["checkpoints"][-1], len(history["checkpoints"]))
            write_report(out, history)
            idle_since = time.monotonic()
        if once:
            break
        if idle_stop_s is not None and time.monotonic() - idle_since > idle_stop_s:
            break
        sleep(interval_s)
    write_report(out, history)
    return history


def _write_scalars(writer, row: dict, index: int) -> None:
    from creature_lab.robots.tensorboard import iteration

    results = row.get("results") or {}
    if not results:
        return
    values = {"creature_lab/pass_rate": sum(r["passed"] for r in results.values()) / len(results)}
    for case, result in results.items():
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", case).strip("_")
        values[f"creature_lab/case/{tag}"] = 1.0 if result["passed"] else 0.0
    writer.scalars(iteration(row["label"], index), values, wall_time=row.get("mtime"))


# ---- what the history says ----------------------------------------------------------------------


def _passes(row: dict | None, case: str) -> bool | None:
    if row is None:
        return None
    result = (row.get("results") or {}).get(case)
    return None if result is None else bool(result["passed"])


def analyse(history: dict) -> dict:
    """The recommendation, and for each case the first checkpoint where it got worse."""
    rows = history["checkpoints"]
    cases = history.get("cases", [])
    baseline = history.get("baseline") or {}
    base_row = {"results": baseline.get("results")} if baseline.get("results") else None
    must = [c for c in cases if base_row is None or _passes(base_row, c)]
    first_worse: dict[str, str] = {}
    for case in cases:
        was = None
        for row in rows:
            now = _passes(row, case)
            if was and now is False:
                first_worse[case] = row["label"]
                break
            if now is not None:
                was = was or now
    counts = {row["key"]: sum(1 for c in cases if _passes(row, c)) for row in rows}
    matching = [row for row in rows if all(_passes(row, c) for c in must)]
    pick = matching[-1] if matching else None
    best = max(rows, key=lambda r: (counts[r["key"]], r["mtime"]), default=None)
    return {
        "recommended": pick["label"] if pick else None,
        "recommended_key": pick["key"] if pick else None,
        "best_label": best["label"] if best else None,
        "best_passes": counts.get(best["key"]) if best else None,
        "total_cases": len(cases),
        "must_pass": must,
        "first_worse": first_worse,
        "counts": counts,
    }


def recommendation_text(history: dict) -> str:
    info = analyse(history)
    rows = history["checkpoints"]
    if not rows:
        return "No checkpoint tested yet."
    total = info["total_cases"]
    baseline = (history.get("baseline") or {}).get("policy")
    against = f" everything {baseline} passes" if baseline else " every case"
    if info["recommended"] is None:
        best = info["best_label"]
        return (
            f"No checkpoint passes{against}. The closest is {best} "
            f"({info['best_passes']} of {total} cases)."
        )
    pick = next(r for r in rows if r["label"] == info["recommended"])
    text = (
        f"Keep {info['recommended']}: the latest checkpoint that passes{against} "
        f"({info['counts'][pick['key']]} of {total} cases)."
    )
    best = next((r for r in rows if r["label"] == info["best_label"]), None)
    if (
        best is not None
        and best["key"] != pick["key"]
        and info["best_passes"] > info["counts"][pick["key"]]
    ):
        gained = [c for c in history["cases"] if _passes(best, c) and not _passes(pick, c)]
        text += (
            f" {best['label']} passes more ({info['best_passes']} of {total})"
            + (f", including {', '.join(gained[:2])}" if gained else "")
            + ", but fails something the baseline passes."
        )
    return text


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "case"


def save_regressions(out: Path, history: dict, suite: list[SuiteCase]) -> list[Path]:
    """Save every case that got worse as a regression test, in ``out/regressions``: the case and
    rule from the suite, with the baseline's result as the reference. Rerun one on any checkpoint
    with ``robots test``. A case already saved is left alone."""
    from creature_lab.robots.recipe import Measured, Reference

    baseline = history.get("baseline") or {}
    results = baseline.get("results") or {}
    by_name = {case.name: case for case in suite}
    written: list[Path] = []
    for name, label in analyse(history)["first_worse"].items():
        case, base = by_name.get(name), results.get(name)
        if case is None or base is None or not base["passed"]:
            continue
        target = Path(out) / "regressions" / f"{_slug(name)}.test.json"
        if target.exists():
            continue
        test = case.test.model_copy(
            update={
                "name": f"{case.test.name} (first worse at {label})",
                "reference": Reference(
                    policy=baseline["policy"],
                    passed=True,
                    measured=Measured(outcome=base["outcome"], distance_m=base["distance_m"]),
                ),
            }
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, test.to_json())
        written.append(target)
    return written


def write_report(out: Path, history: dict) -> Path:
    """``report.md`` (a table of every case across checkpoints) and ``history.svg``."""
    out = Path(out)
    rows = history["checkpoints"]
    cases = history.get("cases", [])
    info = analyse(history)
    baseline = history.get("baseline") or {}
    base_row = {"results": baseline.get("results")} if baseline.get("results") else None
    header = [
        "Case",
        *([f"`{baseline['policy']}`"] if base_row else []),
        *[r["label"] for r in rows],
    ]
    lines = [
        f"# Checkpoints of {history.get('robot', 'the robot')}",
        "",
        recommendation_text(history),
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for case in cases:
        cells = []
        if base_row:
            cells.append(_cell(_passes(base_row, case)))
        for row in rows:
            cell = _cell(_passes(row, case))
            if info["first_worse"].get(case) == row["label"]:
                cell += " (first worse)"
            cells.append(cell)
        lines.append("| " + " | ".join([case, *cells]) + " |")
    saved = (
        sorted((out / "regressions").glob("*.test.json")) if (out / "regressions").is_dir() else []
    )
    if saved:
        lines += [
            "",
            "Saved as regression tests (rerun one: `creature-lab robots test FILE --policy NAME`):",
        ]
        lines += [f"- `regressions/{path.name}`" for path in saved]
    lines += [
        "",
        "_Simulation, not hardware. Each case is deterministic and the same for every checkpoint._",
    ]
    atomic_write_text(out / "report.md", "\n".join(lines) + "\n")
    atomic_write_text(out / "history.svg", history_svg(history))
    return out / "report.md"


def _cell(passed: bool | None) -> str:
    return "pass" if passed else ("**fail**" if passed is False else "-")


def history_svg(history: dict) -> str:
    """Each case across checkpoints as squares: green passed, red failed, with the baseline policy
    in the first column and the checkpoint to keep outlined. Every square says ok or x, so colour
    is never the only signal; the footer says which checkpoint to keep, in words."""
    rows = history["checkpoints"]
    cases = history.get("cases", [])
    baseline = history.get("baseline") or {}
    first = [{"label": baseline.get("policy", "baseline"), **baseline}] if baseline else []
    columns = first + rows
    keep = analyse(history)
    keep_label = keep["recommended"] or keep["best_label"]
    left, top, cell, gap, split = 270, 86, 22, 4, 14 if baseline else 0
    width = left + len(columns) * (cell + gap) + split + 24
    height = top + len(cases) * (cell + gap) + 44

    def x_of(column: int) -> float:
        return left + column * (cell + gap) + (split if baseline and column > 0 else 0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'role="img" aria-label="Which checkpoints pass which cases" '
        'font-family="Verdana,DejaVu Sans,sans-serif" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#101624"/>',
    ]
    if any(re.fullmatch(r"step_\d+", str(row["label"])) for row in rows):
        parts.append(f'<text x="8" y="{top - 10}" fill="#8a96a8">Checkpoint: training step</text>')
    for column, row in enumerate(columns):
        x = x_of(column) + cell / 2
        name = str(row["label"])
        parts.append(
            f'<text x="{x}" y="{top - 8}" fill="#cfd8e6" text-anchor="start" '
            f'transform="rotate(-55 {x} {top - 8})"><title>{_escape(name)}</title>'
            f"{_escape(_short(name))}</text>"
        )
        if name == keep_label and column >= (1 if baseline else 0):
            parts.append(
                f'<rect x="{x_of(column) - 2}" y="{top - 3}" width="{cell + 4}" '
                f'height="{len(cases) * (cell + gap) + 2}" rx="4" fill="none" stroke="#f0b428" '
                'stroke-width="2"/>'
            )
    for line, case in enumerate(cases):
        y = top + line * (cell + gap)
        shown = case if len(case) <= 42 else case[:41] + "…"
        parts.append(
            f'<text x="8" y="{y + 15}" fill="#cfd8e6"><title>{_escape(case)}</title>'
            f"{_escape(shown)}</text>"
        )
        for column, row in enumerate(columns):
            passed = _passes(row, case)
            colour = "#2e7d32" if passed else ("#c62828" if passed is False else "#555")
            mark = "ok" if passed else ("x" if passed is False else "")
            x = x_of(column)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" fill="{colour}"/>'
            )
            parts.append(
                f'<text x="{x + cell / 2}" y="{y + 15}" fill="#fff" '
                f'text-anchor="middle">{mark}</text>'
            )
    if keep["recommended"]:
        footer = f"Keep {keep_label} (outlined)."
    elif keep_label:
        against = baseline.get("policy", "the baseline")
        footer = f"None passes everything {against} passes; closest: {keep_label} (outlined)."
    else:
        footer = ""
    if baseline:
        footer = f"First column: {baseline.get('policy')}, the policy to match. {footer}"
    parts.append(f'<text x="8" y="{height - 14}" fill="#cfd8e6">{_escape(footer)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _short(label: str) -> str:
    """A checkpoint's column label: the step number of ``step_00150``, else its last 10 letters."""
    match = re.fullmatch(r"step_0*(\d+)", label)
    if match:
        return match.group(1)
    return re.sub(r"[^A-Za-z0-9_.-]", "", label)[-10:]


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
