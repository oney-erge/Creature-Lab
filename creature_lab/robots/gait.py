"""Gait quality: how the feet walk. Duty factor, step rate, swing clearance, slip, symmetry and the
footfall pattern, from the force, slip and height each foot recorded at 50 Hz.

A policy can pass every test and still walk badly: shuffle its feet a centimetre off the floor,
slide while standing on them, or limp. These show up long before a fall on a real floor does.

Rules of thumb flag what is worth a look: feet clearing less than 2.5% of the robot's height in
swing (shuffling), sliding faster than 0.1 m/s while loaded, left and right differing by more than
20%.
Numpy only: it reads a saved run (the check-up's plain walk).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from creature_lab.robots.types import RobotRun

#: The first second is the robot setting off.
SETTLE_S = 1.0
#: A foot carrying more than this share of body weight is on the ground.
ON_GROUND = 0.02
#: Swing shorter than this many frames (20 ms each) is contact flicker, not a step.
MIN_SWING = 3
LOW_CLEARANCE = 0.025  # share of the robot's height
SLIPPING = 0.1  # m/s while loaded
LOPSIDED = 0.2  # relative left-right difference


@dataclass
class Foot:
    name: str
    #: Share of the time on the ground, and touchdowns per second.
    duty: float
    steps_per_s: float
    #: Median height the foot clears in swing (cm); None when it never lifted.
    clearance_cm: float | None
    slip_mps: float
    peak_force_weights: float
    #: When it touches down within the first foot's stride (0 to 1); None when unknown.
    phase: float | None


@dataclass
class Gait:
    robot: str
    policy: str
    feet: list[Foot] = field(default_factory=list)
    #: Share of the time with no foot down.
    flight: float = 0.0
    pattern: str = ""
    notes: list[str] = field(default_factory=list)
    #: The same findings in a word or two each, for a table.
    faults: list[str] = field(default_factory=list)
    missing: str = ""

    @property
    def summary(self) -> str:
        if self.missing:
            return self.missing
        lifted = [f.clearance_cm for f in self.feet if f.clearance_cm is not None]
        rate = float(np.mean([f.steps_per_s for f in self.feet]))
        clears = f", feet clearing {np.mean(lifted):.1f} cm" if lifted else ", feet not lifting"
        head = (
            f"{self.pattern[0].upper()}{self.pattern[1:]}: {rate:.1f} steps a second per foot"
            f"{clears}."
        )
        return head + (" " + " ".join(self.notes) if self.notes else " Nothing stands out.")

    def to_dict(self) -> dict:
        return {
            "schema_id": "creature-lab.gait/1",
            "robot": self.robot,
            "policy": self.policy,
            "summary": self.summary,
            "pattern": self.pattern,
            "flight": round(self.flight, 3),
            "notes": self.notes,
            "missing": self.missing,
            "feet": [asdict(foot) for foot in self.feet],
        }


def foot_name(body: str) -> str:
    """``left_ankle_roll_link`` -> "left foot", ``FL_calf`` -> "front left foot"."""
    low = body.lower()
    quad = {"fl": "front left", "fr": "front right", "rl": "rear left", "rr": "rear right"}
    prefix = low.split("_", 1)[0]
    if prefix in quad:
        return f"{quad[prefix]} foot"
    for side in ("left", "right"):
        if side in low:
            return f"{side} foot"
    return body.replace("_", " ")


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """The (start, end) of each stretch where ``mask`` is True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return list(zip(edges[::2], edges[1::2], strict=True))


def _touchdowns(contact: np.ndarray) -> np.ndarray:
    """Frames where the foot lands after a real swing."""
    return np.array(
        [
            end
            for start, end in _runs_of(~contact)
            if end - start >= MIN_SWING and end < len(contact)
        ],
        dtype=int,
    )


def _phase(reference: np.ndarray, own: np.ndarray) -> float | None:
    offsets = []
    for touch in own:
        before = reference[reference <= touch]
        after = reference[reference > touch]
        if len(before) and len(after) and after[0] > before[-1]:
            offsets.append((touch - before[-1]) / (after[0] - before[-1]))
    if not offsets:
        return None
    angle = np.angle(np.mean(np.exp(2j * math.pi * np.array(offsets))))
    return round(float(angle / (2 * math.pi)) % 1.0, 2)


def _near(a: float, b: float) -> bool:
    return min(abs(a - b), 1 - abs(a - b)) <= 0.17


def _pattern(feet: list[Foot], flight: float) -> str:
    phases = {foot.name: foot.phase for foot in feet}
    if any(foot.steps_per_s < 0.2 for foot in feet):
        return "standing, or not stepping with every foot"
    if len(feet) == 2:
        other = feet[1].phase
        if other is None:
            return "stepping"
        if _near(other, 0.5):
            return "running: alternating steps with flight" if flight > 0.1 else "alternating steps"
        return "hopping" if _near(other, 0.0) else "uneven steps (a limp)"
    if len(feet) == 4:
        try:
            fl, fr = phases["front left foot"], phases["front right foot"]
            rl, rr = phases["rear left foot"], phases["rear right foot"]
        except KeyError:
            return "stepping"
        if None in (fl, fr, rl, rr):
            return "stepping"
        rel = lambda p: (p - fl) % 1.0  # noqa: E731
        if _near(rel(rr), 0.0) and _near(rel(fr), 0.5) and _near(rel(rl), 0.5):
            return "a trot (diagonal pairs together)"
        if _near(rel(rl), 0.0) and _near(rel(fr), 0.5) and _near(rel(rr), 0.5):
            return "a pace (each side together)"
        if _near(rel(fr), 0.0) and _near(rel(rl), 0.5) and _near(rel(rr), 0.5):
            return "a bound (front and rear pairs)"
        if all(_near(rel(p), 0.0) for p in (fr, rl, rr)):
            return "a pronk (all feet together)"
        return "a four-beat walk"
    return "stepping"


def measure_gait(run: RobotRun) -> Gait:
    """The gait in a saved run (use the plain walk: a fall ends the measurement)."""
    result = Gait(run.scenario.robot, run.scenario.policy)
    names = run.provenance.get("feet") or []
    if run.feet is None or run.feet.shape[1] == 0 or not names:
        result.missing = "No feet were recorded (an older run, or a robot bolted down)."
        return result
    mass = float(run.provenance.get("mass_kg") or 0.0)
    weight = mass * 9.81 if mass else 1.0
    tipped = np.nonzero(run.upright < 0.5)[0]
    end = tipped[0] if len(tipped) else len(run.time)
    start = int(np.searchsorted(run.time, SETTLE_S))
    if end - start < 50:
        result.missing = "It fell too soon to measure its gait."
        return result
    window = run.feet[start:end]
    seconds = (end - start) * (run.time[1] - run.time[0])
    contacts = [window[:, i, 0] > ON_GROUND * weight for i in range(window.shape[1])]
    reference = _touchdowns(contacts[0])
    for index, body in enumerate(names[: window.shape[1]]):
        contact = contacts[index]
        data = window[:, index]
        touches = _touchdowns(contact)
        ground = float(np.median(data[contact, 4])) if contact.any() else 0.0
        swings = [
            float(data[a:b, 4].max()) - ground for a, b in _runs_of(~contact) if b - a >= MIN_SWING
        ]
        loaded = contact & np.concatenate([[False], contact[:-1]])  # not the landing frame
        result.feet.append(
            Foot(
                name=foot_name(body),
                duty=round(float(contact.mean()), 3),
                steps_per_s=round(len(touches) / seconds, 2),
                clearance_cm=round(100 * float(np.median(swings)), 1) if swings else None,
                slip_mps=round(float(data[loaded, 1].mean()) if loaded.any() else 0.0, 3),
                peak_force_weights=round(float(data[:, 0].max()) / weight, 2) if mass else 0.0,
                phase=0.0 if index == 0 else _phase(reference, touches),
            )
        )
    result.flight = float(np.mean(~np.logical_or.reduce(contacts)))
    result.pattern = _pattern(result.feet, result.flight)
    _flag(result, float(run.provenance.get("height_m") or 0.0))
    return result


def _flag(gait: Gait, height_m: float) -> None:
    lifted = [f for f in gait.feet if f.clearance_cm is not None]
    if height_m and lifted:
        low = min(lifted, key=lambda f: f.clearance_cm)
        if low.clearance_cm < 100 * LOW_CLEARANCE * height_m:
            gait.faults.append("shuffles")
            gait.notes.append(
                f"It shuffles: the {low.name} clears only {low.clearance_cm:g} cm, so a small bump "
                "can catch it."
            )
    slipper = max(gait.feet, key=lambda f: f.slip_mps)
    if slipper.slip_mps > SLIPPING:
        gait.faults.append("feet slide")
        gait.notes.append(f"The {slipper.name} slides while loaded ({slipper.slip_mps:.2f} m/s).")
    by_name = {f.name: f for f in gait.feet}
    for left in [n for n in by_name if "left" in n]:
        right = left.replace("left", "right")
        if right not in by_name:
            continue
        a, b = by_name[left], by_name[right]
        for what, x, y in (
            ("time on the ground", a.duty, b.duty),
            ("clearance", a.clearance_cm or 0.0, b.clearance_cm or 0.0),
        ):
            mean = (x + y) / 2
            if mean and abs(x - y) / mean > LOPSIDED:
                gait.faults.append("lopsided")
                gait.notes.append(
                    f"Lopsided: {left} and {right} differ by {abs(x - y) / mean:.0%} in {what}."
                )
                return


def gait_of(folder: Path) -> Gait:
    """The gait from a check-up folder's plain walk, or from a saved run folder."""
    folder = Path(folder)
    for candidate in (folder / "runs" / "baseline", folder):
        if (candidate / "robot_run.json").is_file():
            return measure_gait(RobotRun.read(candidate))
    raise FileNotFoundError(f"no saved run in {folder}: give a check-up folder or a run folder")
