"""Is it the simulator? Rerun a check-up's saved runs under other reasonable physics settings.

A verdict from one simulator setting can be an artefact of that setting: a foot that catches a
step edge with one contact stiffness may slide over it with another. ``physics_check`` reruns
every run a check-up saved (the baseline, an example of each shove strength that held and one
that failed, every terrain, motor, floor and load test) with the physics step halved, MuJoCo's
contact time constant 1.5 times longer (softer) or shorter (stiffer), and elliptic friction
cones. A verdict that changes under any of them is
**fragile**: it says more about the simulation than about the policy, so it should not decide a
release on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from creature_lab.robots.analysis import analyze
from creature_lab.robots.types import RobotRun

#: The physics settings tried, and what each changes.
VARIANTS = {
    "half_step": "the physics step halved",
    "soft_contacts": "softer contacts (time constant x1.5)",
    "stiff_contacts": "stiffer contacts (time constant /1.5)",
    "elliptic_friction": "elliptic friction cones",
}


def _ending(analysis) -> str:
    if analysis.fell:
        return "fell"
    return "stalled" if analysis.stalled else "walked"


@dataclass
class CaseCheck:
    """One saved run, as recorded and under each other physics setting."""

    run: str
    title: str
    recorded: str
    others: dict[str, str]

    @property
    def fragile(self) -> bool:
        return any(ending != self.recorded for ending in self.others.values())


@dataclass
class PhysicsCheck:
    robot: str
    policy: str
    cases: list[CaseCheck] = field(default_factory=list)

    @property
    def fragile(self) -> list[CaseCheck]:
        return [case for case in self.cases if case.fragile]

    def summary(self) -> str:
        total, weak = len(self.cases), len(self.fragile)
        if not total:
            return "No saved runs to check."
        if not weak:
            return (
                f"All {total} verdicts hold under every physics setting tried "
                f"({', '.join(VARIANTS.values())})."
            )
        return (
            f"{total - weak} of {total} verdicts hold under every physics setting tried; "
            f"{weak} change with the simulation (fragile): "
            + "; ".join(
                f"{case.title} {case.recorded}, but "
                + ", ".join(
                    f"{ending} with {VARIANTS[name]}"
                    for name, ending in case.others.items()
                    if ending != case.recorded
                )
                for case in self.fragile[:6]
            )
            + ("; ..." if weak > 6 else "")
            + "."
        )

    def to_dict(self) -> dict:
        return {
            "schema_id": "creature-lab.physics-check/1",
            "robot": self.robot,
            "policy": self.policy,
            "variants": VARIANTS,
            "summary": self.summary(),
            "cases": [{**asdict(case), "fragile": case.fragile} for case in self.cases],
        }


def physics_check(
    folder: Path,
    *,
    variants: tuple[str, ...] = tuple(VARIANTS),
    progress: Callable[[str], None] | None = None,
    workers: int | None = 1,
) -> PhysicsCheck:
    """Rerun every saved run in a check-up folder (one policy's: it holds ``checkup.json`` and
    ``runs/``) under each physics variant, and say which verdicts change."""
    from creature_lab.robots.batch import Simulations

    say = progress or (lambda message: None)
    folder = Path(folder)
    runs = sorted(p.parent for p in (folder / "runs").glob("*/robot_run.json"))
    if not runs:
        raise FileNotFoundError(f"no saved runs in {folder / 'runs'}: is it a check-up folder?")
    first = RobotRun.read(runs[0]).scenario
    result = PhysicsCheck(robot=first.robot, policy=first.policy)
    with Simulations(workers) as sims:
        reruns = [
            {name: sims.submit(_rerun, run_folder, name) for name in variants}
            for run_folder in runs
        ]
        for run_folder, tasks in zip(runs, reruns, strict=True):
            saved = RobotRun.read(run_folder)
            scenario = saved.scenario
            title = scenario.title or run_folder.name
            if scenario.push_n:
                title += f" at {scenario.push_at_s:.2f} s"
            say(title)
            others = {name: task.result() for name, task in tasks.items()}
            result.cases.append(CaseCheck(run_folder.name, title, _ending(analyze(saved)), others))
    return result


def _rerun(run_folder: Path, physics: str):
    """How a saved run ends when it is simulated another way."""
    from creature_lab.robots.api import run_scenario

    scenario = RobotRun.read(run_folder).scenario
    return _ending(analyze(run_scenario(scenario.model_copy(update={"physics": physics}))))
