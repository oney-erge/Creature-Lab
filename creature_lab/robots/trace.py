"""A reference trace: what the training environment saw, checked against what Creature Lab sees.

When a policy that walked in training falls in a robot pack, the cause is almost always a small
mismatch in what the policy is told or in what its answers mean. A *trace* is a few seconds
recorded where the policy was trained: the robot's state, the observation vector the policy was
given, the actions it returned and, if you have it, the joint targets they became. ``check_trace``
rebuilds each observation from the same state under the pack's wiring and compares it with the
recorded one, term by term; feeds the recorded observation to the pack's policy file and compares
the actions; and compares the joint targets. It names the first term, joint or number that
disagrees, with the expected and measured values and the setting to look at.

The file is a NumPy ``.npz`` (see docs/ROBOT_PACKS.md): ``qpos`` and ``qvel`` (the full state of
this pack's model, one row per control step), ``obs`` and ``action`` (what the policy was given and
returned), and optionally ``command`` (the command each step), ``target``, ``joint_names`` (the
policy's joint order) and ``time``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from creature_lab.robots.pack import Pack

#: Observation numbers may differ by this much (training exports round to three decimals).
OBS_ATOL = 5e-3
OBS_RTOL = 1e-2
#: Older traces may contain readings from before the last physics substep.
#: Keep the wider tolerance for comparisons against those recordings.
SENSOR_ATOL = 0.3
SENSOR_RTOL = 0.3
ACTION_ATOL = 2e-3
TARGET_ATOL = 2e-3
#: How many steps are compared: the first few, then every tenth.
_FIRST = 5

#: What to look at when a kind of term disagrees.
_LIKELY = {
    "projected_gravity": "the sign or the frame of gravity (the pack builds it from the free "
    "joint's quaternion, w first)",
    "base_ang_vel": "the frame the angular velocity is read in, or its scale",
    "base_lin_vel": "the frame the linear velocity is read in, or its scale",
    "joint_pos": "the joint order, a joint's default pose, or the scale",
    "joint_vel": "the joint order or the joint_vel scale",
    "last_action": "the joint order, or whether the policy sees the raw or the scaled action",
    "command": "how many numbers the command has, their order, or their scale",
    "gait_phase": "the stride period",
    "height_scan": "the grid size, spacing or height cap",
    "sensor": "which sensor is read, or its scale",
}


class TraceError(ValueError):
    """The trace file cannot be used; the message says what is missing or the wrong shape."""


@dataclass
class Finding:
    """One thing that does not match."""

    what: str
    expected: str
    measured: str
    likely: str

    def text(self) -> str:
        return f"{self.what}: expected {self.expected}, got {self.measured}. Look at {self.likely}."


@dataclass
class TraceReport:
    policy: str
    steps: int
    findings: list[Finding] = field(default_factory=list)
    #: What matched, in words, so a clean result says what was checked.
    checked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def summary(self) -> str:
        if self.ok:
            return f"The trace matches ({'; '.join(self.checked)})."
        lines = [f"The trace does not match: {len(self.findings)} difference(s)."]
        lines += [f"  - {finding.text()}" for finding in self.findings]
        if self.checked:
            lines.append("What did match: " + "; ".join(self.checked) + ".")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "steps": self.steps,
            "ok": self.ok,
            "findings": [vars(f) for f in self.findings],
            "checked": self.checked,
        }


def _load(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise TraceError(f"no trace file at {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
    except (ValueError, OSError) as error:
        raise TraceError(f"{path.name} is not a readable .npz trace: {error}") from error
    missing = [name for name in ("qpos", "qvel", "obs", "action") if name not in arrays]
    if missing:
        raise TraceError(
            f"the trace lacks {', '.join(missing)}: it needs qpos, qvel, obs and action "
            "(one row per control step)"
        )
    steps = len(arrays["obs"])
    for name in ("qpos", "qvel", "action", "command", "target"):
        if name in arrays and len(arrays[name]) != steps:
            raise TraceError(f"{name} has {len(arrays[name])} rows but obs has {steps}")
    return arrays


def _term_sizes(robot) -> list[tuple[str, int]]:
    """Each observation term's name and how many numbers it gives, from the live robot."""
    sizes = []
    terms = robot.pack.spec.observation_for(robot.scenario.policy)
    # Use separate buffers so measuring widths cannot seed the recorded history.
    for term, build in zip(terms, robot._build_terms(), strict=True):
        sizes.append((term.term, int(np.size(build(0.0)))))
    return sizes


def _close(
    expected: np.ndarray, measured: np.ndarray, atol: float, rtol: float = 0.0
) -> np.ndarray:
    return np.abs(expected - measured) <= atol + rtol * np.abs(expected)


def check_trace(pack: Pack, policy: str, trace: Path) -> TraceReport:
    """Compare ``trace`` with what the pack computes and what its ``policy`` file answers."""
    from creature_lab.robots.packbot import PackRobot
    from creature_lab.robots.types import Scenario

    arrays = _load(trace)
    steps = len(arrays["obs"])
    scenario = Scenario(robot=pack.spec.key, policy=policy, seconds=1.0)
    robot = PackRobot(scenario, pack)
    if robot.policy_path is None:
        raise TraceError(f"{policy} is a built-in controller: a trace checks a policy file")
    report = TraceReport(policy, steps)
    names = list(pack.spec.joints)
    model = robot.model
    if arrays["qpos"].shape[1] != model.nq or arrays["qvel"].shape[1] != model.nv:
        raise TraceError(
            f"the trace's state has {arrays['qpos'].shape[1]} positions and "
            f"{arrays['qvel'].shape[1]} velocities per step, but the pack's model has "
            f"{model.nq} and {model.nv}: record the state of this model"
        )

    # 1. The joint order.
    if "joint_names" in arrays:
        theirs = [str(n) for n in arrays["joint_names"]]
        if theirs != names:
            index = next(
                (i for i, (a, b) in enumerate(zip(theirs, names, strict=False)) if a != b), None
            )
            detail = (
                f"the trace has {len(theirs)} joints, the pack {len(names)}"
                if index is None
                else f"joint {index} is {theirs[index]} in the trace and {names[index]} in the pack"
            )
            report.findings.append(
                Finding(
                    "joint order",
                    f"[{', '.join(theirs[:3])}, ...]",
                    f"[{', '.join(names[:3])}, ...] ({detail})",
                    "the order of the [joints] table: it is the order of the policy's actions",
                )
            )
        else:
            report.checked.append(f"{len(names)} joints in the same order")

    # 2. The observation, term by term, rebuilt from the recorded state.
    sizes = _term_sizes(robot)
    width = sum(size for _, size in sizes)
    if arrays["obs"].shape[1] != width:
        report.findings.append(
            Finding(
                "observation length",
                f"{arrays['obs'].shape[1]} numbers",
                f"{width} numbers (" + ", ".join(f"{name} {size}" for name, size in sizes) + ")",
                "the [[observation]] list: a term is missing, extra or the wrong size",
            )
        )
    else:
        terms = pack.spec.observation_for(policy)
        # History must see consecutive states, even beyond the initial dense samples.
        wanted = (
            range(steps)
            if any(term.history > 1 for term in terms)
            else sorted(set(range(min(_FIRST, steps))) | set(range(0, steps, 10)))
        )
        worst: dict[int, tuple[float, int, float, float]] = {}
        for step in wanted:
            data = robot.data
            data.qpos[:] = arrays["qpos"][step]
            data.qvel[:] = arrays["qvel"][step]
            import mujoco

            mujoco.mj_forward(model, data)
            if step > 0:
                robot._action = arrays["action"][step - 1].astype(np.float32)
            else:
                robot._action = np.zeros(len(names), dtype=np.float32)
            if "command" in arrays:
                robot.scenario = robot.scenario.model_copy(
                    update={"command": float(np.ravel(arrays["command"][step])[0])}
                )
            time_s = float(arrays["time"][step]) if "time" in arrays else step / 50.0
            offset = 0
            for index, (_, size) in enumerate(sizes):
                mine = np.ravel(robot._terms[index](time_s))
                theirs = arrays["obs"][step, offset : offset + size]
                offset += size
                loose = sizes[index][0] == "sensor"
                bad = ~_close(
                    theirs,
                    mine,
                    SENSOR_ATOL if loose else OBS_ATOL,
                    SENSOR_RTOL if loose else OBS_RTOL,
                )
                if bad.any():
                    first = int(np.flatnonzero(bad)[0])
                    error = float(np.abs(theirs - mine)[first])
                    if index not in worst or error > worst[index][0]:
                        worst[index] = (error, first, float(theirs[first]), float(mine[first]))
        for index, (kind, _size) in enumerate(sizes):
            if index in worst:
                _, number, expected, measured = worst[index]
                where = _where(kind, number, names)
                report.findings.append(
                    Finding(
                        f"observation term {index + 1} ({kind}){where}",
                        f"{expected:.4g}",
                        f"{measured:.4g}",
                        _LIKELY.get(kind, "that term's settings"),
                    )
                )
            else:
                note = " (sensor tolerance)" if kind == "sensor" else ""
                report.checked.append(f"{kind} matches{note}")

    # 3. The policy file answers what the training network answered.
    try:
        answers = np.stack([robot.policy.act(arrays["obs"][i]) for i in range(steps)])
    except Exception as error:  # an observation of the wrong length for the file
        report.findings.append(
            Finding(
                "the policy file",
                f"to take {arrays['obs'].shape[1]} numbers",
                f"an error: {error}",
                "the policy file or the [[observation]] list",
            )
        )
        answers = None
    if answers is not None:
        recorded = arrays["action"]
        if answers.shape != recorded.shape:
            report.findings.append(
                Finding(
                    "action length",
                    f"{recorded.shape[1]} numbers",
                    f"{answers.shape[1]} numbers",
                    "the policy file: it outputs a different number of actions",
                )
            )
        else:
            bad = ~_close(recorded, answers, ACTION_ATOL)
            if bad.any():
                step, number = (int(i) for i in np.argwhere(bad)[0])
                report.findings.append(
                    Finding(
                        f"the policy's action {number}{_joint(number, names)} at step {step}",
                        f"{recorded[step, number]:.4g}",
                        f"{answers[step, number]:.4g}",
                        "the exported file: it is not the network that produced the trace "
                        "(a normaliser or a layer missing from the export)",
                    )
                )
            else:
                report.checked.append("the policy file gives the recorded actions")

    # 4. The joint targets the actions became.
    if "target" in arrays and arrays["target"].shape[1] == len(names):
        scale = robot._scale
        mine = robot._default + arrays["action"] * scale
        bad = ~_close(arrays["target"], mine, TARGET_ATOL)
        if bad.any():
            step, number = (int(i) for i in np.argwhere(bad)[0])
            report.findings.append(
                Finding(
                    f"joint target {number}{_joint(number, names)} at step {step}",
                    f"{arrays['target'][step, number]:.4g} rad",
                    f"{mine[step, number]:.4g} rad",
                    "that joint's default pose or action_scale",
                )
            )
        else:
            report.checked.append("the joint targets (default + action x scale)")
    return report


def _joint(number: int, names: list[str]) -> str:
    return f" ({names[number]})" if 0 <= number < len(names) else ""


def _where(kind: str, number: int, names: list[str]) -> str:
    if kind in ("joint_pos", "joint_vel", "last_action"):
        return f", {names[number]}" if 0 <= number < len(names) else ""
    if kind in ("projected_gravity", "base_ang_vel", "base_lin_vel"):
        return f", {'xyz'[number]}" if 0 <= number < 3 else ""
    return f", number {number}"


def record_trace(pack: Pack, policy: str, out: Path, seconds: float = 4.0) -> Path:
    """Walk ``policy`` in the pack and record a trace in the format ``check_trace`` reads.

    For a pack that is known to work (to check the check, or to keep as a reference), or a model
    trained in MuJoCo that you want to compare against."""
    from creature_lab.robots.packbot import PackRobot
    from creature_lab.robots.types import CONTROL_HZ, Scenario

    robot = PackRobot(
        Scenario(
            robot=pack.spec.key, policy=policy, seconds=seconds, command=pack.spec.walk_command
        ),
        pack,
    )
    if robot.policy_path is None:
        raise TraceError(f"{policy} is a built-in controller: nothing to trace")
    rows: dict[str, list[np.ndarray]] = {
        k: [] for k in ("qpos", "qvel", "obs", "action", "target", "command", "time")
    }
    for step in range(int(round(seconds * CONTROL_HZ))):
        time_s = step / CONTROL_HZ
        rows["qpos"].append(robot.data.qpos.copy())
        rows["qvel"].append(robot.data.qvel.copy())
        robot.control(time_s)
        # Sampling a history term twice would advance it twice in one tick.
        rows["obs"].append(robot.last_observation.copy())
        rows["action"].append(np.asarray(robot._action, dtype=np.float64))
        rows["target"].append(robot._target.copy())
        rows["command"].append(np.array([robot.scenario.command]))
        rows["time"].append(np.array(time_s))
        robot.advance_control_interval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        joint_names=np.array(list(pack.spec.joints)),
        **{name: np.array(values) for name, values in rows.items()},
    )
    return out
