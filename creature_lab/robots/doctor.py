"""The policy doctor: a policy that runs but does not walk, and the one setting that is wrong.

A policy that was exported from a training simulator and dropped into a robot pack fails quietly:
it runs, the robot falls, and nothing says why. The usual causes are a handful of settings that
differ between the two simulators. ``diagnose`` walks the robot as the pack says; if it does not
walk it walks it again with one suspected mistake corrected at a time (the joint order, the sign of
gravity, the action scale, the size of the joint-velocity scale, the default pose, the gains) and
says which single change makes it walk, with the line to change. It only suggests: it never edits
the pack, and a fix that needs two changes is reported as "nothing single helped" with what each
attempt measured.

Creature Lab runs every policy at 50 Hz, so a control period different from that cannot be tried
here; neither can a quaternion order, because no pack term reads one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from creature_lab.robots.pack import Pack, PackSpec

#: A trial walks when it stays up, does not stall, and covers this share of the commanded distance.
WALKS_SHARE = 0.5
#: How long each trial walks; long enough to see a stall, short enough to try a dozen.
TRIAL_SECONDS = 5.0


@dataclass
class TrialRun:
    """What one walk did."""

    fell: bool
    stalled: bool
    distance_m: float
    walks: bool

    def text(self) -> str:
        if self.fell:
            return "fell"
        if self.stalled:
            return f"stopped after {self.distance_m:.1f} m"
        return f"walked {self.distance_m:.1f} m"


@dataclass
class Trial:
    """One suspected mistake, corrected: the pack's spec with that one change."""

    key: str
    #: What was wrong, in words: "gravity points the other way".
    words: str
    #: What to change in ``robot.toml``.
    hint: str
    spec: PackSpec


@dataclass
class Attempt:
    trial: Trial
    run: TrialRun


@dataclass
class Diagnosis:
    robot: str
    policy: str
    seconds: float
    nominal: TrialRun
    attempts: list[Attempt] = field(default_factory=list)
    elapsed_s: float = 0.0
    #: Where the pack differs from the policy's own record of its training (exact, when present).
    recorded: list[str] = field(default_factory=list)
    #: Why the policy file's memory does not carry between steps (a frozen ONNX export), or None.
    memory: str | None = None

    @property
    def fixes(self) -> list[Attempt]:
        """Single changes after which the robot walks, the farthest first."""
        walking = [a for a in self.attempts if a.run.walks]
        return sorted(walking, key=lambda a: -a.run.distance_m)

    @property
    def status(self) -> str:
        if self.nominal.walks:
            return "walks"
        return "fix_found" if self.fixes else "no_single_fix"

    def summary(self) -> str:
        head = f"{self.robot}, {self.policy}: as the pack says it {self.nominal.text()}"
        if self.status == "walks":
            return f"{head}. Nothing to fix."
        lines = [f"{head}."]
        if self.memory:
            # No setting in the pack can fix a policy file that forgets: say it first.
            lines.append(f"First, the policy file itself: {self.memory}")
        if self.recorded:
            # The policy file says how it was trained: that beats any guess below.
            lines.append("The policy records how it was trained, and the pack differs:")
            lines += [f"  - {line}" for line in self.recorded]
            lines.append(
                "Fix: use the policy's own values (`creature-lab robots init FOLDER --force` "
                "writes them into robot.toml)."
            )
            if self.fixes:
                lines.append("Changing one setting at a time also found:")
        if self.fixes:
            best = self.fixes[0]
            lead = "  " if self.recorded else ""
            lines.append(
                f"{lead}{'Closest guess' if self.recorded else 'Fix'}: {best.trial.words}. "
                f"With only that corrected it {best.run.text()}."
            )
            lines.append(f"  Change: {best.trial.hint}")
            for other in self.fixes[1:3]:
                lines.append(f"  Also works: {other.trial.words} ({other.run.text()}).")
            same = [a for a in self.fixes if _family(a.trial.key) == _family(best.trial.key)]
            if len(same) > 1:
                lines.append(
                    "  Several values of the same setting walk, so the best is not certain: take "
                    "the exact value from your training configuration."
                )
        else:
            lines.append("No single change makes it walk. What each attempt did:")
        for attempt in self.attempts:
            if attempt not in self.fixes:
                lines.append(f"  - {attempt.trial.words}: {attempt.run.text()}")
        if not self.fixes:
            lines.append(
                "It may need two changes, or the policy does not match this robot's model "
                "(compare a recorded run from the training simulator with "
                "`robots validate --trace`)."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def run(item: TrialRun) -> dict:
            return {
                "fell": item.fell,
                "stalled": item.stalled,
                "distance_m": round(item.distance_m, 3),
                "walks": item.walks,
            }

        return {
            "robot": self.robot,
            "policy": self.policy,
            "seconds": self.seconds,
            "status": self.status,
            "recorded_differences": self.recorded,
            "memory_warning": self.memory,
            "nominal": run(self.nominal),
            "fixes": [
                {"key": a.trial.key, "words": a.trial.words, "hint": a.trial.hint}
                for a in self.fixes
            ],
            "attempts": [
                {"key": a.trial.key, "words": a.trial.words, "hint": a.trial.hint, **run(a.run)}
                for a in self.attempts
            ],
            "elapsed_s": round(self.elapsed_s, 1),
        }


def _family(key: str) -> str:
    """``action_scale_0.5`` and ``action_scale_0.25`` are the same setting at two values."""
    head, _, tail = key.rpartition("_")
    try:
        float(tail)
    except ValueError:
        return key
    return head


# ---- the suspected mistakes ---------------------------------------------------------------------


def _scaled(value: float | list[float], factor: float) -> float | list[float]:
    if isinstance(value, list):
        return [v * factor for v in value]
    return value * factor


def _mirror(name: str) -> str | None:
    if "left" in name:
        return name.replace("left", "right", 1)
    if "right" in name:
        return name.replace("right", "left", 1)
    return None


def joint_orders(pack: Pack) -> dict[str, list[str]]:
    """Orders the pack's joints could be in, besides the one it has: the model's own, the model
    walked breadth-first (the trunk's joints, then each limb's first joint...), and left and
    right swapped. Only orders that differ from the pack's are returned."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(pack.model_path))
    names = list(pack.spec.joints)

    def joint_id(name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def depth(name: str) -> int:
        body, level = int(model.jnt_bodyid[joint_id(name)]), 0
        while body > 0:
            body, level = int(model.body_parentid[body]), level + 1
        return level

    orders = {
        "the model's own order": sorted(names, key=joint_id),
        "breadth-first through the model": sorted(names, key=lambda n: (depth(n), joint_id(n))),
    }
    swapped = list(names)
    for index, name in enumerate(names):
        twin = _mirror(name)
        if twin in names:
            swapped[index] = twin
    if swapped != names:
        orders["left and right swapped"] = swapped
    return {key: order for key, order in orders.items() if order != names}


def hypotheses(pack: Pack) -> list[Trial]:
    """The pack's spec with one suspected mistake corrected, once for each."""
    spec = pack.spec
    trials: list[Trial] = []

    def add(key: str, words: str, hint: str, **changes) -> None:
        trials.append(Trial(key, words, hint, spec.model_copy(update=changes)))

    # Gravity pointing the other way.
    if any(t.term == "projected_gravity" for t in spec.observation):
        observation = [
            t.model_copy(update={"scale": _scaled(t.scale, -1.0)})
            if t.term == "projected_gravity"
            else t
            for t in spec.observation
        ]
        add(
            "gravity_sign",
            "gravity is read pointing the other way",
            "in robot.toml, flip the sign of `scale` on the projected_gravity observation",
            observation=observation,
        )

    # The joint order: what the policy's action numbers mean.
    for words, order in joint_orders(pack).items():
        joints = {name: spec.joints[name] for name in order}
        add(
            "joint_order",
            f"the joints are not in the policy's order (try {words})",
            "list the [joints] table in this order: " + ", ".join(order[:6]) + ", ...",
            joints=joints,
        )

    # The action scale: too big or too small by a half, a double, or four times.
    for factor in (0.5, 2.0, 0.25, 4.0):
        joints = {
            name: joint.model_copy(
                update={
                    "action_scale": None
                    if joint.action_scale is None
                    else joint.action_scale * factor
                }
            )
            for name, joint in spec.joints.items()
        }
        times = f"{1 / factor:g}" if factor < 1 else f"{factor:g}"
        add(
            f"action_scale_{factor:g}",
            f"the action scale is {times} times {'too big' if factor < 1 else 'too small'} "
            "for the policy",
            f"multiply every action_scale by {factor:g}",
            joints=joints,
            action_scale=None if spec.action_scale is None else spec.action_scale * factor,
        )

    # The joint-velocity scale: a policy trained with it scaled and one without.
    if any(t.term == "joint_vel" for t in spec.observation):
        for factor in (0.05, 20.0):
            observation = [
                t.model_copy(update={"scale": _scaled(t.scale, factor)})
                if t.term == "joint_vel"
                else t
                for t in spec.observation
            ]
            add(
                f"joint_vel_scale_{factor:g}",
                f"the joint-velocity scale is off by a factor of {1 / factor:g}"
                if factor < 1
                else f"the joint-velocity scale is off by a factor of {factor:g}",
                f"multiply the scale of the joint_vel observation by {factor:g}",
                observation=observation,
            )

    # The default pose: the policy's zero is the robot's zero.
    if any(joint.default for joint in spec.joints.values()):
        joints = {n: j.model_copy(update={"default": 0.0}) for n, j in spec.joints.items()}
        add(
            "default_zero",
            "the default pose is not what the policy was trained around",
            "set every joint's default to 0.0, or to the pose training started from",
            joints=joints,
        )

    # The motors' stiffness: a policy trained with other gains.
    if spec.actuator == "pd":
        for factor in (0.5, 2.0):
            joints = {
                n: j.model_copy(
                    update={
                        "kp": None if j.kp is None else j.kp * factor,
                        "kd": None if j.kd is None else j.kd * factor**0.5,
                    }
                )
                for n, j in spec.joints.items()
            }
            add(
                f"gains_{factor:g}",
                f"the motors are {'half' if factor < 1 else 'twice'} as stiff in training",
                f"multiply every kp by {factor:g} (and kd by {factor**0.5:.2g})",
                joints=joints,
            )
    return trials


# ---- running ------------------------------------------------------------------------------------


def run_trial(
    pack: Pack,
    policy: str,
    spec: PackSpec,
    seconds: float = TRIAL_SECONDS,
    command: float | None = None,
) -> TrialRun:
    """Walk the robot ``spec`` describes with ``policy``, and say how it did."""
    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.packbot import PackRobot
    from creature_lab.robots.rollout import run_robot
    from creature_lab.robots.types import Scenario

    scenario = Scenario(
        robot=spec.key,
        policy=policy,
        seconds=seconds,
        command=spec.walk_command if command is None else command,
    )
    robot = PackRobot(scenario, Pack(spec, pack.folder))
    run = run_robot(robot)
    result = analyze(run)
    needed = WALKS_SHARE * scenario.command * seconds
    walks = not result.fell and not result.stalled and result.distance_m >= needed
    return TrialRun(result.fell, result.stalled, float(result.distance_m), walks)


def recorded_differences(pack: Pack, policy: str) -> list[str]:
    """Where the pack says something else than the policy's own record of its training (mjlab
    writes the joint order, the action scales and the default pose into the ONNX file). Empty
    when the policy records nothing, or everything agrees."""
    from creature_lab.robots.packinit import read_policy

    entry = next((p for p in pack.spec.policies if p.key == policy), None)
    if entry is None or not entry.file:
        return []
    try:
        meta = read_policy(pack.folder / entry.file)
    except Exception:  # an unreadable file is the doctor's trial run to report, not this check
        return []
    joints = pack.spec.joints
    names = list(joints)
    found: list[str] = []
    order = names
    if meta.joint_names and set(meta.joint_names) == set(names):
        if meta.joint_names != names:
            pairs = zip(meta.joint_names, names, strict=True)
            at = next(i for i, (a, b) in enumerate(pairs) if a != b)
            found.append(
                f"Joint order: the policy's joint {at} is {meta.joint_names[at]}, the pack's is "
                f"{names[at]}. List [joints] in the policy's order."
            )
        order = meta.joint_names
    if meta.action_scale and len(meta.action_scale) == len(order):
        off = []
        for name, want in zip(order, meta.action_scale, strict=True):
            have = joints[name].action_scale or pack.spec.action_scale
            if want and have is not None and abs(have - want) > 0.01 * abs(want):
                off.append((name, have, want))
        if off:
            ratios = [have / want for _, have, want in off]
            same = len(off) > 1 and max(ratios) - min(ratios) < 0.01 * abs(ratios[0])
            how = (
                f"every one is {ratios[0]:.3g} times the policy's"
                if same and len(off) == len(order)
                else f"{len(off)} of {len(order)} joints differ"
            )
            name, have, want = off[0]
            found.append(
                f"Action scale: {how} (for example {name}: {have:g} here, {want:g} in the policy)."
            )
    if meta.default_pos and len(meta.default_pos) == len(order):
        off = [
            (name, joints[name].default, want)
            for name, want in zip(order, meta.default_pos, strict=True)
            if abs(joints[name].default - want) > 0.01
        ]
        if off:
            name, have, want = off[0]
            found.append(
                f"Default pose: {len(off)} joint(s) differ (for example {name}: {have:g} here, "
                f"{want:g} in the policy)."
            )
    return found


def diagnose(
    pack: Pack,
    policy: str,
    *,
    seconds: float = TRIAL_SECONDS,
    runner: Callable[..., TrialRun] = run_trial,
    progress: Callable[[str], None] | None = None,
) -> Diagnosis:
    """Walk ``pack`` with ``policy``; if it does not walk, correct one mistake at a time."""
    say = progress or (lambda message: None)
    started = time.monotonic()
    say("walking it as the pack says")
    nominal = runner(pack, policy, pack.spec, seconds)
    result = Diagnosis(pack.spec.key, policy, seconds, nominal)
    result.recorded = recorded_differences(pack, policy)
    path = pack.policy_path(policy)
    if path is not None:
        from creature_lab.robots.policies import memory_warning

        result.memory = memory_warning(path)
    if not nominal.walks:
        for trial in hypotheses(pack):
            say(f"trying: {trial.words}")
            result.attempts.append(Attempt(trial, runner(pack, policy, trial.spec, seconds)))
    result.elapsed_s = time.monotonic() - started
    return result
