"""Train next: what a check-up's failures suggest changing in training, framework by framework.

A check-up says where a policy falls. The usual fix is in training: randomize what it fell to
(pushes, foot friction, motor strength, command delay, carried mass, terrain) a little past the
point where it failed. ``train_next`` turns each kind of failure into that change, with a starting
value from the check-up and the setting to change in mjlab, Isaac Lab and legged_gym (which
unitree_rl_gym builds on).

The values are starting points, not answers: a shove here is a force held on the trunk for
0.2 s, and the push in training is usually a change of the trunk's speed; ``impulse / mass``
relates the two only roughly. It needs no simulator: it reads only the saved ``checkup.json``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from creature_lab.robots.checkup import Checkup, ConditionResult, ShoveRow

#: How long a check-up shove is held (``Scenario.push_for_s``'s default), in seconds.
SHOVE_S = 0.2
#: Train a little past the failure point.
MARGIN = 1.25
#: The frameworks a setting is named for, in the order shown.
FRAMEWORKS = ("mjlab", "Isaac Lab", "legged_gym")


@dataclass
class Advice:
    """One change to try in training."""

    key: str
    title: str
    #: What the check-up saw, in a sentence.
    evidence: str
    #: What to change, with the starting value.
    change: str
    #: The setting to change, per framework (FRAMEWORKS order); missing where it has none.
    settings: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def train_next(checkup: Checkup) -> list[Advice]:
    """The changes to try in training, most basic first. Empty when nothing failed."""
    out: list[Advice] = []
    baseline = checkup.baseline
    if baseline.fell or baseline.stalled:
        out.append(
            Advice(
                "baseline",
                "Make the plain walk work first",
                "With nothing done to it, it "
                + ("fell." if baseline.fell else "stopped making headway."),
                "Fix the plain walk before training for robustness: check the pack against "
                "training (`creature-lab robots doctor`), or train longer on flat ground.",
            )
        )
        return out
    for item in (
        _shoves(checkup),
        _grip(checkup),
        _weak_motor(checkup),
        _delay(checkup),
        _payload(checkup),
        _terrain(checkup),
        _commands(checkup),
        _sensors(checkup),
        _motor_limits(checkup),
    ):
        if item is not None:
            out.append(item)
    return out


def _first_failing(rows: list[ShoveRow]) -> ShoveRow | None:
    return next(
        (row for row in sorted(rows, key=lambda r: r.force_n) if row.stayed_up < row.total), None
    )


def _shoves(checkup: Checkup) -> Advice | None:
    side = _first_failing(checkup.shoves)
    along = _first_failing(checkup.direction_shoves)
    first = min((r for r in (side, along) if r is not None), key=lambda r: r.force_n, default=None)
    if first is None:
        return None
    mass = checkup.mass_kg
    where = "from the side" if first.direction == "side" else f"pushed {first.direction}"
    force = round(first.force_n * MARGIN)
    evidence = (
        f"It starts to fall at {first.force_n:g} N {where} ({first.stayed_up} of {first.total} "
        f"stayed up): a force held {SHOVE_S:g} s on its trunk"
    )
    if mass:
        evidence += (
            f", which changes its {mass:.3g} kg body's speed by about "
            f"{first.force_n * SHOVE_S / mass:.1f} m/s."
        )
    else:
        evidence += "."
    change = (
        f"Train with pushes held like this one: random forces up to about {force:g} N on the "
        "trunk, held 0.1 to 0.3 s, every few seconds. The usual training push sets the trunk's "
        "speed at once instead; a policy trained only with those can fall to a held push smaller "
        "than they were. If it already meets held pushes, raise their force by about a quarter."
    )
    settings = {
        "mjlab": f'an event with mdp.apply_body_impulse (mode "step"): force_range up to '
        f"±{force:g} N, duration_s (0.1, 0.3), cooldown_s (1, 3) on the trunk; instant pushes "
        'are events["push_robot"] velocity_range',
        "Isaac Lab": "an interval event with mdp.apply_external_force_torque on the base, "
        f"forces up to ±{force:g} N, cleared after 0.1 to 0.3 s (events.push_robot only sets "
        "the speed)",
        "legged_gym": f"not built in: in _push_robots, add up to ±{force:g} N to the base for "
        "0.1 to 0.3 s (domain_rand.max_push_vel_xy only sets the speed)",
    }
    if side is not None and along is not None:
        change += " Push from every direction: it falls to shoves from the side and along its path."
    elif along is not None:
        change += f" Include pushes along its path: it falls when pushed {along.direction}."
    return Advice("shoves", "Held pushes in training", evidence, change, settings)


def _conditions(checkup: Checkup, prefix: str) -> list[ConditionResult]:
    return [c for c in checkup.conditions if c.key.startswith(prefix)]


def _failed(condition: ConditionResult) -> bool:
    if condition.passes is not None:
        return condition.passes < condition.runs
    return not condition.passed


def _counted(condition: ConditionResult) -> str:
    """`` (3 of 5 runs passed)`` for a repeated test; nothing for a single run."""
    if condition.passes is None:
        return ""
    return f" ({condition.passes} of {condition.runs} runs passed)"


def _value(key: str, prefix: str, suffix: str = "") -> float:
    return float(key[len(prefix) :].removesuffix(suffix))


def _grip(checkup: Checkup) -> Advice | None:
    grips = sorted(_conditions(checkup, "grip_"), key=lambda c: -_value(c.key, "grip_"))
    failing = next((c for c in grips if _failed(c)), None)
    if failing is None:
        return None
    grip = _value(failing.key, "grip_")
    low = round(grip * 0.8, 2)
    slid = failing.analysis.cause == "slipped"
    evidence = (
        f"On a floor with {grip:g}× the normal grip it "
        + ("fell: its feet slid" if slid else "failed")
        + f"{_counted(failing)}."
    )
    return Advice(
        "grip",
        "Slipperier floors in training",
        evidence,
        f"Randomize foot friction down to about {low:g}× the model's own (keep the top near 1.2×).",
        {
            "mjlab": f'events["foot_friction"].params["ranges"] = ({low:g}× your friction, 1.2)',
            "Isaac Lab": "events.physics_material: static_friction_range and "
            f"dynamic_friction_range from {low:g}× your friction",
            "legged_gym": "domain_rand.randomize_friction = True; "
            f"friction_range = [{low:g}, 1.25]",
        },
    )


def _weak_motor(checkup: Checkup) -> Advice | None:
    motors = sorted(
        _conditions(checkup, "damage_weak_"), key=lambda c: -_value(c.key, "damage_weak_")
    )
    failing = next((c for c in motors if _failed(c)), None)
    if failing is None:
        return None
    share = _value(failing.key, "damage_weak_") / 100
    joint = checkup.inputs.weak_joint if checkup.inputs else None
    which = f"its {joint.replace('_', ' ')}" if joint else "its hardest-working motor"
    low = round(max(0.2, share * 0.8), 2)
    return Advice(
        "weak_motor",
        "Weaker motors in training",
        f"With {which} at {share:.0%} of its torque it failed{_counted(failing)}.",
        f"Randomize the motors' torque limits down to about {low:.0%} of their rating, one joint "
        "at a time or all together.",
        {
            "mjlab": f"an event with dr.effort_limits (scale the limits by ({low:g}, 1.0))",
            "Isaac Lab": "an event that scales the actuators' effort_limit "
            "(randomize_actuator_gains changes the gains, not the limit)",
            "legged_gym": "not built in: scale self.torque_limits per robot at reset "
            f"(a factor from {low:g} to 1)",
        },
    )


def _delay(checkup: Checkup) -> Advice | None:
    delays = sorted(
        _conditions(checkup, "damage_delay_"),
        key=lambda c: _value(c.key, "damage_delay_", "ms"),
    )
    failing = next((c for c in delays if _failed(c)), None)
    if failing is None:
        return None
    ms = _value(failing.key, "damage_delay_", "ms")
    target = ms + 20
    dt = checkup.inputs.physics_dt_s if checkup.inputs and checkup.inputs.physics_dt_s else None
    steps = f" ({round(target / 1000 / dt)} physics steps of {dt * 1000:g} ms)" if dt else ""
    return Advice(
        "delay",
        "Command delays in training",
        f"With every command {ms:g} ms late it failed{_counted(failing)}.",
        f"Train with a random command delay up to about {target:g} ms{steps}.",
        {
            "mjlab": "the actuator config's delay_min_lag = 0 and delay_max_lag in physics steps"
            + (f" (about {round(target / 1000 / dt)})" if dt else ""),
            "Isaac Lab": "DelayedPDActuatorCfg with min_delay = 0 and max_delay in physics steps",
            "legged_gym": "not built in: hold each action in a short queue before it reaches "
            "the PD loop",
        },
    )


def _payload(checkup: Checkup) -> Advice | None:
    loads = sorted(_conditions(checkup, "payload_"), key=lambda c: _value(c.key, "payload_", "kg"))
    failing = next((c for c in loads if _failed(c)), None)
    if failing is None:
        return None
    kilos = _value(failing.key, "payload_", "kg")
    target = round(kilos * MARGIN, 1)
    return Advice(
        "payload",
        "Carried mass in training",
        f"Carrying {kilos:g} kg on its trunk it failed{_counted(failing)}.",
        f"Randomize the trunk's added mass up to about {target:g} kg.",
        {
            "mjlab": f"an event with dr.body_mass on the trunk, adding up to {target:g} kg",
            "Isaac Lab": "events.add_base_mass: mass_distribution_params up to "
            f'{target:g} (operation "add")',
            "legged_gym": "domain_rand.randomize_base_mass = True; "
            f"added_mass_range = [-1, {target:g}]",
        },
    )


_TERRAIN_WORDS = {
    "terrain_stairs": "stairs",
    "terrain_ramp": "ramps",
    "terrain_rough": "rough ground",
    "terrain_stones": "stepping stones",
}


def _terrain(checkup: Checkup) -> Advice | None:
    failing = [c for c in _conditions(checkup, "terrain_") if _failed(c)]
    if not failing:
        return None
    kinds = []
    for condition in failing:
        word = next((w for k, w in _TERRAIN_WORDS.items() if condition.key.startswith(k)), None)
        if word and word not in kinds:
            kinds.append(word)
    easiest = failing[0]
    causes = {c.analysis.cause for c in failing}
    why = []
    if "tripped" in causes:
        why.append("a foot caught an edge")
    if "missed_footing" in causes:
        why.append("a foot missed its footing")
    if "slope" in causes:
        why.append("a slope was too steep")
    evidence = (
        f"It failed on {', '.join(kinds) or 'the courses'}, from {easiest.label.lower()}"
        + (f" ({'; '.join(why)})" if why else "")
        + "."
    )
    change = (
        "Train on uneven ground with a terrain curriculum. A policy that cannot see the ground "
        "(no height scan) can only feel its way: add a height scan to its observations for "
        "stairs and stepping stones."
    )
    return Advice(
        "terrain",
        "Uneven ground in training",
        evidence,
        change,
        {
            "mjlab": "the rough-terrain task (Mjlab-Velocity-Rough-...), with height_scan in "
            "the policy's observations",
            "Isaac Lab": "terrain_generator = ROUGH_TERRAINS_CFG, with a height_scanner in the "
            "observations",
            "legged_gym": "terrain.mesh_type = 'trimesh', curriculum = True, "
            "measure_heights = True",
        },
    )


def mass_from_runs(folder) -> float | None:
    """The robot's mass from a check-up folder's saved baseline run, for a ``checkup.json``
    written before it recorded the mass."""
    import json
    from pathlib import Path

    for place in (Path(folder) / "runs" / "baseline", Path(folder) / "baseline"):
        try:
            meta = json.loads((place / "robot_run.json").read_text("utf-8"))
            break
        except (OSError, ValueError):
            continue
    else:
        return None
    mass = (meta.get("provenance") or {}).get("mass_kg")
    return float(mass) if isinstance(mass, (int, float)) else None


def _commands(checkup: Checkup) -> Advice | None:
    """Turns, sidesteps, stops and speed changes it did not follow."""
    missed = [c for c in _conditions(checkup, "command_") if _failed(c)]
    if not missed:
        return None
    keys = {c.key.removeprefix("command_") for c in missed}
    wanted = []
    if keys & {"turn_left", "turn_right"}:
        wanted.append("turn rates (ang_vel_z) of at least ±0.5 rad/s")
    if keys & {"sidestep_left", "sidestep_right"}:
        wanted.append("sideways speeds (lin_vel_y)")
    if "speed_up" in keys:
        wanted.append("forward speeds (lin_vel_x) up to the speed asked")
    if "stop_and_go" in keys:
        wanted.append("zero commands for some robots, so standing still is trained")
    first = missed[0]
    evidence = "It did not do what it was told: " + "; ".join(
        (c.tracking.text if c.tracking is not None else c.label) for c in missed[:3]
    )
    return Advice(
        "commands",
        "Wider commands in training",
        evidence,
        "Train with " + ", ".join(wanted) + f". ({first.label} is the first it missed.)",
        {
            "mjlab": 'commands["twist"]: ranges lin_vel_x, lin_vel_y, ang_vel_z, and '
            "rel_standing_envs for standing still",
            "Isaac Lab": "commands.base_velocity: ranges lin_vel_x, lin_vel_y, ang_vel_z, and "
            "rel_standing_envs",
            "legged_gym": "commands.ranges: lin_vel_x, lin_vel_y, ang_vel_yaw (standing still is "
            "not built in: zero small commands in _resample_commands)",
        },
    )


def _sensors(checkup: Checkup) -> Advice | None:
    failing = next((c for c in _conditions(checkup, "sensors_") if _failed(c)), None)
    if failing is None:
        return None
    return Advice(
        "sensors",
        "Sensor noise in training",
        f"With {failing.label.lower()} it failed{_counted(failing)}.",
        "Train with noise on every sensor reading, a little stronger than what it failed with "
        "(a real IMU and encoders are noisy and slightly biased).",
        {
            "mjlab": "the policy observation group's enable_corruption = True, and each term's "
            "noise (Unoise ranges)",
            "Isaac Lab": "observations.policy.enable_corruption = True, and each term's noise "
            "(n_min, n_max)",
            "legged_gym": "noise.add_noise = True; raise noise.noise_level or noise.noise_scales",
        },
    )


def _motor_limits(checkup: Checkup) -> Advice | None:
    failing = next((c for c in _conditions(checkup, "motors_") if _failed(c)), None)
    if failing is None:
        return None
    # Only when it stood the same shove with ideal motors: then it is the motors' doing.
    row = next((r for r in checkup.shoves if f"{r.force_n:g} N shove" in failing.label), None)
    if row is not None and row.stayed_up < row.total:
        return None
    return Advice(
        "motors",
        "Real motor limits in training",
        f"It stood that shove with ideal motors but not with motors that lose torque as they "
        f"speed up{_counted(failing)}.",
        "Train with a DC motor model (torque falling to zero at the motor's top speed).",
        {
            "mjlab": "DcMotorActuatorCfg actuators with saturation_effort and velocity_limit",
            "Isaac Lab": "DCMotorCfg actuators with saturation_effort and velocity_limit",
            "legged_gym": "not built in: limit the torques by joint speed in _compute_torques",
        },
    )
