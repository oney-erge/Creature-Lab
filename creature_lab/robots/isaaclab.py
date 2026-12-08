"""Read an Isaac Lab training run: what its policy reads, how it drives the joints, and its file.

An Isaac Lab run (rsl_rl) keeps its settings in ``params/env.yaml`` and ``params/agent.yaml``,
its checkpoints as ``model_<iteration>.pt`` and, after ``play``, ``exported/policy.onnx`` and
``exported/policy.pt``. The exported ONNX carries no metadata, so everything a robot pack needs is
read from ``env.yaml`` instead: the observation terms and their scales, the action scale, the
default pose, the actuators' gains and torque limits, the physics step and decimation.

Two things are not in the files and are worked out here, said out loud in the draft:

- **The joint order.** Isaac Lab orders an articulation's joints breadth first through its tree
  (all hips, then all thighs, then all calves on a quadruped), not in the order a URDF or MJCF lists
  them (each leg in turn). The order is rebuilt from the MuJoCo model's own tree.
- **Regular expressions.** Joint values are given per pattern (``.*_thigh_joint: 0.8``); each
  joint takes the value of the first pattern that matches its whole name.

The YAML is read with a safe loader: the Python tags Isaac Lab writes (``!!python/tuple``,
``!!python/object/apply:builtins.slice``) become plain lists or None; nothing is constructed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from creature_lab.robots.pack import PackError

#: Isaac Lab observation functions and the pack term each one is.
_TERMS = {
    "base_lin_vel": "base_lin_vel",
    "base_ang_vel": "base_ang_vel",
    "projected_gravity": "projected_gravity",
    "generated_commands": "command",
    "joint_pos_rel": "joint_pos",
    "joint_vel_rel": "joint_vel",
    "last_action": "last_action",
}
#: Keys of an observation group that are settings, not terms.
_GROUP_SETTINGS = {
    "concatenate_terms",
    "enable_corruption",
    "history_length",
    "flatten_history_dim",
    "concatenate_dim",
}


def _loader():
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def as_list(loader, node):
        return loader.construct_sequence(node, deep=True)

    def nothing(loader, suffix, node):  # any other python object: never built
        return None

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", as_list)
    Loader.add_multi_constructor("tag:yaml.org,2002:python/", nothing)
    return Loader


def read_yaml(path: Path) -> dict:
    """A YAML file Isaac Lab wrote, as plain dicts and lists."""
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - the robots extra installs it
        raise PackError(["reading an Isaac Lab run needs PyYAML: pip install pyyaml"]) from error
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_loader())  # noqa: S506
    except (OSError, yaml.YAMLError) as error:
        raise PackError([f"{Path(path).name} could not be read: {error}"]) from error
    if not isinstance(data, dict):
        raise PackError([f"{Path(path).name} is not an Isaac Lab settings file"])
    return data


@dataclass
class IsaacLabRun:
    """What a pack needs from an Isaac Lab run."""

    folder: Path
    policy: Path | None
    #: Physics step and control step, in seconds.
    physics_dt: float
    control_dt: float
    #: (pack term, its scale, other settings) in the order the policy reads them; None scale is 1.
    observation: list[tuple[str, Any, dict]]
    #: Why the observation cannot be wired, if it cannot (an unknown term, history, clipping...).
    unsupported: list[str]
    #: Per-joint values by pattern: default angle, stiffness, damping, torque limit, action scale.
    default_pos: dict[str, float]
    stiffness: dict[str, float]
    damping: dict[str, float]
    effort_limit: dict[str, float]
    velocity_limit: dict[str, float]
    action_scale: float | dict[str, float]
    command: float
    activation: str | None
    #: Things the draft states: the actuator model left out, delays, noise...
    notes: list[str] = field(default_factory=list)


def find_run(path: Path) -> Path:
    """The run folder: ``path`` itself, or the folder above ``params/`` or ``exported/``."""
    path = Path(path).expanduser().resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, path.parent):
        if (candidate / "params" / "env.yaml").is_file():
            return candidate
    raise PackError(
        [
            f"no params/env.yaml in {path}: point at the Isaac Lab run folder "
            "(logs/rsl_rl/<experiment>/<date>), which holds params/ and the checkpoints"
        ]
    )


def run_policy(run: Path) -> Path | None:
    """The policy to use from a run: the exported ONNX, else the exported TorchScript, else the
    newest ``model_<iteration>.pt``."""
    for name in ("exported/policy.onnx", "exported/policy.pt", "exported/policy.jit"):
        if (run / name).is_file():
            return run / name
    checkpoints = [
        (int(match.group(1)), path)
        for path in run.glob("model_*.pt")
        if (match := re.fullmatch(r"model_(\d+)\.pt", path.name))
    ]
    if checkpoints:
        return max(checkpoints)[1]
    named = sorted(run.glob("model_*.pt"))  # model_8k.pt and other spellings
    return named[-1] if named else None


def _per_pattern(value: Any) -> dict[str, float] | None:
    """A number for every joint (``{".*": x}``), or a pattern -> number mapping."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return {".*": float(value)}
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items() if isinstance(v, (int, float))}
    return None


def read_run(path: Path) -> IsaacLabRun:
    """Read an Isaac Lab run folder (see the module's notes)."""
    run = find_run(path)
    env = read_yaml(run / "params" / "env.yaml")
    agent = (
        read_yaml(run / "params" / "agent.yaml")
        if (run / "params" / "agent.yaml").is_file()
        else {}
    )
    notes: list[str] = []
    unsupported: list[str] = []

    sim = env.get("sim") or {}
    physics_dt = float(sim.get("dt", 0.005))
    control_dt = physics_dt * int(env.get("decimation", 4))

    robot = ((env.get("scene") or {}).get("robot")) or {}
    init = robot.get("init_state") or {}
    default_pos = _per_pattern(init.get("joint_pos")) or {".*": 0.0}

    stiffness: dict[str, float] = {}
    damping: dict[str, float] = {}
    effort: dict[str, float] = {}
    speed: dict[str, float] = {}
    for name, group in (robot.get("actuators") or {}).items():
        if not isinstance(group, dict):
            continue
        kind = str(group.get("class_type", "")).rsplit(":", 1)[-1]
        patterns = group.get("joint_names_expr") or [".*"]
        for key, target in (
            ("stiffness", stiffness),
            ("damping", damping),
            ("effort_limit", effort),
            ("velocity_limit", speed),
        ):
            values = _per_pattern(group.get(key))
            if values is None:
                continue
            for pattern in patterns:
                for sub, number in values.items():
                    # A group's value applies to the joints both its patterns match.
                    target[pattern if sub == ".*" else sub] = number
        if kind in ("ActuatorNetLSTM", "ActuatorNetMLP"):
            unsupported.append(
                f"actuator group {name} is a learned actuator network ({kind}); robot packs "
                "drive joints with PD gains"
            )
        elif kind == "DCMotor":
            notes.append(
                f"actuator group {name} is a DCMotor: its torque-speed curve is not modelled, "
                "only its torque limit"
            )
        elif kind.startswith("Delayed"):
            low, high = group.get("min_delay", 0), group.get("max_delay", 0)
            notes.append(
                f"actuator group {name} delays commands {low} to {high} physics steps in "
                "training; Creature Lab sends them at once (the check-up's late-command tests "
                "add delays)"
            )

    group = ((env.get("observations") or {}).get("policy")) or {}
    observation: list[tuple[str, Any, dict]] = []
    group_history = int(group.get("history_length") or 0)
    if group_history and group.get("flatten_history_dim") is False:
        unsupported.append("the policy reads its history as a separate dimension, not flattened")
    scene = env.get("scene") or {}
    if (agent.get("policy") or {}).get("history_length"):
        unsupported.append(
            f"the policy stacks {agent['policy']['history_length']} past observations "
            "(agent.yaml history_length)"
        )
    for name, term in group.items():
        if name in _GROUP_SETTINGS or term is None or not isinstance(term, dict):
            continue
        func = str(term.get("func", "")).rsplit(":", 1)[-1]
        history = group_history or int(term.get("history_length") or 0) or 1
        clip = term.get("clip")
        extra: dict[str, Any] = {"history": history} if history > 1 else {}
        if clip is not None:
            extra["clip"] = [float(clip[0]), float(clip[1])]
        if term.get("modifiers"):
            unsupported.append(f"observation {name} has modifiers, which packs cannot apply")
        if func == "height_scan":
            scan = _height_scan(term, scene, name, unsupported)
            if scan is not None:
                observation.append(("height_scan", term.get("scale"), {**scan, **extra}))
            continue
        mapped = _TERMS.get(func)
        if mapped is None:
            unsupported.append(f"observation {name} ({term.get('func')}) has no robot-pack term")
            continue
        observation.append((mapped, term.get("scale"), extra))

    actions = (env.get("actions") or {}).get("joint_pos") or {}
    kind = str(actions.get("class_type", "")).rsplit(":", 1)[-1]
    if kind != "JointPositionAction":
        unsupported.append(f"the action is {kind or 'not a joint position'}; packs set positions")
    if actions.get("use_default_offset") is False:
        unsupported.append("the action is not added to the default pose (use_default_offset)")
    scale = actions.get("scale", 1.0)
    action_scale = _per_pattern(scale) if isinstance(scale, dict) else float(scale)

    ranges = ((((env.get("commands") or {}).get("base_velocity")) or {}).get("ranges")) or {}
    high = (ranges.get("lin_vel_x") or [0.0, 1.0])[-1]
    command = round(min(0.5, float(high)), 3) if high else 0.5

    activation = (agent.get("policy") or {}).get("activation")
    return IsaacLabRun(
        folder=run,
        policy=run_policy(run),
        physics_dt=physics_dt,
        control_dt=control_dt,
        observation=observation,
        unsupported=unsupported,
        default_pos=default_pos,
        stiffness=stiffness,
        damping=damping,
        effort_limit=effort,
        velocity_limit=speed,
        action_scale=action_scale if action_scale is not None else 1.0,
        command=command,
        activation=activation,
        notes=notes,
    )


def value_for(joint: str, values: dict[str, float]) -> float | None:
    """The value of the first pattern that matches the whole joint name."""
    for pattern, value in values.items():
        if re.fullmatch(pattern, joint):
            return value
    return None


def breadth_first_joints(model: Any) -> list[str]:
    """The model's actuated joints in Isaac Lab's order: breadth first through the body tree,
    children in the order the file lists them."""
    import mujoco

    actuated = {
        int(model.actuator_trnid[a, 0])
        for a in range(model.nu)
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
    }
    children: dict[int, list[int]] = {}
    for body in range(1, model.nbody):
        children.setdefault(int(model.body_parentid[body]), []).append(body)
    order: list[str] = []
    queue = list(children.get(0, []))
    while queue:
        body = queue.pop(0)
        start, count = int(model.body_jntadr[body]), int(model.body_jntnum[body])
        for joint in range(start, start + count) if start >= 0 else ():
            if joint in actuated:
                order.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint))
        queue.extend(children.get(body, []))
    return order


def _height_scan(term: dict, scene: dict, name: str, unsupported: list[str]) -> dict | None:
    """Isaac Lab's ``height_scan``: a ray caster's grid, read as the body's height above the
    ground minus ``offset`` (0.5 m by default). The grid comes from the sensor's pattern."""
    params = term.get("params") or {}
    sensor_name = ((params.get("sensor_cfg") or {}).get("name")) or "height_scanner"
    sensor = scene.get(sensor_name) or {}
    pattern = sensor.get("pattern_cfg") or {}
    if "grid_pattern" not in str(pattern.get("func", "")):
        unsupported.append(f"observation {name} reads a {pattern.get('func')} pattern, not a grid")
        return None
    if str(pattern.get("ordering", "xy")) != "xy":
        unsupported.append(f"observation {name}'s grid is ordered {pattern.get('ordering')}")
        return None
    size = pattern.get("size") or [1.6, 1.0]
    body = str(sensor.get("prim_path", "")).rsplit("/", 1)[-1] or None
    offset = params.get("offset", 0.5)
    return {
        "grid_m": [float(size[0]), float(size[1])],
        "spacing_m": float(pattern.get("resolution", 0.1)),
        "max_distance_m": 5.0,
        "offset": float(offset),
        "body": body,
    }
