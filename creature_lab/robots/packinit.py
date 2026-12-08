"""Draft a ``robot.toml`` for a model and its policies from what they already say.

A policy exported from mjlab (or Pollen Robotics' Microduck policies) carries its joint order,
gains, default pose, action scales and observation layout as ONNX metadata, and a MuJoCo model
knows its trunk, mass, sensors and physics step. This reads both and writes the draft; what only a
person knows (who made the robot, its license, how fast it walks) is left as ``TODO`` for them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from creature_lab.robots.pack import PACK_FILE, PackError

_DEFAULT_COMMAND = 0.5
_DEFAULT_GAIT_S = 0.8


@dataclass
class Metadata:
    """What a policy file says about itself (empty for a file that says nothing)."""

    joint_names: list[str]
    default_pos: list[float]
    stiffness: list[float]
    damping: list[float]
    action_scale: list[float]
    observation_names: list[str]
    observation_scales: list[float | list[float]]
    history: list[int]
    obs_len: int | None
    action_len: int | None


def _numbers(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def read_policy(path: Path) -> Metadata:
    """The metadata of an ``.onnx`` policy; an ``.npz`` policy has none."""
    empty = Metadata([], [], [], [], [], [], [], [], None, None)
    if path.suffix.lower() != ".onnx":
        return empty
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    meta = session.get_modelmeta().custom_metadata_map
    obs_shape = session.get_inputs()[0].shape
    act_shape = session.get_outputs()[0].shape

    def width(shape: list) -> int | None:
        return int(shape[-1]) if shape and isinstance(shape[-1], int) else None

    scales: list[float | list[float]] = []
    for entry in meta.get("observation_terms_scale", "").split(","):
        if not entry.strip():
            continue
        values = [float(v) for v in entry.split(";")]
        scales.append(values[0] if len(values) == 1 else values)
    return Metadata(
        joint_names=[n for n in meta.get("joint_names", "").split(",") if n],
        default_pos=_numbers(meta.get("default_joint_pos", "")),
        stiffness=_numbers(meta.get("joint_stiffness", "")),
        damping=_numbers(meta.get("joint_damping", "")),
        action_scale=_numbers(meta.get("action_scale", "")),
        observation_names=[n for n in meta.get("observation_names", "").split(",") if n],
        observation_scales=scales,
        history=[
            int(float(v)) for v in meta.get("observation_terms_history_length", "").split(",") if v
        ],
        obs_len=width(obs_shape),
        action_len=width(act_shape),
    )


def find_exported_policy(run: Path) -> Path:
    """The newest policy in a training run's folder, looking up to two folders down: an exported
    ``.onnx`` (mjlab writes ``<run>.onnx`` beside its checkpoints) or ``.npz``, else a PyTorch
    ``.pt`` (legged_gym's ``exported/policies/policy_1.pt``, or the newest rsl_rl checkpoint,
    ``model_1500.pt``)."""
    run = Path(run).expanduser()
    if not run.is_dir():
        raise ValueError(f"{run} is not a folder")
    found: list[Path] = []
    for suffix in (".onnx", ".npz", ".pt"):
        found = [
            path
            for pattern in (f"*{suffix}", f"*/*{suffix}", f"*/*/*{suffix}")
            for path in run.glob(pattern)
            if path.is_file()
        ]
        if found:
            break
    if not found:
        raise ValueError(
            f"no policy (.onnx, .npz or .pt) in {run}: is it the run's folder? (legged_gym and "
            "Isaac Lab write model_<iteration>.pt there, mjlab an .onnx when training ends)"
        )
    return max(found, key=lambda path: (path.stat().st_mtime, _iteration(path)))


def _iteration(path: Path) -> int:
    """``model_1500.pt`` -> 1500, so the latest checkpoint wins a tie in modification time."""
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else -1


def robot_model(models: list[Path]) -> Path | None:
    """The robot's own file among MuJoCo files where a scene includes it (unitree_rl_gym's
    ``scene.xml`` includes ``g1_12dof.xml`` and adds a floor, which a pack must not have)."""
    import xml.etree.ElementTree as ElementTree

    included: set[Path] = set()
    for path in models:
        try:
            root = ElementTree.parse(path).getroot()
        except (ElementTree.ParseError, OSError):
            continue
        for include in root.iter("include"):
            name = include.get("file")
            if name:
                included.add((path.parent / name).resolve())
    robots = [path for path in models if path.resolve() in included]
    return robots[0] if len(robots) == 1 else None


@dataclass
class DeployConfig:
    """A unitree_rl_gym ``deploy/deploy_mujoco/configs/<robot>.yaml``: gains, default pose,
    scales and sizes, and where its MuJoCo model and policy are."""

    path: Path
    model: Path | None
    policy: Path | None
    kps: list[float]
    kds: list[float]
    default_angles: list[float]
    action_scale: float
    ang_vel_scale: float
    dof_pos_scale: float
    dof_vel_scale: float
    cmd_scale: list[float]
    command: float
    num_obs: int
    num_actions: int
    physics_dt: float
    control_dt: float


def read_deploy_config(path: Path) -> DeployConfig:
    """Read a unitree_rl_gym deploy config. ``{LEGGED_GYM_ROOT_DIR}`` in its paths is the
    repository the config sits in (``deploy/deploy_mujoco/configs/`` is three folders down)."""
    path = Path(path).expanduser().resolve()
    try:
        data = _flat_yaml(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PackError([f"{path.name} could not be read: {error}"]) from error
    if not isinstance(data, dict):
        raise PackError([f"{path.name} is not a deploy config (a YAML mapping)"])
    wanted = ("kps", "kds", "default_angles", "num_obs", "num_actions")
    absent = [name for name in wanted if name not in data]
    if absent:
        raise PackError(
            [f"{path.name} has no {', '.join(absent)}: not a unitree_rl_gym deploy_mujoco config"]
        )
    root = path.parents[3] if len(path.parents) > 3 else path.parent

    def where(key: str) -> Path | None:
        text = data.get(key)
        if not isinstance(text, str):
            return None
        return Path(text.replace("{LEGGED_GYM_ROOT_DIR}", str(root))).expanduser()

    def numbers(key: str, size: int) -> list[float]:
        values = [float(v) for v in data.get(key) or []]
        if len(values) != size:
            raise PackError([f"{path.name}: {key} has {len(values)} numbers, not {size}"])
        return values

    actions = int(data["num_actions"])
    sim_dt = float(data.get("simulation_dt", 0.002))
    command = data.get("cmd_init") or [0.5, 0.0, 0.0]
    return DeployConfig(
        path=path,
        model=where("xml_path"),
        policy=where("policy_path"),
        kps=numbers("kps", actions),
        kds=numbers("kds", actions),
        default_angles=numbers("default_angles", actions),
        action_scale=float(data.get("action_scale", 0.25)),
        ang_vel_scale=float(data.get("ang_vel_scale", 0.25)),
        dof_pos_scale=float(data.get("dof_pos_scale", 1.0)),
        dof_vel_scale=float(data.get("dof_vel_scale", 0.05)),
        cmd_scale=[float(v) for v in data.get("cmd_scale", [2.0, 2.0, 0.25])],
        command=float(command[0]),
        num_obs=int(data["num_obs"]),
        num_actions=actions,
        physics_dt=sim_dt,
        control_dt=sim_dt * int(data.get("control_decimation", 10)),
    )


def _flat_yaml(text: str) -> dict[str, Any]:
    """A flat YAML mapping, as unitree_rl_gym's deploy configs are written: ``key: value`` lines,
    where a value is a number, a quoted or bare string, or a ``[...]`` list that may run over
    several lines. Comments start with ``#``. (No YAML library is needed for this.)"""
    import json

    out: dict[str, Any] = {}
    pending: tuple[str, str] | None = None
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$|^#.*$", "", raw).rstrip()
        if pending is not None:
            key, value = pending[0], f"{pending[1]} {line.strip()}"
        elif not line.strip():
            continue
        else:
            match = re.match(r"^([A-Za-z_][\w]*)\s*:\s*(.*)$", line)
            if match is None:
                raise ValueError(f"cannot read the line {raw.strip()!r}")
            key, value = match.group(1), match.group(2).strip()
        if value.count("[") > value.count("]"):
            pending = (key, value)
            continue
        pending = None
        out[key] = _yaml_value(value, json)
    if pending is not None:
        raise ValueError(f"{pending[0]}: a list with no closing ]")
    return out


def _yaml_value(value: str, json: Any) -> Any:
    if value.startswith("["):
        return [_yaml_value(part.strip(), json) for part in value[1:-1].split(",") if part.strip()]
    if value[:1] in "\"'" and value[-1:] == value[:1]:
        return value[1:-1]
    try:
        return json.loads(value.lower() if value.lower() in ("true", "false") else value)
    except ValueError:
        return value


def _deploy_observation_lines(config: DeployConfig, todo: list[str]) -> list[str]:
    """The observation layout unitree_rl_gym's ``deploy_mujoco.py`` builds, chosen by size:
    ``9 + 3n + 2`` (angular velocity, gravity, command, joints, velocities, last action, a stride
    clock), ``9 + 3n`` (no clock) or ``12 + 3n`` (legged_gym's, which starts with the trunk's
    velocity)."""
    n = config.num_actions
    terms: list[tuple[str, list[str]]] = []
    if config.num_obs in (9 + 3 * n + 2, 9 + 3 * n):
        pass
    elif config.num_obs == 12 + 3 * n:
        terms.append(("base_lin_vel", ["scale = 2"]))
        todo.append("base_lin_vel scale 2 is legged_gym's default (obs_scales.lin_vel); check it")
    else:
        todo.append(
            f"list the observation terms: {config.num_obs} numbers is not one of the layouts "
            f"unitree_rl_gym's deploy_mujoco.py builds for {n} joints ({9 + 3 * n + 2}, "
            f"{9 + 3 * n} or {12 + 3 * n})"
        )
        return [
            "# TODO: [[observation]] entries, one per term, in the order the policy was trained on"
        ]
    terms += [
        ("base_ang_vel", [f"scale = {_fmt(config.ang_vel_scale)}"]),
        ("projected_gravity", []),
        ("command", [f"scale = [{', '.join(_fmt(v) for v in config.cmd_scale)}]"]),
        (
            "joint_pos",
            [] if config.dof_pos_scale == 1 else [f"scale = {_fmt(config.dof_pos_scale)}"],
        ),
        ("joint_vel", [f"scale = {_fmt(config.dof_vel_scale)}"]),
        ("last_action", []),
    ]
    if config.num_obs == 9 + 3 * n + 2:
        terms.append(("gait_phase", [f"period_s = {_DEFAULT_GAIT_S}"]))
        todo.append(
            f"gait_phase period_s = {_DEFAULT_GAIT_S} is deploy_mujoco.py's stride clock "
            "(not in the config); change it if your policy was trained with another"
        )
    out: list[str] = []
    for term, extra in terms:
        out += ["[[observation]]", f'term = "{term}"', *extra, ""]
    return out[:-1]


def _fmt(value: float) -> str:
    return f"{float(value):.6g}"


#: mjlab names a run, and its exported policy, "<date>_<time>_<run name>".
_RUN_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-\d{2}_?")


def _policy_name(stem: str) -> tuple[str, str]:
    """A policy's key and title from its file name: an mjlab export is named by its run
    ("2026-12-06_23-54-09_chart" is "chart", "Chart policy (run 2026-12-06 23:54)")."""
    stamp = _RUN_STAMP.match(stem)
    if stamp is None:
        return _slug(stem), stem.replace("_", " ").replace("-", " ").capitalize()
    name = stem[stamp.end() :] or "trained"
    when = f"{stamp.group(1)} {stamp.group(2)}:{stamp.group(3)}"
    words = name.replace("_", " ").replace("-", " ")
    return _slug(name), f"{words[:1].upper()}{words[1:]} policy (run {when})"


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug if re.match(r"^[a-z]", slug) else f"robot_{slug}"


def _sensor(model: Any, *needles: str) -> str | None:
    """The model's sensor whose name holds one of ``needles`` (a name with 'imu' wins)."""
    import mujoco

    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or "" for i in range(model.nsensor)
    ]
    found = [n for n in names if any(needle in n.lower() for needle in needles)]
    found.sort(key=lambda n: "imu" not in n.lower())
    return found[0] if found else None


def _height_cm(model: Any, data: Any) -> int:
    """Standing height from the bounding boxes of the model's geoms at its resting pose."""
    import mujoco

    mujoco.mj_forward(model, data)
    low, high = np.inf, -np.inf
    for geom in range(model.ngeom):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        centre = model.geom_aabb[geom, :3]
        half = model.geom_aabb[geom, 3:]
        corners = np.array(
            [
                centre + half * np.array([sx, sy, sz])
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ]
        )
        world = corners @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        low, high = min(low, world[:, 2].min()), max(high, world[:, 2].max())
    return max(int(round((high - low) * 100)), 1)


def draft_pack(
    model_path: Path,
    policy_paths: list[Path],
    *,
    key: str | None = None,
    title: str | None = None,
    deploy: DeployConfig | None = None,
    isaaclab: Any = None,
) -> str:
    """The text of a draft ``robot.toml`` for ``model_path`` and its policies. A unitree_rl_gym
    ``deploy`` config gives the gains, default pose, scales and observation layout; so does an
    Isaac Lab run (``isaaclab``, from ``isaaclab.read_run``), with the joints in Isaac Lab's
    breadth-first order.

    Paths in the file are written relative to the model's folder, so the model and the policies
    must sit in (or below) the folder the file is saved in.
    """
    import mujoco

    folder = model_path.parent
    try:
        model = mujoco.MjModel.from_xml_path(str(model_path))
    except Exception as error:
        raise PackError([f"MuJoCo could not load {model_path.name}: {error}"]) from error
    data = mujoco.MjData(model)

    root = next(
        (
            body
            for body in range(1, model.nbody)
            if model.body_jntadr[body] >= 0
            and model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE
        ),
        None,
    )
    if root is None:
        raise PackError(["the model has no body with a free joint: the robot would be bolted down"])
    trunk = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root)

    metas = [read_policy(path) for path in policy_paths]
    meta = next((m for m in metas if m.joint_names), metas[0] if metas else None)
    actuated = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0]))
        for a in range(model.nu)
    ]
    ordered = meta.joint_names if meta and meta.joint_names else actuated
    todo: list[str] = []
    if deploy is None and not (meta and meta.joint_names):
        todo.append("joints follow the model's actuator order; reorder them to your policy's order")

    # How the model's actuators work: position servos hold their own gains.
    servo = model.nu > 0 and bool(
        np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        and np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
    )
    actuator = "position" if servo else "pd"
    if isaaclab is not None:
        if isaaclab.unsupported:
            raise PackError(
                [
                    f"Creature Lab cannot run this policy yet: {line}"
                    for line in isaaclab.unsupported
                ]
            )
        actuator = "pd"  # Isaac Lab's actuators are PD loops; the model's servos become motors
        from creature_lab.robots.isaaclab import breadth_first_joints

        ordered = breadth_first_joints(model)
        todo = [item for item in todo if not item.startswith("joints follow")]
    if deploy is not None:
        actuator = "pd"  # deploy_mujoco.py computes the torque from kps and kds itself
        if len(actuated) != deploy.num_actions:
            raise PackError(
                [
                    f"{model_path.name} has {len(actuated)} motors and {deploy.path.name} "
                    f"{deploy.num_actions} actions: is it the model the config names?"
                ]
            )

    lines = [
        "# Draft written by `creature-lab robots init`. Fix every line that says TODO, then run:",
        "#   creature-lab robots validate .",
        'schema_id = "creature-lab.robot-pack/1"',
        f'key = "{key or _slug(folder.resolve().name)}"',
        f'title = "{title or folder.resolve().name.replace("_", " ").replace("-", " ").title()}"',
        'maker = "TODO: who made the robot"',
        'summary = "TODO: one sentence about the robot"',
        f"height_cm = {_height_cm(model, data)}",
        f"mass_kg = {_fmt(model.body_subtreemass[root])}",
        "",
        f'model = "{model_path.name}"',
        f'trunk = "{trunk}"',
        "physics_dt = "
        + _fmt(
            deploy.physics_dt if deploy else isaaclab.physics_dt if isaaclab else model.opt.timestep
        ),
        f'actuator = "{actuator}"',
    ]
    run_dt = deploy.control_dt if deploy else isaaclab.control_dt if isaaclab else None
    if isaaclab is not None and abs(isaaclab.control_dt - 0.02) > 1e-9:
        todo.append(
            f"the policy runs every {isaaclab.control_dt * 1000:g} ms in training; Creature Lab "
            "controls every 20 ms (50 Hz)"
        )
    if deploy is not None and run_dt is not None and abs(deploy.control_dt - 0.02) > 1e-9:
        todo.append(
            f"the policy runs every {deploy.control_dt * 1000:g} ms in {deploy.path.name}; "
            "Creature Lab controls every 20 ms (50 Hz)"
        )
    if isaaclab is not None and isinstance(isaaclab.action_scale, dict):
        from creature_lab.robots.isaaclab import value_for

        scales = [value_for(name, isaaclab.action_scale) or 1.0 for name in ordered]
    elif isaaclab is not None:
        scales = [float(isaaclab.action_scale)]
    else:
        scales = [deploy.action_scale] if deploy else meta.action_scale if meta else []
    # One number for every joint is written once; different ones go on their joints.
    per_joint_scale = len(scales) == len(ordered) > 1 and len(set(scales)) > 1
    joint_scales = scales if per_joint_scale else []
    if scales and not per_joint_scale:
        lines.append(f"action_scale = {_fmt(scales[0])}")
    elif not per_joint_scale:
        lines.append("action_scale = 0.25  # TODO: target pose = default + action x this")
    if deploy is not None or isaaclab is not None:
        command = deploy.command if deploy else isaaclab.command
        lines += [f"walk_command = {_fmt(command)}"]
        lines += (
            [f"gait_period_s = {_DEFAULT_GAIT_S}"]
            if deploy
            else [f"gait_period_s = {_DEFAULT_GAIT_S}  # TODO: seconds per stride"]
        )
    else:
        lines += [
            f"walk_command = {_DEFAULT_COMMAND}"
            "  # TODO: the forward speed the policy was trained for",
            f"gait_period_s = {_DEFAULT_GAIT_S}  # TODO: seconds per stride",
        ]
    key_z = None
    if model.nkey > 0:
        root_q = int(model.jnt_qposadr[model.body_jntadr[root]])
        key_z = float(model.key_qpos[0][root_q + 2])
        if abs(key_z - float(model.qpos0[root_q + 2])) > 1e-6:
            lines.append(f"spawn_height_m = {_fmt(key_z)}")
    lines += [
        "",
        "[license]",
        'notice = "TODO: where the model and the policy come from, and under what license"',
        'credit = "TODO: one line printed on every report and video"',
        "non_commercial = false",
        "",
        "# Every actuated joint, in the order the policy outputs its actions.",
        "[joints]",
    ]
    qpos_default = {
        name: float(
            model.qpos0[
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            ]
        )
        for name in ordered
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    }
    for index, name in enumerate(ordered):
        if isaaclab is not None:
            from creature_lab.robots.isaaclab import value_for

            found = value_for(name, isaaclab.default_pos)
            if found is None:
                todo.append(f"{name}: no default angle in the run matches this joint")
            default = found if found is not None else 0.0
        else:
            default = (
                deploy.default_angles[index]
                if deploy
                else meta.default_pos[index]
                if meta and meta.default_pos
                else qpos_default.get(name, 0.0)
            )
        fields = [f"default = {_fmt(default)}"]
        if actuator == "pd":
            if isaaclab is not None:
                kp = value_for(name, isaaclab.stiffness)
                kd = value_for(name, isaaclab.damping)
                limit = value_for(name, isaaclab.effort_limit)
                if kp is None or kd is None:
                    todo.append(f"{name}: no actuator group in the run matches this joint")
                fields += [f"kp = {_fmt(kp or 0.0)}", f"kd = {_fmt(kd or 0.0)}"]
                if limit is not None:
                    fields.append(f"torque_limit = {_fmt(limit)}")
                top_speed = value_for(name, isaaclab.velocity_limit)
                if top_speed is not None:
                    fields.append(f"velocity_limit = {_fmt(top_speed)}")
            elif deploy is not None:
                fields += [f"kp = {_fmt(deploy.kps[index])}", f"kd = {_fmt(deploy.kds[index])}"]
            elif meta and meta.stiffness and meta.damping:
                fields += [
                    f"kp = {_fmt(meta.stiffness[index])}",
                    f"kd = {_fmt(meta.damping[index])}",
                ]
            else:
                todo.append(f"{name}: kp and kd are not in the policy; add your training gains")
        if joint_scales:
            fields.append(f"action_scale = {_fmt(joint_scales[index])}")
        lines.append(f"{name} = {{ {', '.join(fields)} }}")

    lines += ["", "# How the policy's input is put together, in order."]
    if isaaclab is not None:
        lines += _isaaclab_observation_lines(isaaclab, model)
    elif deploy is not None:
        lines += _deploy_observation_lines(deploy, todo)
    elif meta and meta.observation_names:
        lines += _observation_lines(model, meta, len(ordered), todo)
    else:
        todo.append("list the policy's observation terms (see docs/ROBOT_PACKS.md)")
        lines.append(
            "# TODO: [[observation]] entries, one per term, in the order the policy was trained on"
        )

    for path in policy_paths:
        relative = path.relative_to(folder).as_posix()
        stem, title = _policy_name(path.stem)
        lines += [
            "",
            "[[policies]]",
            f'key = "{stem}"',
            f'title = "{title}"',
            (
                f'summary = "Trained with unitree_rl_gym; settings from {deploy.path.name}."'
                if deploy
                else f'summary = "Trained with Isaac Lab (run {isaaclab.folder.name})."'
                if isaaclab
                else 'summary = "TODO: how this policy was trained"'
            ),
            f'file = "{relative}"',
        ]
    if isaaclab is not None:
        spawn = _standing_spawn(model, data, root, ordered, lines)
        if spawn is not None:
            at = next(i for i, line in enumerate(lines) if line.startswith("gait_period_s"))
            lines.insert(at + 1, f"spawn_height_m = {_fmt(spawn)}")
        lines += ["", "# From the Isaac Lab run:"] + [f"#  - {note}" for note in isaaclab.notes]
        lines.append(
            "#  - joints are in Isaac Lab's order (breadth first through the robot's tree); "
            "if the policy will not walk, `creature-lab robots doctor` tries the model's order"
        )
    if todo:
        lines += ["", "# Still to do:"] + [f"#  - {item}" for item in todo]
    return "\n".join(lines) + "\n"


def _isaaclab_observation_lines(run: Any, model: Any = None) -> list[str]:
    out: list[str] = []
    for term, scale, extra in run.observation:
        out += ["[[observation]]", f'term = "{term}"']
        if scale is not None and scale != 1 and scale != [1.0] * 3:
            out.append(
                f"scale = {[float(v) for v in scale] if isinstance(scale, list) else _fmt(scale)}"
            )
        for key in ("grid_m", "spacing_m", "max_distance_m", "offset", "clip", "history", "body"):
            if key not in extra or extra[key] is None:
                continue
            value = extra[key]
            if key == "body":
                import mujoco

                if model is None or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, value) < 0:
                    continue  # not in this model: the grid follows the trunk
                out.append(f'body = "{value}"')
            elif isinstance(value, list):
                out.append(f"{key} = [{', '.join(_fmt(v) for v in value)}]")
            else:
                out.append(f"{key} = {_fmt(value)}")
        out.append("")
    return out[:-1]


def _standing_spawn(model: Any, data: Any, root: int, joints: list[str], lines: list[str]):
    """The trunk height at which the default pose written above just touches the floor, so the
    robot starts standing in the pose it was trained in rather than dropping or sinking."""
    import mujoco

    defaults = {}
    for line in lines:
        match = re.match(r"^(\S+) = \{ default = ([-0-9.e]+)", line)
        if match:
            defaults[match.group(1)] = float(match.group(2))
    data.qpos[:] = model.qpos0
    for name in joints:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint >= 0 and name in defaults:
            data.qpos[model.jnt_qposadr[joint]] = defaults[name]
    mujoco.mj_forward(model, data)
    lowest = np.inf
    for geom in range(model.ngeom):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[geom] == 0:
            continue
        if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
            continue  # visual only
        centre = model.geom_aabb[geom, :3]
        half = model.geom_aabb[geom, 3:]
        corners = np.array(
            [centre + half * np.array([x, y, z]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        )
        world = corners @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        lowest = min(lowest, float(world[:, 2].min()))
    if not np.isfinite(lowest):
        return None
    root_q = int(model.jnt_qposadr[model.body_jntadr[root]])
    return round(float(data.qpos[root_q + 2]) - lowest + 0.005, 4)


def _observation_lines(model: Any, meta: Metadata, joints: int, todo: list[str]) -> list[str]:
    """``[[observation]]`` entries for the terms the policy names."""

    fixed = {
        "base_lin_vel": 3,
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "joint_pos": joints,
        "joint_vel": joints,
        "actions": joints,
    }
    known = {"command", *fixed}
    unknown = [name for name in meta.observation_names if name not in known]
    if unknown:
        raise PackError(
            [f"the policy observes {', '.join(unknown)}, which robot packs cannot provide yet"]
        )

    def steps_of(index: int) -> int:
        # mjlab writes 0 for a term with no history: that is one step.
        return max(1, meta.history[index]) if index < len(meta.history) else 1

    rest = (meta.obs_len or 0) - sum(
        fixed[name] * steps_of(i) for i, name in enumerate(meta.observation_names) if name in fixed
    )
    command_steps = next(
        (steps_of(i) for i, name in enumerate(meta.observation_names) if name == "command"), 1
    )
    command_size = rest // max(command_steps, 1)
    out: list[str] = []
    for index, name in enumerate(meta.observation_names):
        scale = meta.observation_scales[index] if index < len(meta.observation_scales) else 1.0
        out.append("[[observation]]")
        if name in ("base_lin_vel", "base_ang_vel"):
            sensor = _sensor(
                model, *(("lin_vel", "velocimeter") if "lin" in name else ("ang_vel", "gyro"))
            )
            if sensor:
                out += ['term = "sensor"', f'sensor = "{sensor}"']
            else:
                out.append(f'term = "{name}"')
                todo.append(
                    f"{name}: the model has no matching sensor, so it is computed from the trunk"
                )
        elif name == "actions":
            out.append('term = "last_action"')
        else:
            out.append(f'term = "{name}"')
        if name == "command" and command_size not in (0, 3):
            out.append(f"size = {command_size}")
        steps = steps_of(index)
        if steps > 1:
            out.append(f"history = {steps}")
        if scale not in (1.0, [1.0] * 3):
            out.append(f"scale = {scale if isinstance(scale, list) else _fmt(scale)}")
        out.append("")
    return out[:-1]


def write_draft(folder: Path, text: str, *, force: bool = False) -> Path:
    """Save the draft as ``robot.toml`` in ``folder`` (never over an existing file by accident)."""
    target = folder / PACK_FILE
    if target.exists() and not force:
        raise PackError([f"{target} already exists; use --force to replace it"])
    target.write_text(text, encoding="utf-8", newline="\n")
    return target
