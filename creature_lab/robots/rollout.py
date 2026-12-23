"""Shared MuJoCo rollout: step a robot for a scenario and record what an analysis needs."""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from collections import deque
from typing import NamedTuple

import mujoco
import numpy as np

from creature_lab import VERSION
from creature_lab.robots.terrain import GEOM_PREFIX
from creature_lab.robots.types import CONTROL_HZ, SUPPORT_VERTICES, RobotRun, Scenario

#: Contacts pressing less than this (newtons) are ignored when outlining the support area.
_MIN_CONTACT_N = 0.02
#: A mesh foot's footprint is the part of the mesh this close to the floor (metres).
_SOLE_HEIGHT_M = 0.006
#: A mesh footprint is reduced to its outermost points in this many directions.
_SOLE_DIRECTIONS = 16
_DIRECTIONS = np.stack(
    [
        turn(np.linspace(0.0, 2.0 * math.pi, _SOLE_DIRECTIONS, endpoint=False))
        for turn in (np.cos, np.sin)
    ]
)
#: A ground contact whose surface normal leans more than 45 degrees from straight up is pressing
#: on the side or edge of a step, stone or tile rather than on its top.
_EDGE_NORMAL_Z = math.cos(math.radians(45.0))


#: Uniform sensor noise (plus or minus), as Isaac Lab's and legged_gym's walking recipes add
#: it in training: m/s, rad/s, parts of gravity's direction, rad, rad/s, m.
SENSOR_NOISE = {
    "base_lin_vel": 0.1,
    "base_ang_vel": 0.2,
    "projected_gravity": 0.05,
    "joint_pos": 0.01,
    "joint_vel": 1.5,
    "height_scan": 0.1,
}


class MujocoRobot(ABC):
    """One robot, one policy, one scenario. Subclasses wire the observation and actuators."""

    model: mujoco.MjModel
    data: mujoco.MjData
    joint_names: list[str]
    #: Physics steps per 50 Hz control step.
    substeps: int
    trunk: int
    #: The joint targets the motors chase, one per joint; ``control`` sets them every step.
    _target: np.ndarray
    #: The body that carries a payload and takes a shove: the trunk, unless a robot sets another
    #: (an arm's tip, since its base is bolted down).
    load_body: int | None = None

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @abstractmethod
    def control(self, time_s: float) -> None:
        """Read sensors, run the policy, and set the actuator targets for this control step."""

    @abstractmethod
    def physics_step(self) -> None:
        """Apply actuator forces and advance physics by one step."""

    @abstractmethod
    def servo_load(self) -> np.ndarray:
        """Signed actuator torque as a fraction of its limit, one value per joint."""

    @abstractmethod
    def torque_limits(self) -> np.ndarray:
        """Each joint's full torque limit in N·m, in ``joint_names`` order."""

    def velocity_limits(self) -> np.ndarray | None:
        """Each joint's top speed in rad/s, where the robot's files give it (else None)."""
        return None

    @abstractmethod
    def provenance(self) -> dict:
        """Versions and file hashes that make the run reproducible."""

    @property
    def loaded(self) -> int:
        """The body that carries a payload and takes a shove (see ``load_body``)."""
        return self.trunk if self.load_body is None else self.load_body

    def command_at(self, time_s: float) -> np.ndarray:
        """The command at ``time_s``: forward and left speed (m/s), turn rate (rad/s)."""
        from creature_lab.robots.tracking import command_at

        return np.array(command_at(self.scenario, time_s))

    def _other_physics(self, physics: str) -> None:
        """Simulate the same test another reasonable way (``physics.py``): a verdict that changes
        with this says more about the simulation than about the policy."""
        model = self.model
        if physics == "half_step":
            model.opt.timestep /= 2
            self.substeps = 2 * self.substeps  # the policy still acts every 20 ms
        elif physics == "soft_contacts":
            model.geom_solref[:, 0] *= 1.5
        elif physics == "stiff_contacts":
            model.geom_solref[:, 0] = np.maximum(
                model.geom_solref[:, 0] / 1.5, 2 * model.opt.timestep
            )
        elif physics == "elliptic_friction":
            model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    def noise(self, kind: str, size: int) -> np.ndarray:
        """What to add to a sensor's raw reading this step (zeros with perfect sensors)."""
        level = self.scenario.sensor_noise
        if level == 0 or kind not in SENSOR_NOISE:
            return np.zeros(size)
        spread = level * SENSOR_NOISE[kind]
        out = self._noise_rng.uniform(-spread, spread, size)
        if kind == "base_ang_vel":  # a gyro also reads a little off, the same way all run
            out = out + self._gyro_bias[:size]
        return out

    def limit_motors(self) -> None:
        """Give each motor only the torque it has at its present speed (call before a physics
        step): the DC motor line from full torque at rest to none at the top speed, as Isaac Lab's
        ``DCMotor`` computes it with the stall torque equal to the torque limit."""
        model, data = self.model, self.data
        velocity = data.qvel[self._curve_dof]
        stall = self._curve_limit
        top = np.minimum(stall * (1.0 - velocity / self._curve_speed), stall)
        bottom = np.maximum(stall * (-1.0 - velocity / self._curve_speed), -stall)
        top = np.maximum(top, bottom)
        model.jnt_actfrcrange[self._curve_joint, 0] = bottom
        model.jnt_actfrcrange[self._curve_joint, 1] = top

    def finish_setup(self) -> None:
        """Apply the scenario's world changes; call once after the model is compiled."""
        model, scenario = self.model, self.scenario
        self._noise_rng = np.random.default_rng([scenario.seed or 0, 0xA11CE])
        self._gyro_bias = scenario.sensor_noise * self._noise_rng.uniform(-0.05, 0.05, 3)
        if scenario.physics is not None:
            self._other_physics(scenario.physics)
        model.geom_friction[:, 0] *= scenario.grip
        if scenario.payload_kg:
            model.body_mass[self.loaded] += scenario.payload_kg
            mujoco.mj_setConst(model, self.data)
        self._floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        # The ground: the floor plus any stairs, ramp, tiles or stones the scenario added.
        self._ground = {self._floor} | {
            index
            for index in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or "").startswith(
                GEOM_PREFIX
            )
        }
        self._root = int(model.body_rootid[self.trunk])
        self._contact_buffer = np.zeros(6)
        self._vertices: dict[int, np.ndarray] = {}
        self._weak_index: int | None = None
        if scenario.weak_joint is not None:
            if scenario.weak_joint not in self.joint_names:
                raise KeyError(f"{scenario.robot} has no driven joint {scenario.weak_joint!r}")
            self._weak_index = self.joint_names.index(scenario.weak_joint)
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, scenario.weak_joint)
            # The motor can push no harder than this, whatever the controller asks of it.
            limit = float(self.torque_limits()[self._weak_index]) * scenario.weak_strength
            model.jnt_actfrclimited[joint] = 1
            model.jnt_actfrcrange[joint] = (-limit, limit)
        if scenario.motor_curve:
            speeds = self.velocity_limits()
            if speeds is None:
                raise ValueError(
                    f"{scenario.robot}: the motors' top speeds are not known, so the torque-speed "
                    "curve cannot be applied (add velocity_limit to the joints in robot.toml)"
                )
            joints = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names
            ]
            self._curve_joint = np.array(joints)
            self._curve_dof = model.jnt_dofadr[self._curve_joint]
            self._curve_speed = np.asarray(speeds, dtype=np.float64)
            limits = np.array(self.torque_limits(), dtype=np.float64)
            if self._weak_index is not None:
                limits[self._weak_index] *= scenario.weak_strength
            self._curve_limit = limits
            model.jnt_actfrclimited[self._curve_joint] = 1


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull (Andrew's monotone chain) of an (n, 2) array."""
    unique = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in points})
    if len(unique) <= 2:
        return np.array(unique, dtype=float).reshape(-1, 2)

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def _mesh_vertices(robot: MujocoRobot, geom: int) -> np.ndarray:
    """A mesh geom's vertices in its own frame, in the double precision the poses are in."""
    if geom not in robot._vertices:
        model = robot.model
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        robot._vertices[geom] = model.mesh_vert[start : start + count].astype(np.float64)
    return robot._vertices[geom]


def _sole_footprint(robot: MujocoRobot, geom: int) -> np.ndarray:
    """(n, 2) floor positions of a mesh geom's vertices within ``_SOLE_HEIGHT_M`` of the floor.

    MuJoCo reports a mesh touching the floor at a few deepest vertices, often within a
    millimetre of each other, so a flat foot looks like a point. Its footprint is the sole.
    """
    data, vertices = robot.data, _mesh_vertices(robot, geom)
    rotation, centre = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
    # Heights first: a sole is a small part of a mesh of thousands of vertices.
    low = vertices[vertices @ rotation[2] + centre[2] < _SOLE_HEIGHT_M]
    sole = low @ rotation[:2].T + centre[:2]
    if len(sole) <= _SOLE_DIRECTIONS:
        return sole
    # Thousands of vertices make the hull slow, and the outline keeps only a few corners: the
    # outermost vertex in each of a few evenly spaced directions is the same shape to ~2%.
    return sole[np.unique(np.argmax(sole @ _DIRECTIONS, axis=0))]


class _Touch(NamedTuple):
    """One point where the robot touches the ground (the floor or a course) in this frame."""

    geom: int
    #: Where it is in the world (m).
    x: float
    y: float
    z: float
    #: The world z part of the contact normal: 1 on the flat, 0 against a vertical side.
    normal_z: float
    #: The normal force (N).
    force: float
    #: How fast this point of the robot moves along the ground (m/s); 0 for a touch too light
    #: to count (``_MIN_CONTACT_N``).
    slide: float


def _touches(robot: MujocoRobot) -> list[_Touch]:
    """This frame's contacts between the robot and the ground, each measured once.

    Runs 500 times a test, so it stays on plain floats: for three numbers numpy costs more than
    the arithmetic.
    """
    model, data, ground, buffer = robot.model, robot.data, robot._ground, robot._contact_buffer
    contacts = data.contact
    pairs = zip(contacts.geom1.tolist(), contacts.geom2.tolist(), strict=True)
    found = []
    velocity = np.zeros(6)
    for index, (first, second) in enumerate(pairs):
        if (first in ground) == (second in ground):  # neither, or ground with ground
            continue
        geom = second if first in ground else first
        mujoco.mj_contactForce(model, data, index, buffer)
        force = float(buffer[0])
        x, y, z = contacts.pos[index].tolist()
        slide = 0.0
        if force >= _MIN_CONTACT_N:
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
            wx, wy, wz, vx, vy, _ = velocity.tolist()
            cx, cy, cz = data.geom_xpos[geom].tolist()
            # Velocity of the touching point itself: centre velocity plus spin about the centre.
            slide = math.hypot(
                vx + (wy * (z - cz) - wz * (y - cy)), vy + (wz * (x - cx) - wx * (z - cz))
            )
        found.append(_Touch(geom, x, y, z, float(contacts.frame[index, 2]), force, slide))
    return found


def _ground_contacts(
    robot: MujocoRobot, touches: list[_Touch]
) -> tuple[np.ndarray, float, float, float]:
    """This frame's support outline (NaN-padded), fastest contact-point slide (m/s), lowest
    touching point (m, NaN if none) and force on the sides and edges of the terrain (N)."""
    model = robot.model
    points = []
    slide = 0.0
    lowest = math.inf
    edge = 0.0
    soles: set[int] = set()
    for touch in touches:
        if touch.force < _MIN_CONTACT_N:
            continue
        lowest = min(lowest, touch.z)
        if abs(touch.normal_z) < _EDGE_NORMAL_Z:
            edge += touch.force
        if model.geom_type[touch.geom] == mujoco.mjtGeom.mjGEOM_MESH:
            if touch.geom not in soles:
                soles.add(touch.geom)
                points.extend(_sole_footprint(robot, touch.geom))
        else:
            points.append((touch.x, touch.y))
        slide = max(slide, touch.slide)
    outline = np.full((SUPPORT_VERTICES, 2), np.nan)
    if points:
        hull = _convex_hull(np.array(points))
        if len(hull) > SUPPORT_VERTICES:
            hull = hull[np.linspace(0, len(hull) - 1, SUPPORT_VERTICES).astype(int)]
        outline[: len(hull)] = hull
    return outline, slide, (lowest if points else math.nan), edge


def _height_m(robot: MujocoRobot) -> float | None:
    """The robot's listed height, for judging how high its feet clear."""
    from creature_lab.robots.catalog import robot_info

    try:
        return robot_info(robot.scenario.robot).height_cm / 100.0
    except KeyError:
        return None


def _lowest(model, data, geoms: np.ndarray) -> float:
    """The lowest point of these geoms now, from their bounding boxes."""
    rotation = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :]
    centre = model.geom_aabb[geoms, :3]
    half = model.geom_aabb[geoms, 3:]
    low = data.geom_xpos[geoms, 2] + np.sum(rotation * centre, axis=1)
    return float(np.min(low - np.sum(np.abs(rotation) * half, axis=1)))


def _find_feet(robot: MujocoRobot) -> list[tuple[str, np.ndarray]]:
    """The robot's feet: the bodies (name, collision geoms) that reach the ground in the pose it
    starts in. Nothing for a robot bolted down."""
    model, data = robot.model, robot.data
    bodies: dict[int, list[int]] = {}
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        collides = model.geom_contype[geom] or model.geom_conaffinity[geom]
        if body == 0 or body == robot.trunk or not collides or geom in robot._ground:
            continue
        bodies.setdefault(body, []).append(geom)
    if not bodies or int(model.body_jntnum[robot.trunk]) == 0:
        return []
    lows = {b: _lowest(model, data, np.array(g)) for b, g in bodies.items()}
    floor = min(lows.values())
    height = float(data.xpos[robot.trunk, 2]) - floor
    near = {b for b in bodies if lows[b] <= floor + max(0.015, 0.06 * height)}

    def ancestors(body: int):
        while body > 0:
            body = int(model.body_parentid[body])
            yield body

    # A shin's shape can reach near the floor too: the foot is the end of that chain.
    above_a_foot = {a for b in near for a in ancestors(b)}
    return [
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body {b}", np.array(bodies[b]))
        for b in sorted(near - above_a_foot)
    ][:8]


def _foot_state(
    robot: MujocoRobot, feet: list[tuple[str, np.ndarray]], touches: list[_Touch]
) -> np.ndarray:
    """Per foot: ground force (N), slip speed of its touching points (m/s), x, y, lowest z."""
    model, data = robot.model, robot.data
    out = np.zeros((len(feet), 5))
    owner = {int(geom): index for index, (_, geoms) in enumerate(feet) for geom in geoms}
    for touch in touches:
        foot = owner.get(touch.geom)
        if foot is None or touch.force < _MIN_CONTACT_N:
            continue
        out[foot, 0] += touch.force
        out[foot, 1] = max(out[foot, 1], touch.slide)
    for index, (_, geoms) in enumerate(feet):
        body = int(model.geom_bodyid[geoms[0]])
        out[index, 2:4] = data.xpos[body, :2]
        out[index, 4] = _lowest(model, data, geoms)
    return out


def _joint_facts(robot: MujocoRobot) -> dict:
    """What a run needs to judge the driven joints against the hardware (``hardware.py``):
    where each joint sits in the state arrays, its range, its torque and speed limits."""
    model = robot.model
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.joint_names]
    speeds = robot.velocity_limits()
    return {
        "joint_qpos_index": [int(model.jnt_qposadr[i]) for i in ids],
        "joint_dof_index": [int(model.jnt_dofadr[i]) for i in ids],
        "joint_ranges": [
            [round(float(model.jnt_range[i][0]), 4), round(float(model.jnt_range[i][1]), 4)]
            if model.jnt_limited[i]
            else None
            for i in ids
        ],
        "torque_limits": [round(float(v), 4) for v in robot.torque_limits()],
        "velocity_limits": None if speeds is None else [round(float(v), 4) for v in speeds],
    }


def _ground_force(touches: list[_Touch]) -> float:
    """The vertical force of the ground (the floor and any course) on the robot, in newtons."""
    total = 0.0
    for touch in touches:  # the world z part of the normal is what holds the robot up
        total += abs(touch.force * touch.normal_z)
    return total


def initial_state_hash(qpos: np.ndarray, qvel: np.ndarray) -> str:
    """A hash of where the robot starts (joint positions and speeds, to a millimetre and a
    milliradian): a test from another starting pose is another test. Rounded, and -0.0 made 0.0,
    so that machines agree; any real change of a default pose is far larger."""
    state = np.round(np.concatenate([np.ravel(qpos), np.ravel(qvel)]), 3) + 0.0
    return hashlib.sha256(state.astype("<f8").tobytes()).hexdigest()


def _jitter_start(robot: MujocoRobot) -> None:
    """Move every actuated joint up to ``start_noise_rad`` off its starting angle, seeded from
    the case and the repeat number, so a repeat is reproducible and every policy gets the same."""
    scenario, model, data = robot.scenario, robot.model, robot.data
    rng = np.random.default_rng([scenario.seed or 0, scenario.repeat, 0x5EED])
    for name in robot.joint_names:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            continue
        address = int(model.jnt_qposadr[joint])
        low, high = model.jnt_range[joint] if model.jnt_limited[joint] else (-np.inf, np.inf)
        moved = data.qpos[address] + rng.uniform(
            -scenario.start_noise_rad, scenario.start_noise_rad
        )
        data.qpos[address] = float(np.clip(moved, low, high))
    mujoco.mj_forward(model, data)


def run_robot(robot: MujocoRobot) -> RobotRun:
    """Roll the scenario out at 50 Hz and return the recorded run."""
    from creature_lab.robots import plugins

    scenario, model, data = robot.scenario, robot.model, robot.data
    # Techniques wrap the policy and disturbances get their one-time setup, before the first step.
    sandbox = plugins.start(robot)
    if scenario.start_noise_rad > 0:
        _jitter_start(robot)
    start = initial_state_hash(data.qpos, data.qvel)
    steps = int(round(scenario.seconds * CONTROL_HZ))
    columns: dict[str, list] = {
        name: [] for name in ("qpos", "qvel", "load", "upright", "trunk_pos", "com", "com_vel")
    }
    support, slide_speed, push_force, lowest_z, edge_force = [], [], [], [], []
    push_force_x, commands, ground_force = [], [], []
    targets, feet_rows = [], []
    feet = _find_feet(robot)
    push_on = scenario.push_at_s
    push_off = scenario.push_at_s + scenario.push_for_s
    # Late commands: the motors hold their starting targets until the first command arrives.
    in_flight = deque([robot._target.copy()] * scenario.delay_steps)
    for step in range(steps):
        time_s = step / CONTROL_HZ
        robot.control(time_s)
        targets.append(np.array(robot._target, dtype=np.float64))
        if in_flight:
            in_flight.append(robot._target.copy())
            robot._target = in_flight.popleft()
        pushing = scenario.push_n > 0 and push_on <= time_s < push_off
        push_x, push_y = scenario.push_direction
        force_x = push_x * scenario.push_n if pushing else 0.0
        force = push_y * scenario.push_n if pushing else 0.0
        data.xfrc_applied[robot.loaded, 0] = force_x
        data.xfrc_applied[robot.loaded, 1] = force
        sandbox.before_physics(time_s)
        for _ in range(robot.substeps):
            if scenario.motor_curve:
                robot.limit_motors()
            robot.physics_step()
        data.xfrc_applied[robot.loaded, :2] = 0.0
        sandbox.after_physics()
        mujoco.mj_subtreeVel(model, data)
        touches = _touches(robot)
        outline, slide, lowest, edge = _ground_contacts(robot, touches)
        columns["qpos"].append(data.qpos.copy())
        columns["qvel"].append(data.qvel.copy())
        load = robot.servo_load()
        if robot._weak_index is not None:  # a weak motor is at its limit at its own, lower limit
            load = load.copy()
            load[robot._weak_index] /= scenario.weak_strength
        columns["load"].append(load)
        columns["upright"].append(float(data.xmat[robot.trunk].reshape(3, 3)[2, 2]))
        columns["trunk_pos"].append(data.xpos[robot.trunk].copy())
        columns["com"].append(data.subtree_com[robot._root].copy())
        columns["com_vel"].append(data.subtree_linvel[robot._root].copy())
        support.append(outline)
        slide_speed.append(slide)
        push_force.append(force)
        push_force_x.append(force_x)
        lowest_z.append(lowest)
        edge_force.append(edge)
        commands.append(robot.command_at(time_s))
        ground_force.append(_ground_force(touches))
        feet_rows.append(_foot_state(robot, feet, touches))
    return RobotRun(
        scenario=scenario,
        joint_names=robot.joint_names,
        time=np.arange(1, steps + 1) / CONTROL_HZ,
        support=np.array(support),
        slide_speed=np.array(slide_speed),
        push_force=np.array(push_force),
        push_force_x=np.array(push_force_x),
        lowest_contact_z=np.array(lowest_z),
        edge_force=np.array(edge_force),
        command=np.array(commands),
        ground_force=np.array(ground_force),
        target=np.array(targets),
        feet=np.array(feet_rows).reshape(steps, len(feet), 5),
        provenance={
            "creature_lab": VERSION,
            "mujoco": mujoco.__version__,
            "scenario_hash": scenario.digest(),
            "control_hz": CONTROL_HZ,
            "physics_dt_s": float(model.opt.timestep),
            "initial_state_sha256": start,
            "mass_kg": round(float(sum(model.body_mass)), 3),
            **_joint_facts(robot),
            "feet": [name for name, _ in feet],
            "height_m": _height_m(robot),
            **robot.provenance(),
            **({"plugins": sandbox.records} if sandbox.records else {}),
        },
        **{name: np.array(values) for name, values in columns.items()},
    )
