"""Live play: a robot simulated as you watch, which you can push, pose, load and re-ground.

One session runs at a time (a simulation is CPU-bound). It steps MuJoCo in real time on its own
thread, at the same 50 Hz control rate as a check-up, and the browser polls the current frame:
where every body is (the pose stream the replays use), the balance markers, and each motor's
share of its torque. Commands change the world while it runs: joint targets from sliders (the
policy steps aside while they are used), a push on any body, a load, gravity, grip, pause and
reset. A session ends when nobody has looked at it for a while.
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from creature_lab.robots.analysis import FALL_UPRIGHT
from creature_lab.robots.catalog import CONTROL_HZ, robot_info
from creature_lab.robots.types import Scenario

#: A session nobody polls for this long stops (seconds).
IDLE_S = 30.0
#: A push lasts this long unless the browser keeps renewing it (while you drag).
PUSH_S = 0.2
#: The strongest push, as a multiple of the robot's weight.
MAX_PUSH_WEIGHTS = 3.0
#: A posed joint moves toward its slider at most this fast (rad/s, or m/s for a slide), as a real
#: servo does; stiff servos told to jump would flip the robot.
JOINT_SPEED = 2.0
_GRAVITY = 9.81


class LiveError(ValueError):
    """A command that cannot be done; the message says why."""


@dataclass
class _Push:
    body: int
    force: np.ndarray  # world-frame newtons
    until_s: float


@dataclass
class LiveSession:
    """One robot, simulated live. Every public method is safe to call from any thread."""

    robot: str
    policy: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self) -> None:
        from creature_lab.robots.api import make_robot
        from creature_lab.web.scene import load_scene

        self._lock = threading.Lock()
        self._scenario = Scenario(robot=self.robot, policy=self.policy, seconds=60.0)
        self._body = make_robot(self._scenario)
        self._scene = load_scene(self.robot)
        self._scene_data = mujoco.MjData(self._scene.model)
        model, data = self._body.model, self._body.data
        self._start_qpos = data.qpos.copy()
        self._start_target = self._body._target.copy()
        self._mass = float(sum(model.body_mass))
        self._base_masses = model.body_mass.copy()
        self._base_gravity = model.opt.gravity.copy()
        self._base_friction = model.geom_friction[:, 0].copy()
        self._joints = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self._body.joint_names
        ]
        info = robot_info(self.robot)
        self.base = info.base
        # A robot that only holds still is posed by hand; a trained policy walks until you do.
        self._manual = not info.policy(self.policy).walks
        self._targets = self._body._target.copy()
        #: Where the sliders ask the joints to go; ``_targets`` follows at ``JOINT_SPEED``.
        self._goal = self._targets.copy()
        self._push: _Push | None = None
        self._load_kg = 0.0
        self._gravity = 1.0
        self._grip = 1.0
        self._paused = False
        self.time_s = 0.0
        self._steps = 0
        self._last_seen = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"live-{self.id}", daemon=True)
        self._thread.start()

    # ---- what the browser needs to build its controls --------------------------------------
    def describe(self) -> dict:
        model = self._body.model
        limits = np.asarray(self._body.torque_limits(), dtype=float)
        joints = []
        for index, joint in enumerate(self._joints):
            limited = bool(model.jnt_limited[joint])
            low, high = (
                (float(v) for v in model.jnt_range[joint]) if limited else (-math.pi, math.pi)
            )
            joints.append(
                {
                    "name": self._body.joint_names[index],
                    "min": round(low, 4),
                    "max": round(high, 4),
                    "default": round(float(self._start_target[index]), 4),
                    "torqueLimit": round(float(limits[index]), 3),
                    "slide": int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_SLIDE),
                }
            )
        info = robot_info(self.robot)
        bodies = {
            index: mujoco.mj_id2name(self._scene.model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            for index, body in enumerate(self._scene.bodies)
        }
        return {
            "id": self.id,
            "robot": self.robot,
            "policy": self.policy,
            "policyTitle": info.policy(self.policy).title,
            "walks": info.policy(self.policy).walks,
            "base": self.base,
            "massKg": round(self._mass, 3),
            "loadBody": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, self._body.loaded),
            "maxPushN": round(MAX_PUSH_WEIGHTS * self._mass * _GRAVITY, 1),
            "joints": joints,
            "bodies": bodies,
            "controlHz": CONTROL_HZ,
            "canSavePose": _pose_file(self.robot) is not None,
        }

    # ---- the simulation thread ------------------------------------------------------------
    def _run(self) -> None:
        period = 1.0 / CONTROL_HZ
        next_tick = time.monotonic()
        while self._running:
            if time.monotonic() - self._last_seen > IDLE_S:
                self._running = False
                break
            with self._lock:
                if not self._paused:
                    self._step()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:  # running behind real time: carry on from now rather than race to catch up
                next_tick = time.monotonic()

    def _step(self) -> None:
        body, data = self._body, self._body.data
        if self._manual:
            step = JOINT_SPEED / CONTROL_HZ
            self._targets += np.clip(self._goal - self._targets, -step, step)
            body._target = self._targets.copy()
        else:
            body.control(self.time_s)
        push = self._push
        if push is not None and self.time_s >= push.until_s:
            push = self._push = None
        if push is not None:
            data.xfrc_applied[push.body, :3] = push.force
        for _ in range(body.substeps):
            body.physics_step()
        if push is not None:
            data.xfrc_applied[push.body, :3] = 0.0
        if not np.all(np.isfinite(data.qpos)):
            self._reset_state()
            return
        self._steps += 1
        self.time_s = self._steps / CONTROL_HZ

    def _reset_state(self) -> None:
        model, data = self._body.model, self._body.data
        mujoco.mj_resetData(model, data)
        data.qpos[:] = self._start_qpos
        mujoco.mj_forward(model, data)
        self._body._target = self._start_target.copy()
        self._targets = self._start_target.copy()
        self._goal = self._start_target.copy()
        self._push = None
        self._steps = 0
        self.time_s = 0.0
        policy = getattr(self._body, "policy", None)
        if policy is not None and hasattr(policy, "reset"):
            policy.reset()

    # ---- the frame ------------------------------------------------------------------------
    def frame(self) -> dict:
        """Where everything is now: body poses (bodies x 7), the balance markers, motor loads."""
        from creature_lab.robots.rollout import _ground_contacts, _touches
        from creature_lab.robots.types import SUPPORT_VERTICES
        from creature_lab.web.scene import OVERLAY_STRIDE

        self._last_seen = time.monotonic()
        with self._lock:
            body, model, data = self._body, self._body.model, self._body.data
            qpos = data.qpos.copy()
            mujoco.mj_subtreeVel(model, data)
            root = int(model.body_rootid[body.trunk])
            com = data.subtree_com[root].copy()
            com_vel = data.subtree_linvel[root].copy()
            outline, *_ = _ground_contacts(body, _touches(body))
            loads = np.asarray(body.servo_load(), dtype=float)
            upright = float(data.xmat[body.trunk].reshape(3, 3)[2, 2])
            trunk = data.xpos[body.trunk].copy()
            push = self._push
            push_force = 0.0 if push is None else float(push.force[1])
            push_force_x = 0.0 if push is None else float(push.force[0])
            push_vector = None if push is None else [round(float(v), 2) for v in push.force]
            push_body = None if push is None else int(push.body)
            elapsed = self.time_s
        scene, scene_data = self._scene, self._scene_data
        scene_data.qpos[:] = qpos
        mujoco.mj_kinematics(scene.model, scene_data)
        poses = np.empty((len(scene.bodies), 7), dtype=np.float32)
        poses[:, :3] = scene_data.xpos[scene.bodies]
        poses[:, 3:] = scene_data.xquat[scene.bodies]
        overlay = np.full(OVERLAY_STRIDE, np.nan, dtype=np.float32)
        overlay[: SUPPORT_VERTICES * 2] = outline.reshape(-1)
        omega = math.sqrt(_GRAVITY * max(self._gravity, 1e-3) / max(com[2], 0.05))
        overlay[SUPPORT_VERTICES * 2 : SUPPORT_VERTICES * 2 + 2] = com[:2] + com_vel[:2] / omega
        overlay[SUPPORT_VERTICES * 2 + 2] = push_force
        overlay[SUPPORT_VERTICES * 2 + 3 : SUPPORT_VERTICES * 2 + 6] = trunk
        overlay[SUPPORT_VERTICES * 2 + 6] = push_force_x
        return {
            "t": round(elapsed, 3),
            "poses": _floats(poses),
            "overlay": _floats(overlay),
            "loads": [round(float(v), 3) for v in loads],
            "upright": round(upright, 4),
            "fallen": self.base == "free" and upright < FALL_UPRIGHT,
            "paused": self._paused,
            "manual": self._manual,
            "push": push_vector,
            "pushBody": push_body,
            "running": self._running,
        }

    # ---- commands -------------------------------------------------------------------------
    def set_targets(self, targets: dict[str, float]) -> None:
        """Pose by hand: the given joints move to these angles (clamped to their range)."""
        model = self._body.model
        with self._lock:
            for name, value in targets.items():
                if name not in self._body.joint_names:
                    raise LiveError(f"{self.robot} has no driven joint {name!r}")
                if not math.isfinite(value):
                    raise LiveError(f"{name}: a joint angle is a number")
                index = self._body.joint_names.index(name)
                joint = self._joints[index]
                if model.jnt_limited[joint]:
                    low, high = model.jnt_range[joint]
                    value = min(max(value, float(low)), float(high))
                if not self._manual:  # the policy steps aside, from the pose it was holding
                    self._targets = self._body._target.copy()
                    self._goal = self._targets.copy()
                    self._manual = True
                self._goal[index] = value

    def release(self) -> None:
        """Give the robot back to its trained policy (or to holding its default pose)."""
        with self._lock:
            walks = robot_info(self.robot).policy(self.policy).walks
            self._manual = not walks
            if not walks:
                self._goal = self._start_target.copy()

    def push(self, force: list[float], body: int | None = None, seconds: float = PUSH_S) -> None:
        """Push a body (an index into the scene's bodies; default: the trunk, or an arm's tip)
        with a world-frame force in newtons, for ``seconds``."""
        if len(force) != 3 or not all(math.isfinite(f) for f in force):
            raise LiveError("a push is three numbers: newtons along x, y and z")
        vector = np.asarray(force, dtype=float)
        strongest = MAX_PUSH_WEIGHTS * self._mass * _GRAVITY
        size = float(np.linalg.norm(vector))
        if size > strongest:
            vector *= strongest / size
        if not 0 < seconds <= 2.0:
            raise LiveError("a push lasts between 0 and 2 s")
        with self._lock:
            target = self._body.loaded
            if body is not None:
                if not 0 <= body < len(self._scene.bodies):
                    raise LiveError("no such body")
                name = mujoco.mj_id2name(
                    self._scene.model, mujoco.mjtObj.mjOBJ_BODY, self._scene.bodies[body]
                )
                target = mujoco.mj_name2id(self._body.model, mujoco.mjtObj.mjOBJ_BODY, name or "")
                if target < 0:
                    raise LiveError("that part cannot be pushed")
            self._push = _Push(target, vector, self.time_s + seconds)

    def set_world(
        self,
        *,
        load_kg: float | None = None,
        gravity: float | None = None,
        grip: float | None = None,
    ) -> None:
        """A load on the trunk (an arm's tip), gravity as a share of Earth's, and floor grip."""
        model, data = self._body.model, self._body.data
        with self._lock:
            if load_kg is not None:
                if not 0 <= load_kg <= 2000:
                    raise LiveError("a load is 0 to 2000 kg")
                self._load_kg = float(load_kg)
                model.body_mass[:] = self._base_masses
                model.body_mass[self._body.loaded] += self._load_kg
                mujoco.mj_setConst(model, data)
            if gravity is not None:
                if not 0 <= gravity <= 3:
                    raise LiveError("gravity is 0 to 3 times Earth's")
                self._gravity = float(gravity)
                model.opt.gravity[:] = self._base_gravity * self._gravity
            if grip is not None:
                if not 0.01 <= grip <= 2:
                    raise LiveError("grip is 0.01 to 2 times normal")
                self._grip = float(grip)
                model.geom_friction[:, 0] = self._base_friction * self._grip

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)

    def reset(self) -> None:
        """Back to the start: standing in its default pose, the world as it was changed."""
        with self._lock:
            self._reset_state()
            self._manual = not robot_info(self.robot).policy(self.policy).walks

    def targets(self) -> dict[str, float]:
        with self._lock:
            return {
                name: float(self._goal[index]) for index, name in enumerate(self._body.joint_names)
            }

    def stop(self) -> None:
        self._running = False
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


def _floats(array: np.ndarray) -> list:
    return [None if not math.isfinite(v) else round(float(v), 5) for v in array.reshape(-1)]


def _pose_file(robot: str) -> Path | None:
    """The robot.toml an import wrote, whose joint defaults "save this pose" may rewrite."""
    info = robot_info(robot)
    if info.folder is None:
        return None
    path = info.folder / "robot.toml"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return path if "[imported]" in text else None


def save_pose(robot: str, targets: dict[str, float]) -> Path:
    """Write ``targets`` as the joints' defaults in an imported robot's ``robot.toml``."""
    from creature_lab.robots.pack import PackError, load_pack

    path = _pose_file(robot)
    if path is None:
        raise LiveError(
            "Only a robot imported from its URDF or MuJoCo model can save its pose here; edit "
            "the defaults in robot.toml for any other."
        )
    text = path.read_text(encoding="utf-8")
    for name, value in targets.items():
        line = re.compile(
            r"^(" + re.escape(_toml_key(name)) + r"\s*=\s*\{\s*default\s*=\s*)([-+0-9.eE]+)",
            re.MULTILINE,
        )
        text, found = line.subn(lambda m, v=value: f"{m.group(1)}{v:.6g}", text)
        if found != 1:
            raise LiveError(f"robot.toml has no line for joint {name!r} written by the import")
    original = path.read_text(encoding="utf-8")
    path.write_text(text, encoding="utf-8")
    try:
        load_pack(path.parent)
    except PackError as error:
        path.write_text(original, encoding="utf-8")
        raise LiveError("; ".join(error.problems)) from error
    return path


def _toml_key(name: str) -> str:
    import json

    return json.dumps(name, ensure_ascii=False)


class LiveRunner:
    """The one live session of this server: starting another stops the first."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: LiveSession | None = None

    def start(self, robot: str, policy: str | None = None) -> LiveSession:
        info = robot_info(robot)
        chosen = policy or next((p.key for p in info.policies if not p.walks), info.default_policy)
        info.policy(chosen)  # a KeyError names the valid ones
        with self._lock:
            if self._session is not None:
                self._session.stop()
            self._session = LiveSession(robot, chosen)
            return self._session

    def get(self, session_id: str) -> LiveSession:
        with self._lock:
            session = self._session
        if session is None or session.id != session_id or not session._running:
            raise KeyError(session_id)
        return session

    def stop(self, session_id: str | None = None) -> None:
        with self._lock:
            session = self._session
            if session is None or (session_id is not None and session.id != session_id):
                return
            self._session = None
        session.stop()
