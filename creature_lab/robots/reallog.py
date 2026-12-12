"""Sim versus real: a real robot's recorded log beside the simulation of the same policy.

A log is joint angles over time, and as much else as the robot recorded: joint speeds, the angles
the policy asked for, motor effort, the gyro, the trunk's orientation and the walking command. It is
read from a CSV, an NPZ or a ROS 2 bag in MCAP form (``pip install "creature-lab[logs]"``):

- **CSV**: a header row with ``time`` (seconds), ``pos.<joint>`` and optionally ``vel.<joint>``,
  ``target.<joint>``, ``effort.<joint>``, ``gyro.x/y/z``, ``quat.w/x/y/z`` and ``cmd.vx/vy/wz``.
- **NPZ**: arrays ``time``, ``joint_names``, ``pos`` and optionally ``vel``, ``target``, ``effort``,
  ``gyro``, ``quat``, ``command``.
- **MCAP**: ``sensor_msgs/JointState`` (``/joint_states``; targets from another JointState topic),
  ``sensor_msgs/Imu`` and ``geometry_msgs/Twist``.

``creature-lab robots export-log`` writes a simulated run in the CSV form, as the template.

The comparison runs the same policy in simulation with the log's commands and compares how the two
move, not frame by frame (a walk drifts out of phase) but in what matters for training: how far
behind its target each motor runs, how much each joint moves, where it sits, how often it steps.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

#: Everything is compared at the policy's own rate.
DT = 0.02
#: The first second is the robot setting off.
SETTLE_S = 1.0
MAX_LAG = 15  # frames: 300 ms
#: What counts as a difference worth saying.
LAG_MS = 10.0
RANGE_SHARE = 0.25
OFFSET_RAD = 0.05
STEP_SHARE = 0.15
MIN_POSITION_SAMPLES = 100
MIN_POSITION_COVERAGE = 0.9


class LogError(ValueError):
    """The log cannot be read; the message says what is missing."""


@dataclass
class Log:
    time: np.ndarray
    joints: list[str]
    pos: np.ndarray
    vel: np.ndarray | None = None
    target: np.ndarray | None = None
    effort: np.ndarray | None = None
    gyro: np.ndarray | None = None
    quat: np.ndarray | None = None  # w, x, y, z
    command: np.ndarray | None = None  # forward, left, turn

    _ARRAYS = ("pos", "vel", "target", "effort", "gyro", "quat", "command")

    def resampled(self, dt: float = DT) -> Log:
        """The log on an even clock starting at zero (linear between samples)."""
        order = np.argsort(self.time)
        time = self.time[order] - self.time[order][0]
        keep = np.concatenate([[True], np.diff(time) > 0])
        time = time[keep]
        if len(time) < 10:
            raise LogError("the log has fewer than 10 samples")
        grid = np.arange(0.0, time[-1] + 1e-9, dt)
        arrays = {}
        for name in self._ARRAYS:
            values = getattr(self, name)
            if values is None:
                continue
            values = np.asarray(values, dtype=np.float64)[order][keep]
            arrays[name] = np.stack(
                [np.interp(grid, time, values[:, i]) for i in range(values.shape[1])], axis=1
            )
        return Log(grid, list(self.joints), **arrays)


def log_from_run(run) -> Log:
    """A saved simulation run as a log."""
    qpos = run.provenance.get("joint_qpos_index")
    dof = run.provenance.get("joint_dof_index")
    if qpos is None or dof is None:
        raise LogError("the run was saved by an older version: run it again")
    limits = run.provenance.get("torque_limits")
    return Log(
        time=np.asarray(run.time, dtype=np.float64),
        joints=list(run.joint_names),
        pos=run.qpos[:, qpos],
        vel=run.qvel[:, dof],
        target=run.target if run.target is not None and run.target.shape[1] else None,
        effort=None if limits is None else run.load * np.array(limits),
        gyro=run.qvel[:, 3:6],
        quat=run.qpos[:, 3:7],
        command=run.command,
    )


def write_csv(log: Log, path: Path) -> Path:
    header, columns = ["time"], [log.time[:, None]]
    for name, values in (
        ("pos", log.pos),
        ("vel", log.vel),
        ("target", log.target),
        ("effort", log.effort),
    ):
        if values is not None:
            header += [f"{name}.{joint}" for joint in log.joints]
            columns.append(values)
    for name, labels, values in (
        ("gyro", "xyz", log.gyro),
        ("quat", "wxyz", log.quat),
        ("cmd", ("vx", "vy", "wz"), log.command),
    ):
        if values is not None:
            header += [f"{name}.{label}" for label in labels]
            columns.append(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = np.concatenate(columns, axis=1)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[f"{v:.6g}" for v in row] for row in table])
    return path


def _read_csv(path: Path) -> Log:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader, [])]
        rows = [row for row in reader if row]
    if "time" not in header:
        raise LogError(f"{path.name}: the first row must name the columns, with 'time' among them")
    try:
        data = np.array([[float(v) if v.strip() else np.nan for v in row] for row in rows])
    except ValueError as error:
        raise LogError(f"{path.name}: {error}") from error
    column = {name: i for i, name in enumerate(header)}
    joints = [name[4:] for name in header if name.startswith("pos.")]
    if not joints:
        raise LogError(f"{path.name}: no pos.<joint> columns")

    def block(prefix: str, labels) -> np.ndarray | None:
        names = [f"{prefix}.{label}" for label in labels]
        if not all(name in column for name in names):
            return None
        return data[:, [column[name] for name in names]]

    return Log(
        time=data[:, column["time"]],
        joints=joints,
        pos=block("pos", joints),
        vel=block("vel", joints),
        target=block("target", joints),
        effort=block("effort", joints),
        gyro=block("gyro", "xyz"),
        quat=block("quat", "wxyz"),
        command=block("cmd", ("vx", "vy", "wz")),
    )


def _read_npz(path: Path) -> Log:
    with np.load(path, allow_pickle=False) as arrays:
        missing = [name for name in ("time", "joint_names", "pos") if name not in arrays.files]
        if missing:
            raise LogError(f"{path.name} lacks the arrays: {', '.join(missing)}")
        extra = {name: arrays[name] for name in Log._ARRAYS if name in arrays.files}
        return Log(arrays["time"], [str(j) for j in arrays["joint_names"]], **extra)


def _read_mcap(
    path: Path, joint_topic: str, target_topic: str | None, imu_topic: str, command_topic: str
) -> Log:
    try:
        from mcap_ros2.reader import read_ros2_messages
    except ImportError as error:
        raise LogError(
            'reading MCAP needs two packages: pip install "creature-lab[logs]"'
        ) from error
    topics = [t for t in (joint_topic, target_topic, imu_topic, command_topic) if t]
    states: list[tuple[float, list[str], list[float], list[float], list[float]]] = []
    targets: list[tuple[float, dict[str, float]]] = []
    imu: list[tuple[float, list[float], list[float]]] = []
    commands: list[tuple[float, list[float]]] = []
    for message in read_ros2_messages(path, topics=topics):
        at = message.log_time_ns / 1e9
        msg, topic = message.ros_msg, message.channel.topic
        if topic == joint_topic:
            states.append(
                (at, list(msg.name), list(msg.position), list(msg.velocity), list(msg.effort))
            )
        elif topic == target_topic:
            targets.append((at, dict(zip(msg.name, msg.position, strict=False))))
        elif topic == imu_topic:
            w = msg.angular_velocity
            q = msg.orientation
            imu.append((at, [w.x, w.y, w.z], [q.w, q.x, q.y, q.z]))
        elif topic == command_topic:
            commands.append((at, [msg.linear.x, msg.linear.y, msg.angular.z]))
    if not states:
        raise LogError(f"{path.name}: no messages on {joint_topic} (see --joint-topic)")
    joints = states[0][1]
    time = np.array([s[0] for s in states])

    def stacked(index: int) -> np.ndarray | None:
        rows = [dict(zip(s[1], s[index], strict=False)) for s in states]
        if not all(all(j in row for j in joints) for row in rows):
            return None
        return np.array([[row[j] for j in joints] for row in rows])

    def onto(times: list[float], values: np.ndarray) -> np.ndarray:
        return np.stack(
            [np.interp(time, times, values[:, i]) for i in range(values.shape[1])], axis=1
        )

    pos = stacked(2)
    if pos is None:
        raise LogError(f"{path.name}: {joint_topic} does not give every joint's position")
    log = Log(time=time, joints=joints, pos=pos, vel=stacked(3), effort=stacked(4))
    if targets and all(j in targets[0][1] for j in joints):
        values = np.array([[t[1].get(j, np.nan) for j in joints] for t in targets])
        log.target = onto([t[0] for t in targets], values)
    if imu:
        times = [i[0] for i in imu]
        log.gyro = onto(times, np.array([i[1] for i in imu]))
        log.quat = onto(times, np.array([i[2] for i in imu]))
    if commands:
        log.command = onto([c[0] for c in commands], np.array([c[1] for c in commands]))
    return log


def read_log(
    path: Path,
    *,
    joint_topic: str = "/joint_states",
    target_topic: str | None = None,
    imu_topic: str = "/imu",
    command_topic: str = "/cmd_vel",
) -> Log:
    """A real (or simulated) log from CSV, NPZ or MCAP, on an even 50 Hz clock."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise LogError(f"{path} is not a file")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        log = _read_csv(path)
    elif suffix == ".npz":
        log = _read_npz(path)
    elif suffix == ".mcap":
        log = _read_mcap(path, joint_topic, target_topic, imu_topic, command_topic)
    else:
        raise LogError(f"{path.name}: a log is a .csv, .npz or .mcap file")
    return log.resampled()


def simulate_like(log: Log, robot: str, policy: str):
    """The same policy in simulation for as long as the log (at most a minute), given the log's
    commands where it has them."""
    from creature_lab.robots.api import make_robot
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.rollout import run_robot
    from creature_lab.robots.types import Scenario

    info = robot_info(robot)
    seconds = float(min(60.0, max(2.0, log.time[-1])))
    speed = info.walk_command
    if log.command is not None:
        speed = float(np.clip(np.median(log.command[:, 0]), 0.0, 1.0))
    machine = make_robot(Scenario(robot=robot, policy=policy, command=speed, seconds=seconds))
    if log.command is not None:
        times, command = log.time, log.command
        machine.command_at = lambda t: np.array(
            [np.interp(t, times, command[:, i]) for i in range(3)]
        )
    return run_robot(machine)


def _lag_ms(target: np.ndarray, pos: np.ndarray) -> float | None:
    """How far behind its target a joint runs, from where the two line up best."""
    if not (np.isfinite(target).all() and np.isfinite(pos).all()):
        return None
    if np.std(target) < 0.02 or len(target) < 4 * MAX_LAG:
        return None
    scores = []
    for lag in range(MAX_LAG + 1):
        a = target[: len(target) - lag]
        b = pos[lag:]
        if np.std(b) < 1e-6:
            return None
        scores.append(float(np.corrcoef(a, b)[0, 1]))
    best = int(np.argmax(scores))
    if scores[best] < 0.3:
        return None
    shift = 0.0
    if 0 < best < MAX_LAG:
        left, mid, right = scores[best - 1], scores[best], scores[best + 1]
        curve = left - 2 * mid + right
        if curve < 0:
            shift = 0.5 * (left - right) / curve
    return (best + shift) * DT * 1000.0


def _step_hz(signal: np.ndarray) -> float | None:
    """The main rhythm of a joint (0.3 to 6 Hz)."""
    if not np.isfinite(signal).all():
        return None
    centred = signal - signal.mean()
    if np.std(centred) < 0.03 or len(centred) < 100:
        return None
    size = 8 * len(centred)
    spectrum = np.abs(np.fft.rfft(centred * np.hanning(len(centred)), size))
    freqs = np.fft.rfftfreq(size, DT)
    band = (freqs >= 0.3) & (freqs <= 6.0)
    return float(freqs[band][np.argmax(spectrum[band])])


def _tracking_error(target: np.ndarray | None, position: np.ndarray) -> float | None:
    if target is None:
        return None
    valid = np.isfinite(target) & np.isfinite(position)
    if not valid.any():
        return None
    return round(float(np.sqrt(np.mean((target[valid] - position[valid]) ** 2))), 3)


@dataclass
class JointGap:
    joint: str
    real_range: float
    sim_range: float
    offset: float
    real_lag_ms: float | None
    sim_lag_ms: float | None
    real_error: float | None
    sim_error: float | None


@dataclass
class SimRealGap:
    robot: str
    policy: str
    seconds: float
    joints: list[JointGap] = field(default_factory=list)
    real_step_hz: float | None = None
    sim_step_hz: float | None = None
    real_gyro: float | None = None
    sim_gyro: float | None = None
    findings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if not self.findings:
            return "The simulation moves like the log in everything compared."
        return " ".join(self.findings)

    def to_dict(self) -> dict:
        return {"schema_id": "creature-lab.sim-real/1", **asdict(self), "summary": self.summary}


def compare_logs(real: Log, sim: Log, robot: str = "", policy: str = "") -> SimRealGap:
    """How the two move, joint by joint, over the time both cover."""
    from creature_lab.robots.analysis import joint_text

    seconds = float(min(real.time[-1], sim.time[-1]))
    start = int(round(SETTLE_S / DT))
    end = min(len(real.time), len(sim.time))
    if end - start < MIN_POSITION_SAMPLES:
        raise LogError("the log and the simulation share less than three seconds")
    common = [j for j in real.joints if j in sim.joints]
    if not common:
        raise LogError(
            f"no joint of the log is in the robot: the log has {', '.join(real.joints[:4])}..., "
            f"the robot {', '.join(sim.joints[:4])}..."
        )
    gap = SimRealGap(robot=robot, policy=policy, seconds=round(seconds, 1))
    for name in common:
        i, k = real.joints.index(name), sim.joints.index(name)
        rp, sp = real.pos[start:end, i], sim.pos[start:end, k]
        valid = np.isfinite(rp) & np.isfinite(sp)
        if valid.sum() < MIN_POSITION_SAMPLES or valid.mean() < MIN_POSITION_COVERAGE:
            gap.missing.append(f"{joint_text(name)} angles (too few paired readings)")
            continue
        rt = None if real.target is None else real.target[start:end, i]
        st = None if sim.target is None else sim.target[start:end, k]
        paired_real, paired_sim = rp[valid], sp[valid]
        gap.joints.append(
            JointGap(
                joint=name,
                real_range=round(float(np.ptp(np.percentile(paired_real, [5, 95]))), 3),
                sim_range=round(float(np.ptp(np.percentile(paired_sim, [5, 95]))), 3),
                offset=round(float(np.mean(paired_real - paired_sim)), 3),
                real_lag_ms=None if rt is None else _rounded(_lag_ms(rt, rp)),
                sim_lag_ms=None if st is None else _rounded(_lag_ms(st, sp)),
                real_error=_tracking_error(rt, rp),
                sim_error=_tracking_error(st, sp),
            )
        )
    if not gap.joints:
        raise LogError("no common joint has enough paired angle readings")
    busiest = max(gap.joints, key=lambda j: j.sim_range)
    gap.real_step_hz = _rounded(_step_hz(real.pos[start:end, real.joints.index(busiest.joint)]), 2)
    gap.sim_step_hz = _rounded(_step_hz(sim.pos[start:end, sim.joints.index(busiest.joint)]), 2)
    if real.gyro is not None and sim.gyro is not None:
        real_gyro, sim_gyro = real.gyro[start:end], sim.gyro[start:end]
        valid_gyro = np.isfinite(real_gyro).all(axis=1) & np.isfinite(sim_gyro).all(axis=1)
        if valid_gyro.any():
            gap.real_gyro = round(float(np.sqrt(np.mean(real_gyro[valid_gyro] ** 2))), 3)
            gap.sim_gyro = round(float(np.sqrt(np.mean(sim_gyro[valid_gyro] ** 2))), 3)
    if real.target is None:
        gap.missing.append("target angles (needed to measure the motors' lag)")
    if real.command is None:
        gap.missing.append("walking commands (the simulation walked at the robot's own speed)")

    lags = [
        j.real_lag_ms - j.sim_lag_ms
        for j in gap.joints
        if j.real_lag_ms is not None and j.sim_lag_ms is not None
    ]
    if lags:
        extra = float(np.median(lags))
        if extra >= LAG_MS:
            steps = max(1, round(extra / 20.0)) * 20
            gap.findings.append(
                f"The real motors run about {extra:.0f} ms further behind their targets than the "
                f"simulated ones: train with command delay, and check up with `--delay {steps}`."
            )
        elif extra <= -LAG_MS:
            gap.findings.append(
                f"The real motors follow their targets about {-extra:.0f} ms sooner than the "
                "simulated ones: the simulation's gains or joint damping are likely off."
            )
    ranges = [
        j
        for j in gap.joints
        if j.sim_range > 0.1 and abs(j.real_range / j.sim_range - 1) > RANGE_SHARE
    ]
    if ranges:
        worst = max(ranges, key=lambda j: abs(j.real_range / j.sim_range - 1))
        change = worst.real_range / worst.sim_range - 1
        gap.findings.append(
            f"{len(ranges)} joint(s) move differently; most the {joint_text(worst.joint)}, "
            f"{abs(change):.0%} {'less' if change < 0 else 'more'} on the real robot: check its "
            "gains, torque limit and friction."
        )
    offsets = [j for j in gap.joints if abs(j.offset) > OFFSET_RAD]
    if offsets:
        worst = max(offsets, key=lambda j: abs(j.offset))
        gap.findings.append(
            f"The {joint_text(worst.joint)} sits {math.degrees(worst.offset):+.0f}° from where it "
            "does in simulation: check its zero (encoder offset) and the default pose."
        )
    if gap.real_step_hz and gap.sim_step_hz:
        change = gap.real_step_hz / gap.sim_step_hz - 1
        if abs(change) > STEP_SHARE:
            gap.findings.append(
                f"It steps {abs(change):.0%} {'slower' if change < 0 else 'faster'} on the real "
                f"robot ({gap.real_step_hz:g} against {gap.sim_step_hz:g} Hz)."
            )
    return gap


def _rounded(value: float | None, digits: int = 0) -> float | None:
    return None if value is None else round(value, digits)
