"""Run paired walks on a ramp with delayed motor commands. One CSV row per trial."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from creature_lab.robots.analysis import analyze
from creature_lab.robots.api import run_scenario
from creature_lab.robots.catalog import CONTROL_HZ, robot_info
from creature_lab.robots.checkup import START_NOISE_RAD
from creature_lab.robots.terrain import course, layout
from creature_lab.robots.types import Scenario


def trial(params):
    robot, policy, slope, delay, repeat = params
    info = robot_info(robot)
    ramp = next(t for t in course(info.height_cm) if t.kind == "ramp")
    terrain = ramp.model_copy(update={"level": slope}) if slope else None
    case = Scenario(
        robot=robot,
        policy=policy,
        command=info.walk_command,
        terrain=terrain,
        delay_ms=delay,
        repeat=repeat,
        start_noise_rad=START_NOISE_RAD if repeat else 0,
        seed=20261226,
    )
    run = run_scenario(case)
    result = analyze(run)
    # Use the same finish line for level ground and all slopes.
    faces = layout(ramp).faces()
    finish = faces[-1, 1]
    x, y = run.trunk_pos[:, :2].T
    in_course = (x >= ramp.start_m) & (x <= finish)
    left_course = bool((abs(y[in_course]) > faces[0, 3]).any())
    passed = not (result.fell or result.stalled or left_course) and x[-1] >= finish
    return dict(
        policy=policy,
        slope_deg=slope,
        delay_ms=delay,
        repeat=repeat,
        start=run.provenance["initial_state_sha256"],
        passed=int(passed),
        fell=int(result.fell),
        stalled=int(result.stalled),
        outside=int(left_course),
        finish_m=round(float(finish), 4),
        final_x_m=round(float(x[-1]), 5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot")
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--slopes", nargs="+", type=int, default=[0, 8, 16, 24])
    parser.add_argument("--delays", nargs="+", type=int, default=[0, 20, 40, 60])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(not 0 <= a <= 60 for a in args.slopes):
        parser.error("Slopes must be between 0 and 60 degrees.")
    if any(not 0 <= d <= 200 or (d * CONTROL_HZ) % 1000 for d in args.delays):
        parser.error("Delays must be whole control steps between 0 and 200 ms.")
    if not 1 <= args.repeats <= 50 or not 1 <= args.workers <= 32:
        parser.error("Use 1 to 50 trials and 1 to 32 workers.")
    for values in (args.slopes, args.delays, args.policies):
        if len(set(values)) != len(values):
            parser.error("Choose distinct slopes, delays and policies.")
    for key in args.policies:
        robot_info(args.robot).policy(key)
    tasks = [
        (args.robot, p, a, d, r)
        for a in args.slopes
        for d in args.delays
        for p in args.policies
        for r in range(args.repeats)
    ]
    starts = {}
    with (
        args.out.open("x", newline="", encoding="utf-8") as stream,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        for i, row in enumerate(pool.map(trial, tasks)):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            if starts.setdefault(row["repeat"], row["start"]) != row["start"]:
                raise ValueError("Unmatched initial states")
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
