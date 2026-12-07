#!/usr/bin/env python3
"""Do the three systems give the same answer? Compares the verdict files of a release smoke run.

Each system writes ``verdict.json`` (see ``.github/workflows/release-smoke.yml``): the sample's
status and the status and measured numbers of the saved G1 test. A physics result can move a little
between machines, so the statuses must be identical and the measured numbers close:

- every status equal on every system;
- for a robot that kept going, the distance within ``--distance`` metres; for one that fell, the
  fall time within ``--time`` seconds. Where a fallen body ends up is not compared: it slides
  differently on each system (2.7 to 3.3 m for the same fall at 4.56 s on 0.7.0).

Every pair of systems is compared, not each with the first.

Exit 0 when they agree, 1 when they do not (with a table of what differs), 2 for a missing file.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path


def load(folder: Path) -> dict[str, dict]:
    files = sorted(folder.glob("**/verdict*.json"))
    if len(files) < 2:
        raise FileNotFoundError(f"need at least two verdict files in {folder}, found {len(files)}")
    return {
        json.loads(f.read_text(encoding="utf-8"))["os"]: json.loads(f.read_text("utf-8"))
        for f in files
    }


def disagreements(verdicts: dict[str, dict], distance: float, time: float) -> list[str]:
    problems: list[str] = []
    for one, two in combinations(sorted(verdicts), 2):
        first, other = verdicts[one], verdicts[two]
        for key in ("sample_status", "g1_status"):
            if first.get(key) != other.get(key):
                problems.append(
                    f"{key}: {one} says {first.get(key)!r}, {two} says {other.get(key)!r}"
                )
        for who in ("candidate", "reference"):
            a, b = first.get("g1", {}).get(who), other.get("g1", {}).get(who)
            if not a or not b:
                continue
            if a["outcome"] != b["outcome"]:
                problems.append(f"g1 {who} outcome: {one} {a['outcome']}, {two} {b['outcome']}")
            elif a["outcome"] == "fell":
                if (
                    a.get("fall_time_s") is not None
                    and b.get("fall_time_s") is not None
                    and abs(a["fall_time_s"] - b["fall_time_s"]) > time
                ):
                    problems.append(
                        f"g1 {who} fall time: {one} {a['fall_time_s']} s, "
                        f"{two} {b['fall_time_s']} s"
                    )
            elif abs(a["distance_m"] - b["distance_m"]) > distance:
                problems.append(
                    f"g1 {who} distance: {one} {a['distance_m']} m, {two} {b['distance_m']} m"
                )
    return problems


def table(verdicts: dict[str, dict]) -> str:
    lines = [
        "| System | Install + sample | Sample | G1 400 N test | Strong-shove | Small-shove |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for system, v in sorted(verdicts.items()):
        g1 = v.get("g1", {})
        cand, ref = g1.get("candidate", {}), g1.get("reference", {})
        lines.append(
            f"| {system} | {v.get('install_and_sample_s', '?')} s | {v.get('sample_status')} | "
            f"{v.get('g1_status')} | "
            f"{cand.get('outcome')} {cand.get('distance_m')} m | "
            f"{ref.get('outcome')} {ref.get('distance_m')} m |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--distance", type=float, default=0.5, help="metres a walk may differ by")
    parser.add_argument("--time", type=float, default=0.3, help="seconds a fall may differ by")
    options = parser.parse_args()
    try:
        verdicts = load(options.folder)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    print(table(verdicts))
    problems = disagreements(verdicts, options.distance, options.time)
    for line in problems:
        print(f"DIFFERS: {line}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
