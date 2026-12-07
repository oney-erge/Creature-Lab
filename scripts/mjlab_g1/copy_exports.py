#!/usr/bin/env python3
"""Keep every ONNX policy mjlab exports during a training run.

mjlab's velocity runner exports ``<run>/<run>.onnx`` each time it saves a checkpoint (every 50
iterations), over the same file name, so only the last one survives. This watches a training
``logs`` folder and copies each new version to ``exports/step_<iteration>.onnx``, so that
``creature-lab robots watch exports ...`` can test every checkpoint.

A version is copied only when its file has been still for a few seconds (the export is not atomic)
and its content is new. The iteration is the highest ``model_<n>.pt`` beside it: mjlab saves the
checkpoint first and exports the policy straight after.

    python copy_exports.py logs exports --stop-file train.done
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import time
from pathlib import Path

STILL_FOR_S = 8.0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iteration(run: Path) -> int | None:
    found = [
        int(match.group(1))
        for item in run.glob("model_*.pt")
        if (match := re.fullmatch(r"model_(\d+)\.pt", item.name))
    ]
    return max(found) if found else None


def sweep(logs: Path, out: Path, seen: set[str], *, now: float | None = None) -> list[Path]:
    """Copy every run's current ONNX if it is still and new. Returns the files written."""
    clock = time.time() if now is None else now
    written: list[Path] = []
    for run in sorted(p for p in logs.glob("**/*") if p.is_dir()):
        onnx = run / f"{run.name}.onnx"
        if not onnx.is_file() or clock - onnx.stat().st_mtime < STILL_FOR_S:
            continue
        digest = _sha(onnx)
        iteration = _iteration(run)
        if digest in seen or iteration is None:
            continue
        out.mkdir(parents=True, exist_ok=True)
        target = out / f"step_{iteration:05d}.onnx"
        shutil.copyfile(onnx, target)
        seen.add(digest)
        written.append(target)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("exports", type=Path)
    parser.add_argument(
        "--stop-file", type=Path, help="Stop (after one last sweep) when this exists."
    )
    parser.add_argument("--interval", type=float, default=15.0)
    options = parser.parse_args()
    seen: set[str] = set()
    while True:
        stopping = options.stop_file is not None and options.stop_file.exists()
        for path in sweep(
            options.logs, options.exports, seen, now=time.time() + (STILL_FOR_S if stopping else 0)
        ):
            print(f"{time.strftime('%H:%M:%S')} kept {path.name}", flush=True)
        if stopping:
            return 0
        time.sleep(options.interval)


if __name__ == "__main__":
    sys.exit(main())
