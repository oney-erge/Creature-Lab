"""The copier that keeps every ONNX policy mjlab exports during a training run."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "mjlab_g1" / "copy_exports.py"
spec = importlib.util.spec_from_file_location("copy_exports", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _save(
    run: Path, iteration: int, content: bytes, *, age: float = 60.0, now: float = 1_000_000.0
):
    """What mjlab does at a save: a checkpoint, then the policy over the same ONNX file."""
    run.mkdir(parents=True, exist_ok=True)
    (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
    onnx = run / f"{run.name}.onnx"
    onnx.write_bytes(content)
    os.utime(onnx, (now - age, now - age))


def test_each_new_export_is_kept_under_its_iteration(tmp_path):
    run = tmp_path / "logs" / "rsl_rl" / "g1" / "2026-12-06_chart"
    out, seen, now = tmp_path / "exports", set(), 1_000_000.0

    _save(run, 50, b"policy at 50")
    assert [p.name for p in module.sweep(tmp_path / "logs", out, seen, now=now)] == [
        "step_00050.onnx"
    ]
    assert module.sweep(tmp_path / "logs", out, seen, now=now) == []  # nothing new

    _save(run, 100, b"policy at 100")  # the same file name, over the old one
    _save(run, 150, b"policy at 150")
    kept = module.sweep(tmp_path / "logs", out, seen, now=now)

    assert [p.name for p in kept] == ["step_00150.onnx"]  # iteration 100's version was overwritten
    assert (out / "step_00050.onnx").read_bytes() == b"policy at 50"
    assert (out / "step_00150.onnx").read_bytes() == b"policy at 150"


def test_a_file_still_being_written_waits_and_identical_content_is_not_kept_twice(tmp_path):
    run = tmp_path / "logs" / "run"
    out, seen = tmp_path / "exports", set()
    _save(run, 50, b"same", age=2.0)  # written two seconds ago: the export may be half done

    assert module.sweep(tmp_path / "logs", out, seen, now=1_000_000.0) == []

    _save(run, 50, b"same", age=60.0)
    assert len(module.sweep(tmp_path / "logs", out, seen, now=1_000_000.0)) == 1
    _save(run, 100, b"same", age=60.0)  # a later save that produced the same bytes
    assert module.sweep(tmp_path / "logs", out, seen, now=1_000_000.0) == []


def test_a_run_with_no_checkpoint_yet_is_skipped_and_the_exports_sort_in_training_order(tmp_path):
    out, seen = tmp_path / "exports", set()
    run = tmp_path / "logs" / "run"
    run.mkdir(parents=True)
    (run / "run.onnx").write_bytes(b"orphan")
    os.utime(run / "run.onnx", (1.0, 1.0))
    assert module.sweep(tmp_path / "logs", out, seen, now=1_000_000.0) == []

    for iteration in (50, 100, 1500):
        _save(run, iteration, f"p{iteration}".encode())
        module.sweep(tmp_path / "logs", out, seen, now=1_000_000.0)
    assert sorted(p.name for p in out.glob("*.onnx")) == [
        "step_00050.onnx",
        "step_00100.onnx",
        "step_01500.onnx",
    ]
