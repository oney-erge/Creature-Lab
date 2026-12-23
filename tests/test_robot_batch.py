"""Many simulations at a time: the same results, clear failures, and no worker left behind."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from pack_helpers import copy_example

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots import batch, checkup  # noqa: E402
from creature_lab.robots.batch import Simulations, WorkerStopped, files_unchanged, once  # noqa: E402
from creature_lab.robots.checkup import planned_steps, run_checkup  # noqa: E402
from creature_lab.robots.pack import PackError, register_pack  # noqa: E402
from creature_lab.robots.terrain import course  # noqa: E402


def _where(_: int) -> int:
    return os.getpid()


def _refuse(_: int) -> None:
    raise PackError(["no trunk", "no motors"])


def _vanish(_: int) -> None:
    os._exit(7)


@pytest.fixture
def robot(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    register_pack(copy_example(tmp_path / "mine"))
    return "stick_biped"


def test_files_are_read_once_in_a_batch_and_again_outside_it():
    reads = []

    def read() -> int:
        reads.append(1)
        return len(reads)

    assert (once("a", read), once("a", read)) == (1, 2)
    with files_unchanged():
        assert (once("a", read), once("a", read)) == (3, 3)
        with files_unchanged():  # a batch inside a batch shares it
            assert once("a", read) == 3
        assert once("b", read) == 4
    assert once("a", read) == 5


def test_a_model_from_a_batch_is_the_callers_own(robot):
    from creature_lab.robots.api import make_robot
    from creature_lab.robots.types import Scenario

    with files_unchanged():
        slippery = make_robot(Scenario(robot=robot, policy="stand", grip=0.1))
        plain = make_robot(Scenario(robot=robot, policy="stand"))
    assert slippery.model.geom_friction[0, 0] == pytest.approx(
        0.1 * plain.model.geom_friction[0, 0]
    )


def test_one_worker_runs_here_and_only_when_asked():
    ran = []
    with Simulations(1) as sims:
        task = sims.submit(ran.append, "now")
        assert ran == []
        task.result(), task.result()
        assert ran == ["now"]
        assert list(sims.map(_where, [0, 1])) == [os.getpid()] * 2


def test_the_checkup_is_the_same_for_any_number_of_workers(robot, tmp_path, monkeypatch):
    # A short plan (it is made here, not in the workers): one of each kind of row.
    monkeypatch.setattr(checkup, "DIRECTION_PHASES", 1)
    monkeypatch.setattr(checkup, "DELAYS_MS", (40.0,))
    monkeypatch.setattr(checkup, "course", lambda height_cm: course(height_cm)[:1])
    monkeypatch.setattr(checkup, "MANEUVERS", {"turn_left": "Turn left"})
    said: dict[int, list[str]] = {1: [], 2: []}
    for workers, lines in said.items():
        folder = tmp_path / str(workers)
        run_checkup(
            robot, "stand", folder, workers=workers, progress=lines.append, phases=1, repeats=2
        )
    one, two = tmp_path / "1", tmp_path / "2"
    assert json.loads((one / "checkup.json").read_text("utf-8")) == json.loads(
        (two / "checkup.json").read_text("utf-8")
    )
    names = sorted(folder.name for folder in (one / "runs").iterdir())
    assert names == sorted(folder.name for folder in (two / "runs").iterdir())
    for name in names:
        with (
            np.load(one / "runs" / name / "states.npz") as a,
            np.load(two / "runs" / name / "states.npz") as b,
        ):
            assert all(a[key].tobytes() == b[key].tobytes() for key in a.files), name
    # The app's progress bar counts these lines against the plan (this robot has one policy).
    assert said[1] == said[2]
    assert len(said[1]) == planned_steps(robot)


def test_an_error_in_a_worker_comes_back_whole():
    with Simulations(2) as sims, pytest.raises(PackError) as caught:
        sims.submit(_refuse, 0).result()
    assert caught.value.problems == ["no trunk", "no motors"]


def test_a_worker_that_dies_says_what_to_do():
    with Simulations(2) as sims, pytest.raises(WorkerStopped, match="--workers 1"):
        sims.submit(_vanish, 0).result()


def test_a_plugin_declared_in_this_session_keeps_the_batch_here():
    from creature_lab.robots.plugins import disturbance

    @disturbance(label="A nudge")
    def nudge_in_a_notebook(world, t):
        """Defined in no file, so another process could not load it."""

    with Simulations(4) as sims:
        assert sims.workers == 1


def test_the_number_of_workers_can_be_set_and_is_checked(monkeypatch):
    monkeypatch.setenv(batch.ENV_WORKERS, "3")
    assert Simulations(None).workers == 3
    monkeypatch.setenv(batch.ENV_WORKERS, "many")
    with pytest.raises(ValueError, match="CREATURE_LAB_WORKERS"):
        Simulations(None)
    monkeypatch.delenv(batch.ENV_WORKERS)
    assert 1 <= Simulations(None).workers <= batch.MAX_WORKERS
    with pytest.raises(ValueError, match="1 or more"):
        Simulations(0)


_PARENT = """
import sys, time
from pathlib import Path
from creature_lab.robots.batch import Simulations

def beat(path):
    while True:
        with open(path, "a") as handle:
            handle.write(".")
        time.sleep(0.05)

if __name__ == "__main__":
    with Simulations(2) as sims:
        [sims.submit(beat, path) for path in sys.argv[1:]]
        time.sleep(120)
"""


def test_workers_end_when_their_parent_is_killed(tmp_path):
    """Stopping a check-up in the app terminates its process, which cannot clean up after itself."""
    script = tmp_path / "parent.py"
    script.write_text(_PARENT, encoding="utf-8")
    beats = [tmp_path / "a", tmp_path / "b"]
    root = str(Path(batch.__file__).resolve().parents[2])
    parent = subprocess.Popen(
        [sys.executable, str(script), *map(str, beats)], env={**os.environ, "PYTHONPATH": root}
    )

    def wait_for(done, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if done():
                return True
            time.sleep(0.1)
        return False

    def quiet() -> bool:
        before = [beat.stat().st_size for beat in beats]
        time.sleep(1.0)  # twenty beats
        return before == [beat.stat().st_size for beat in beats]

    try:
        assert wait_for(lambda: all(beat.exists() for beat in beats), 60), "the workers started"
        assert not quiet()
    finally:
        parent.kill()
        parent.wait(timeout=10)
    assert wait_for(quiet, 15), "a worker outlived its parent"
