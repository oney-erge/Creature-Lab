"""The sample test: a first result in seconds, with nothing to download and no policy of your own.

A small two-legged robot ships with Creature Lab (the same one as ``examples/robot-pack``). The
sample holds it still under a 12 N shove, saves that as a regression test, and reruns the test on
a second checkpoint that leans to one side: it stands on its own, but the same shove now knocks
it over, so the test says *regression*, and the failure can be opened in the app. It is the whole
workflow (replay, save a test, rerun it on a checkpoint) on a robot whose files are all in the
package. It simulates a stand-still robot, not walking.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from creature_lab.robots.fetch import cache_root

KEY = "sample_biped"
#: The shove, in newtons, that the stand-still policy takes and the leaning checkpoint does not:
#: the leaning one falls from 10 N, the stand-still one holds up to 16 N.
SHOVE_N = 12.0
#: ``leaning.onnx`` is ``make_policy.policy_bytes`` with zero weights and this bias: both hips
#: rolled 0.3 rad, so the robot stands leaning toward the side the shove comes from.
LEANING_BIAS = (-0.3, 0.0, 0.0, -0.3, 0.0, 0.0)
_FILES = ("robot.toml", "stick_biped.xml", "policy.onnx", "leaning.onnx")


@dataclass
class SampleResult:
    folder: Path
    test_file: Path
    reference_run: Path
    status: str
    summary: str
    seconds: float


def sample_folder() -> Path:
    """Where the sample robot lives once unpacked (beside the download cache)."""
    return cache_root() / "sample" / KEY


def _unpack() -> Path:
    target = sample_folder()
    target.mkdir(parents=True, exist_ok=True)
    source = resources.files("creature_lab.robots").joinpath("data", "sample", KEY)
    for name in _FILES:
        data = source.joinpath(name).read_bytes()
        file = target / name
        if not file.is_file() or file.read_bytes() != data:
            file.write_bytes(data)
    return target


#: The sample's key before 0.8.1: the same as examples/robot-pack's, so the two clashed.
_OLD_KEY = "stick_biped"


def _forget_the_old_name() -> None:
    """A sample added by 0.8.0 or earlier was listed as stick_biped (from cache/sample/stick_biped):
    forget it and its checkpoint, so the README's example pack can use that name."""
    from creature_lab.robots.checkpoints import CheckpointError, remove_checkpoint
    from creature_lab.robots.pack import _read_registry, unregister_pack

    old = cache_root() / "sample" / _OLD_KEY
    listed = _read_registry().get(_OLD_KEY)
    if listed is None or Path(listed).resolve() != old.resolve():
        return  # a Stick biped the person added themselves: leave it
    try:
        remove_checkpoint(_OLD_KEY, "leaning")
    except (CheckpointError, KeyError):
        pass
    unregister_pack(_OLD_KEY)
    shutil.rmtree(old, ignore_errors=True)


def prepare_sample() -> Path:
    """Unpack the sample robot, add it to the robot list, and add its leaning checkpoint."""
    from creature_lab.robots.checkpoints import add_checkpoint
    from creature_lab.robots.pack import register_pack

    _forget_the_old_name()
    folder = _unpack()
    register_pack(folder)
    add_checkpoint(
        KEY, folder / "leaning.onnx", key="leaning", title="Leaning checkpoint", replace=True
    )
    return folder


def make_reference_test(out: Path):
    """Shove the stand-still policy with ``SHOVE_N`` newtons and save the run as a test. Returns
    the test and the file it was written to (``out/shove.test.json``)."""
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.recipe import save_test
    from creature_lab.robots.types import Scenario

    out = Path(out)
    scenario = Scenario(
        robot=KEY,
        policy="stand",
        seconds=6.0,
        push_n=SHOVE_N,
        push_at_s=2.0,
        title=f"{SHOVE_N:g} N shove",
    )
    run_scenario(scenario, save_to=out / "reference_run")
    return save_test(out / "reference_run", out / "shove.test.json", rule="stays_up")


def run_sample(out: Path, progress=None) -> SampleResult:
    """Run the whole workflow into ``out`` (a folder); returns where everything is."""
    import time

    from creature_lab.robots.recipe import run_test, write_result

    say = progress or (lambda message: None)
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    say("unpacking the stick biped (a 70 cm two-legged sample robot)")
    prepare_sample()

    say(f"shoving it with {SHOVE_N:g} N while it holds its pose")
    say("saving that as a regression test")
    test, path = make_reference_test(out)

    say("rerunning the test on a second checkpoint")
    result = run_test(test, "leaning", against="stand", out_dir=out / "rerun")
    write_result(result, out / "rerun")
    return SampleResult(
        folder=out,
        test_file=path,
        reference_run=out / "reference_run",
        status=result.status,
        summary=result.summary(),
        seconds=time.monotonic() - started,
    )


def forget_sample() -> list[str]:
    """Undo ``run_sample``: forget the robot and its checkpoint and delete the unpacked files.
    Returns what was removed, in words. Your own outputs folder is left alone."""
    from creature_lab.robots.checkpoints import CheckpointError, remove_checkpoint
    from creature_lab.robots.pack import _read_registry, unregister_pack

    removed: list[str] = []
    own = _read_registry().get(KEY)
    # Only the sample's own registration (a pack added under this key elsewhere is left alone).
    ours = own is not None and Path(own).resolve() == sample_folder().resolve()
    if ours:
        try:
            remove_checkpoint(KEY, "leaning")
            removed.append("the leaning checkpoint")
        except (CheckpointError, KeyError):
            pass
        unregister_pack(KEY)
        removed.append("the Sample biped from your robot list")
    if sample_folder().parent.exists():
        shutil.rmtree(sample_folder().parent, ignore_errors=True)
        removed.append("the unpacked sample files")
    return removed
