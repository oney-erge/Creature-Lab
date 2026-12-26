"""A reference trace: what the training environment saw, checked against the pack."""

from __future__ import annotations

import numpy as np
import pytest
from pack_helpers import copy_example, make_policy_module
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.pack import Pack, load_pack  # noqa: E402
from creature_lab.robots.trace import TraceError, check_trace, record_trace  # noqa: E402

runner = CliRunner()


@pytest.fixture
def pack(tmp_path, monkeypatch):
    """The example robot with a policy that answers something (not all zeros)."""
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    folder = copy_example(tmp_path / "pack")
    weights = np.random.default_rng(3).normal(size=(27, 6)) * 0.15
    (folder / "policy.onnx").write_bytes(make_policy_module().policy_bytes(weights, np.zeros(6)))
    return load_pack(folder)


@pytest.fixture
def trace(pack, tmp_path):
    return record_trace(pack, "stand", tmp_path / "trace.npz", seconds=2.0)


def _with(pack: Pack, **changes) -> Pack:
    return Pack(pack.spec.model_copy(update=changes), pack.folder)


def _scaled(value, factor):
    return [v * factor for v in value] if isinstance(value, list) else value * factor


def test_a_trace_from_the_pack_itself_matches_in_every_part(pack, trace):
    report = check_trace(pack, "stand", trace)

    assert report.ok and report.steps == 100
    text = report.summary()
    assert (
        "6 joints in the same order" in text
        and "the policy file gives the recorded actions" in text
    )
    assert "the joint targets" in text and "projected_gravity matches" in text


def test_trace_records_the_velocity_history_the_policy_received(pack, tmp_path):
    terms = pack.spec.observation
    velocity = terms[0].model_copy(update={"term": "base_lin_vel", "scale": 1.0, "history": 2})
    # Replace two three-value terms with two consecutive velocity samples.
    moving = _with(pack, observation=[velocity, terms[1], *terms[3:]])
    path = record_trace(moving, "stand", tmp_path / "velocity.npz", seconds=1.0)
    with np.load(path) as data:
        obs = data["obs"]
        assert np.max(np.abs(np.diff(obs[:, 3:6], axis=0))) > 0.01
        np.testing.assert_array_equal(obs[1:, :3], obs[:-1, 3:6])
    report = check_trace(moving, "stand", path)
    assert report.ok, report.summary()


def test_flipped_gravity_is_named_with_the_axis_and_the_numbers(pack, trace):
    flipped = [
        t.model_copy(update={"scale": _scaled(t.scale, -1.0)})
        if t.term == "projected_gravity"
        else t
        for t in pack.spec.observation
    ]

    report = check_trace(_with(pack, observation=flipped), "stand", trace)

    assert not report.ok
    finding = next(f for f in report.findings if "projected_gravity" in f.what)
    assert finding.what.endswith(", z") and finding.expected == "-1" and finding.measured == "1"
    assert "sign or the frame of gravity" in finding.likely


def test_a_joint_order_that_differs_is_named_by_the_first_joint(pack, trace):
    names = list(pack.spec.joints)
    reordered = {n: pack.spec.joints[n] for n in [names[1], names[0], *names[2:]]}

    report = check_trace(_with(pack, joints=reordered), "stand", trace)

    order = next(f for f in report.findings if f.what == "joint order")
    assert f"joint 0 is {names[0]} in the trace and {names[1]} in the pack" in order.measured


def test_a_wrong_scale_is_found_in_the_joint_target_and_a_wrong_velocity_scale_in_the_term(
    pack, trace
):
    joints = {
        n: j.model_copy(update={"action_scale": (j.action_scale or pack.spec.action_scale) * 2})
        for n, j in pack.spec.joints.items()
    }
    fast = [
        t.model_copy(update={"scale": _scaled(t.scale, 20.0)}) if t.term == "joint_vel" else t
        for t in pack.spec.observation
    ]

    targets = check_trace(
        _with(pack, joints=joints, action_scale=pack.spec.action_scale * 2), "stand", trace
    )
    velocity = check_trace(_with(pack, observation=fast), "stand", trace)

    assert any(
        f.what.startswith("joint target") and "action_scale" in f.likely for f in targets.findings
    )
    assert any("joint_vel" in f.what and "joint_vel scale" in f.likely for f in velocity.findings)


def test_a_policy_file_that_is_not_the_training_network_is_found(pack, trace):
    other = np.random.default_rng(9).normal(size=(27, 6)) * 0.15
    (pack.folder / "policy.onnx").write_bytes(make_policy_module().policy_bytes(other, np.zeros(6)))

    report = check_trace(pack, "stand", trace)

    action = next(f for f in report.findings if f.what.startswith("the policy's action"))
    assert "not the network that produced the trace" in action.likely
    assert "the policy file gives the recorded actions" not in report.summary()


def test_an_observation_of_the_wrong_length_is_named_term_by_term(pack, trace):
    shorter = [t for t in pack.spec.observation if t.term != "last_action"]

    report = check_trace(_with(pack, observation=shorter), "stand", trace)

    length = next(f for f in report.findings if f.what == "observation length")
    assert "27 numbers" in length.expected and "last_action" not in length.measured


def test_a_trace_that_cannot_be_used_says_what_is_missing(pack, trace, tmp_path):
    with np.load(trace) as data:
        arrays = {name: data[name] for name in data.files}
    np.savez(tmp_path / "no_obs.npz", **{k: v for k, v in arrays.items() if k != "obs"})
    np.savez(tmp_path / "short.npz", **{**arrays, "qpos": arrays["qpos"][:, :-1]})

    with pytest.raises(TraceError, match="lacks obs"):
        check_trace(pack, "stand", tmp_path / "no_obs.npz")
    with pytest.raises(TraceError, match="positions and"):
        check_trace(pack, "stand", tmp_path / "short.npz")
    with pytest.raises(TraceError, match="no trace file"):
        check_trace(pack, "stand", tmp_path / "missing.npz")
    (tmp_path / "junk.npz").write_text("not a zip", encoding="utf-8")
    with pytest.raises(TraceError, match="not a readable"):
        check_trace(pack, "stand", tmp_path / "junk.npz")


def test_the_commands_record_a_trace_and_check_a_pack_against_it(pack, tmp_path):
    out = tmp_path / "t.npz"
    recorded = runner.invoke(
        robots_app, ["record-trace", str(pack.folder), "--out", str(out), "--seconds", "2"]
    )
    good = runner.invoke(robots_app, ["validate", str(pack.folder), "--trace", str(out)])
    assert recorded.exit_code == 0 and out.is_file(), recorded.stdout
    assert good.exit_code == 0 and "The trace matches" in " ".join(good.stdout.split())

    other = np.random.default_rng(11).normal(size=(27, 6)) * 0.15
    (pack.folder / "policy.onnx").write_bytes(make_policy_module().policy_bytes(other, np.zeros(6)))
    bad = runner.invoke(robots_app, ["validate", str(pack.folder), "--trace", str(out)])
    assert bad.exit_code == 1 and "does not match" in " ".join(bad.stdout.split())
    missing = runner.invoke(
        robots_app, ["validate", str(pack.folder), "--trace", str(tmp_path / "x.npz")]
    )
    assert missing.exit_code == 2 and "no trace file" in " ".join(missing.stdout.split())
