"""Sandbox plug-ins: declaring them, their settings, running them, loading them from folders."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from robot_helpers import synthetic_run

from creature_lab.robots import plugins
from creature_lab.robots.analysis import analyze
from creature_lab.robots.plugins import (
    Finding,
    PluginError,
    disturbance,
    fall_rule,
    parse_spec,
    resolve,
    technique,
)
from creature_lab.robots.types import PluginUse, Scenario

# ---- declaring and settings --------------------------------------------------------------------


def test_a_plugin_gets_its_name_label_and_settings_from_the_declaration():
    @disturbance(label="A tailwind", params={"force_n": 40.0, "start_s": 3})
    def tailwind(world, t, force_n, start_s):
        """A steady push from behind."""

    found = plugins.get("disturbance", "tailwind")
    assert (found.label, found.short, found.summary) == (
        "A tailwind",
        "a tailwind",
        "A steady push from behind.",
    )
    assert found.params == {"force_n": 40.0, "start_s": 3} and found.source == plugins.SESSION

    @technique
    class LowPassFilter:
        """Smooths actions."""

    assert plugins.get("technique", "low_pass_filter").short == "with low pass filter"


def test_bad_declarations_are_refused_in_plain_words():
    with pytest.raises(PluginError, match="lowercase"):
        disturbance(lambda world, t: None, name="Bad Name")
    with pytest.raises(PluginError, match="number, text or bool"):
        disturbance(lambda world, t: None, name="listy", params={"items": [1, 2]})
    with pytest.raises(PluginError, match="a fall rule is a function"):

        @fall_rule
        class NotAFunction:
            pass


def test_settings_are_filled_from_defaults_and_typed_by_them():
    @disturbance(params={"force_n": 40.0, "steps": 3, "on": True, "side": "left"})
    def knobs(world, t, force_n, steps, on, side):
        pass

    assert resolve("disturbance", "knobs").params == {
        "force_n": 40.0,
        "steps": 3,
        "on": True,
        "side": "left",
    }
    use = parse_spec("disturbance", "knobs:force_n=12,steps=5,on=false,side=right")
    assert use == PluginUse(
        name="knobs", params={"force_n": 12.0, "steps": 5, "on": False, "side": "right"}
    )
    assert use.text() == "knobs(force_n=12, on=False, side=right, steps=5)"
    with pytest.raises(PluginError, match="no setting speed"):
        resolve("disturbance", "knobs", {"speed": 1})
    with pytest.raises(PluginError, match="is a number"):
        parse_spec("disturbance", "knobs:force_n=lots")
    with pytest.raises(PluginError, match="name=value"):
        parse_spec("disturbance", "knobs:force_n")
    with pytest.raises(PluginError, match="no disturbance called 'nothing'"):
        resolve("disturbance", "nothing")


def test_a_scenario_without_plugins_hashes_as_it_did_before_they_existed():
    plain = Scenario(robot="microduck", policy="velstand", push_n=3.0)
    assert "disturbances" not in plain.model_dump(exclude_defaults=True)
    with_moon = plain.model_copy(update={"disturbances": [PluginUse(name="moon")]})
    with_more = plain.model_copy(
        update={"disturbances": [PluginUse(name="moon", params={"gravity_scale": 0.3})]}
    )
    assert len({plain.digest(), with_moon.digest(), with_more.digest()}) == 3


# ---- fall rules (no simulator needed) ------------------------------------------------------------


def test_a_fall_rule_adds_evidence_and_explains_a_fall_only_when_the_rules_could_not():
    @fall_rule
    def knees(run, analysis):
        return Finding(
            "The knees folded first.",
            evidence=[("Knees", "folded", "both past 120 degrees")],
            explains_fall=True,
        )

    unclear = analyze(synthetic_run(fall_at=5.0))
    assert unclear.cause == "custom" and unclear.cause_text == "The knees folded first."
    assert ("Knees", "folded") in [(item.label, item.value) for item in unclear.evidence]
    pushed = analyze(synthetic_run(fall_at=4.4, push_n=6.0, push_at=4.0, pushed_outside=True))
    assert pushed.cause == "pushed"  # the built-in explanation stands
    assert any(item.label == "Knees" for item in pushed.evidence)
    walked = analyze(synthetic_run())
    assert not walked.fell and walked.cause is None


def test_a_broken_fall_rule_shows_up_as_evidence_instead_of_breaking_the_analysis():
    @fall_rule
    def broken(run, analysis):
        raise RuntimeError("index out of range")

    @fall_rule
    def wrong_type(run, analysis):
        return "a string"

    result = analyze(synthetic_run(fall_at=5.0))
    failed = {item.label: item.detail for item in result.evidence if item.value == "failed"}
    assert failed["Fall rule broken"] == "index out of range"
    assert "Finding or None" in failed["Fall rule wrong_type"]
    assert result.fell


def test_a_fall_with_a_disturbance_on_and_no_other_cause_points_at_the_disturbance():
    run = synthetic_run(fall_at=5.0)
    run.scenario = run.scenario.model_copy(update={"disturbances": [PluginUse(name="breeze")]})
    result = analyze(run)
    assert result.cause == "custom" and "sandbox disturbance acting on it: breeze" in (
        result.cause_text or ""
    )
    assert any(item.label == "Sandbox plug-ins" for item in result.evidence)


def test_the_shipped_examples_load_with_their_menu_flags():
    plugins.load_plugins(force=True)
    loaded = {(p.kind, p.name): p for p in plugins.plugins()}
    for name in ("moon", "gust", "random_kicks"):
        assert ("disturbance", name) in loaded
    assert ("technique", "smooth_actions") in loaded and ("technique", "sensor_noise") in loaded
    assert ("fall_rule", "fall_direction") in loaded
    assert not loaded[("disturbance", "random_kicks")].menu
    assert loaded[("disturbance", "moon")].source == plugins.EXAMPLES


# ---- folders -------------------------------------------------------------------------------------


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(plugins.ENV_FOLDERS, raising=False)
    return tmp_path


def _write(folder, name: str, body: str):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("from creature_lab.sandbox import disturbance, technique\n" + body, "utf-8")
    return path


def test_an_added_folder_loads_now_and_later_and_a_broken_file_does_not_stop_the_rest(cache):
    folder = cache / "mine"
    good = _write(folder, "good.py", "@disturbance\ndef shake(world, t):\n    pass\n")
    _write(folder, "broken.py", "this is not python\n")
    with pytest.raises(PluginError, match="broken.py"):
        plugins.add_folder(folder)  # a broken file is caught when the folder is added

    (folder / "broken.py").unlink()
    plugins.add_folder(folder)
    assert json.loads(plugins.registry_path().read_text())["folders"] == [str(folder.resolve())]
    shake = plugins.get("disturbance", "shake")
    assert shake.source == str(good) and shake.source_sha256 and len(shake.source_sha256) == 64

    _write(folder, "broken.py", "raise ValueError('nope')\n")
    failed = plugins.load_plugins(force=True)
    assert "ValueError: nope" in failed[str(folder / "broken.py")]
    assert plugins.get("disturbance", "shake")  # the good file still loaded

    plugins.remove_folder(folder)
    with pytest.raises(PluginError):
        plugins.get("disturbance", "shake")


def test_an_edited_plugin_file_is_picked_up_by_the_next_load(cache):
    folder = cache / "mine"
    path = _write(
        folder, "p.py", "@disturbance(params={'n': 1.0})\ndef nudge(world, t, n):\n    pass\n"
    )
    plugins.add_folder(folder)
    plugins.load_plugins()
    assert plugins.get("disturbance", "nudge").params == {"n": 1.0}
    _write(folder, "p.py", "@disturbance(params={'n': 2.0})\ndef nudge(world, t, n):\n    pass\n")
    later = path.stat().st_mtime_ns + 10_000_000
    os.utime(path, ns=(later, later))
    plugins.load_plugins()
    assert plugins.get("disturbance", "nudge").params == {"n": 2.0}


def test_the_environment_variable_adds_folders_without_registering_them(cache, monkeypatch):
    folder = cache / "env"
    _write(
        folder,
        "e.py",
        "@technique\ndef passthrough(observation, policy, ctx):\n"
        "    return policy.act(observation)\n",
    )
    monkeypatch.setenv(plugins.ENV_FOLDERS, str(folder))
    plugins.load_plugins(force=True)
    assert plugins.get("technique", "passthrough")
    assert plugins.added_folders() == []


def test_two_sources_cannot_claim_one_name(cache):
    _write(cache / "a", "a.py", "@disturbance\ndef twin(world, t):\n    pass\n")
    _write(cache / "b", "b.py", "@disturbance\ndef twin(world, t):\n    pass\n")
    plugins.add_folder(cache / "a")
    with pytest.raises(PluginError, match="already comes from"):
        plugins.add_folder(cache / "b")


# ---- in the simulator ----------------------------------------------------------------------------

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from pack_helpers import copy_example  # noqa: E402

from creature_lab.robots.pack import register_pack  # noqa: E402


@pytest.fixture
def stick_biped(cache):
    folder = copy_example(cache / "pack")
    register_pack(folder)
    return folder


def _run(**fields):
    from creature_lab.sandbox import run_test

    fields.setdefault("seconds", 2.0)
    return run_test("stick_biped", **fields)


def test_a_disturbance_pushes_every_step_and_the_push_ends_with_the_step(stick_biped):
    seen = []

    @disturbance(params={"force_n": 50.0})
    class Breeze:
        """Pushes left."""

        def __init__(self, force_n):
            self.force = force_n

        def setup(self, world):
            seen.append(("setup", world.robot, round(world.mass_kg, 1)))

        def step(self, world, t):
            seen.append(t)
            world.push((0.0, self.force, 0.0))

    run, why = _run(disturbances=["breeze"])
    assert seen[0] == ("setup", "stick_biped", 6.4) and len(seen) == 1 + 100  # 2 s at 50 Hz
    assert seen[1:3] == [0.0, 0.02]
    assert why.fell and run.trunk_pos[-1, 1] > 0.2  # pushed over to its left
    assert run.provenance["plugins"] == [
        {
            "kind": "disturbance",
            "name": "breeze",
            "params": {"force_n": 50.0},
            "source": plugins.SESSION,
            "sha256": None,
        }
    ]
    plain, _ = _run()
    assert not analyze(plain).fell


def test_moon_gravity_and_a_gust_from_one_side_do_what_they_say(stick_biped):
    run, why = _run(disturbances=["gust:from_side=right,weight_fraction=0.5,start_s=0.2"])
    assert why.fell and run.trunk_pos[-1, 1] > 0.2  # wind from the right: over to the left
    assert next(item for item in why.evidence if item.label == "Fell").value == "to its left"

    @disturbance
    class Probe:
        def setup(self, world):
            Probe.gravity = float(world.model.opt.gravity[2])

    _run(disturbances=["moon", "probe"])
    assert Probe.gravity == pytest.approx(-9.81 * 0.165)


def test_a_technique_sees_every_observation_and_may_change_the_action(stick_biped):
    calls = []

    @technique(params={"scale": 0.0})
    def frozen(observation, policy, ctx, scale):
        calls.append((ctx.time_s, ctx.robot, observation.shape))
        return policy.act(observation) * scale

    run, _ = _run(techniques=["frozen"])
    assert len(calls) == 100 and calls[0] == (0.0, "stick_biped", (27,))
    assert calls[1][0] == pytest.approx(0.02)
    assert run.provenance["plugins"][0]["name"] == "frozen"


def test_a_technique_that_calls_the_policy_twice_or_reshapes_the_action_is_stopped(stick_biped):
    @technique
    def greedy(observation, policy, ctx):
        policy.act(observation)
        return policy.act(observation)

    with pytest.raises(PluginError, match="called the policy twice"):
        _run(techniques=["greedy"])

    @technique
    def shrink(observation, policy, ctx):
        return policy.act(observation)[:2]

    with pytest.raises(PluginError, match="shape"):
        _run(techniques=["shrink"])


def test_techniques_stack_innermost_first(stick_biped):
    order = []

    @technique
    def inner(observation, policy, ctx):
        order.append("inner")
        return policy.act(observation)

    @technique
    def outer(observation, policy, ctx):
        order.append("outer")
        return policy.act(observation)

    _run(techniques=["inner", "outer"], seconds=0.04)
    assert order == ["outer", "inner", "outer", "inner"]


def test_random_disturbances_are_the_same_every_time_and_change_with_the_settings(stick_biped):
    spec = "random_kicks:weight_fraction=0.4,start_s=0.2,every_s=0.3"
    first, _ = _run(disturbances=[spec])
    again, _ = _run(disturbances=[spec])
    other, _ = _run(disturbances=[spec + ",kick_s=0.15"])
    assert np.array_equal(first.qpos, again.qpos)
    assert not np.array_equal(first.qpos, other.qpos)


def test_a_robot_that_is_not_downloaded_needs_its_license_accepted(cache):
    from creature_lab.sandbox import LicenseNotAccepted, download_robot, run_test

    with pytest.raises(LicenseNotAccepted) as refused:
        run_test("microduck")
    assert "CC BY-NC-SA" in refused.value.notice
    with pytest.raises(LicenseNotAccepted):
        download_robot("microduck")  # no network: it stops at the license


def test_a_checkup_with_a_technique_records_it_and_pairs_runs_safely(stick_biped):
    from creature_lab.robots.checkup import read_checkup, run_checkup, twin_key

    plugins.load_plugins()
    use = resolve("technique", "smooth_actions", {"keep": 0.6})
    out = stick_biped.parent / "checkup"
    result = run_checkup("stick_biped", "stand", out, techniques=[use])
    assert read_checkup(out).techniques == [use] and result.techniques == [use]
    saved = json.loads((out / "runs" / "baseline" / "robot_run.json").read_text())
    assert saved["scenario"]["techniques"] == [use.model_dump()]
    old = {k: v for k, v in saved["scenario"].items() if k not in ("disturbances", "techniques")}
    plain = {**old, "disturbances": [], "techniques": []}
    assert twin_key(old) == twin_key(plain)  # a run saved before plug-ins pairs with an empty one
    assert twin_key(saved["scenario"]) != twin_key(plain)
    hash(twin_key(saved["scenario"]))


def test_the_what_if_menu_offers_plugins_and_runs_them(stick_biped):
    from creature_lab.web.whatif import options, run_what_if

    run, _ = _run(push_n=30.0, push_at_s=1.0)
    folder = stick_biped.parent / "runs" / "shove"
    run.save(folder)
    scenario = json.loads((folder / "robot_run.json").read_text())["scenario"]
    keys = [o.key for o in options(scenario, "stick_biped")]
    assert {"disturbance_moon", "disturbance_gust", "technique_smooth_actions"} <= set(keys)
    assert "disturbance_random_kicks" not in keys and not any("fall_direction" in k for k in keys)

    made = run_what_if(folder, scenario, "stick_biped", "30 N shove", "disturbance_moon")
    moon = json.loads((made / "robot_run.json").read_text())["scenario"]
    assert moon["disturbances"] == [{"name": "moon", "params": {"gravity_scale": 0.165}}]
    assert moon["title"] == "30 N shove, on the Moon"
    assert "disturbance_moon" not in [o.key for o in options(moon, "stick_biped")]
