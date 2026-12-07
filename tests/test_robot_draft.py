"""Drafting a robot from what its documents say, checking it, and drawing it."""

from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET

import pytest
from pydantic import ValidationError

from creature_lab.mcp_server import _DRAFT_EXAMPLE
from creature_lab.robots.draft import RobotDraft, to_urdf


def _draft(**changes) -> RobotDraft:
    data = copy.deepcopy(_DRAFT_EXAMPLE)
    data.update(changes)
    return RobotDraft.model_validate(data)


def test_the_urdf_has_each_shapes_inertia_and_limits_in_radians():
    root = ET.fromstring(to_urdf(_draft()))
    upper = root.find("link[@name='upper_arm']")
    mass = float(upper.find("inertial/mass").get("value"))
    inertia = upper.find("inertial/inertia")
    x, y, z = 0.25, 0.05, 0.05
    assert mass == 0.7
    assert float(inertia.get("ixx")) == pytest.approx(mass * (y * y + z * z) / 12, rel=1e-4)
    assert float(inertia.get("iyy")) == pytest.approx(mass * (x * x + z * z) / 12, rel=1e-4)
    # A part hangs off its joint: the box's centre is half its length along +x.
    assert upper.find("collision/origin").get("xyz") == "0.125 0 0"
    shoulder = root.find("joint[@name='shoulder']")
    limit = shoulder.find("limit")
    assert float(limit.get("lower")) == pytest.approx(-math.pi / 2, rel=1e-5)
    assert float(limit.get("effort")) == 6.0
    assert float(limit.get("velocity")) == pytest.approx(math.radians(120), rel=1e-5)


def test_a_draft_that_cannot_be_a_robot_is_refused_with_the_reason():
    def refused(match: str, **changes):
        with pytest.raises(ValidationError, match=match):
            _draft(**changes)

    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[1]["parent"] = None
    links[1]["joint"] = None
    refused("one part is the base", links=links)
    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[2]["parent"] = "nowhere"
    refused("not a part", links=links)
    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[1]["size"] = [0.05]
    refused("takes 2 size", links=links)
    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[3]["joint_type"] = "slide"
    links[3].pop("range")
    refused("travel", links=links)


def test_numbers_without_a_source_are_listed_for_the_assistant_to_ask_about():
    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    del links[2]["sources"]["torque"]
    del links[3]["sources"]["mass_kg"]
    draft = _draft(links=links)
    assert draft.unsourced() == ["upper_arm: motor torque", "forearm: mass"]
    assert "base mass_kg: datasheet p. 2" in draft.sourced()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    return tmp_path


def test_a_draft_becomes_a_robot_that_holds_and_says_what_it_assumed(cache):
    from creature_lab.robots.catalog import all_robots
    from creature_lab.robots.draft import draft_robot

    result = draft_robot(_draft())
    assert result["added"] and result["robot"] in all_robots()
    assert result["base"] == "fixed" and result["tip"] == "forearm"
    assert result["mass_kg"] == pytest.approx(2.8, rel=1e-3)
    assert result["problems"] == [] and result["errors"] == []
    assert result["unsourced"] == []
    assert any(line.startswith("default pose") for line in result["assumed"])
    assert "holds up to" in result["facts"]["motor sizing"]
    pack = (cache / "cache" / "imported" / "desk_arm" / "robot.toml").read_text(encoding="utf-8")
    assert "Drafted from: DA-4 datasheet rev C" in pack and "datasheet p. 3" in pack
    again = draft_robot(_draft())  # drafting the same robot again replaces it
    assert again["robot"] == result["robot"]


def test_the_check_finds_overlapping_parts_a_weak_motor_and_a_wrong_total(cache):
    from creature_lab.robots.draft import draft_robot

    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[2]["along"] = "-z"  # the upper arm folded down, through the base
    links[2]["size"] = [0.05, 0.05, 0.25]
    folded = draft_robot(_draft(name="Folded arm", links=links))
    assert any("base and upper_arm overlap" in line for line in folded["problems"])

    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    links[2]["torque"] = 0.5  # cannot hold the arm out level
    weak = draft_robot(_draft(name="Weak arm", links=links, total_mass_kg=5.0))
    assert any(line.startswith("shoulder needs") for line in weak["problems"])
    assert any("the documents say 5 kg" in line for line in weak["problems"])


def test_the_picture_and_the_assistant_tools(cache):
    from creature_lab.mcp_server import TOOL_NAMES, Tools

    assert {"draft_template", "draft_robot", "check_robot", "show_robot"} <= set(TOOL_NAMES)
    tools = Tools(runs_dir=cache / "runs")
    template = tools.draft_template()
    assert template["example"]["links"][0]["name"] == "base" and "properties" in template["schema"]
    built = tools.draft_robot(template["example"])
    assert built["added"] and built["problems"] == []
    assert tools.check_robot("desk_arm", total_mass_kg=2.8)["ok"]
    try:
        shown = tools.show_robot("desk_arm")
    except RuntimeError as error:  # a computer that cannot draw (no OpenGL)
        pytest.skip(str(error))
    from pathlib import Path

    picture = Path(shown["picture"])
    assert picture.is_file() and picture.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_draft_command(cache):
    from typer.testing import CliRunner

    from creature_lab.robots.cli import robots_app

    links = copy.deepcopy(_DRAFT_EXAMPLE["links"])
    del links[3]["sources"]["torque"]
    spec = cache / "arm.json"
    spec.write_text(json.dumps({**_DRAFT_EXAMPLE, "links": links}), encoding="utf-8")
    result = CliRunner().invoke(robots_app, ["draft", str(spec)])
    assert result.exit_code == 0, result.stdout
    out = " ".join(result.stdout.split())
    assert "Drafted Desk arm" in out and "No source: forearm: motor torque" in out
    bad = cache / "bad.json"
    bad.write_text('{"name": "x", "links": []}', encoding="utf-8")
    assert CliRunner().invoke(robots_app, ["draft", str(bad)]).exit_code == 1
    checked = CliRunner().invoke(robots_app, ["check", "desk-arm", "--mass", "2.8"])
    assert checked.exit_code == 0 and "Nothing that does not add up" in checked.stdout
