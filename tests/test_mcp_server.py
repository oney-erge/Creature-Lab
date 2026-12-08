"""``creature-lab mcp``: the tools an assistant gets, their answers and their guard rails."""

from __future__ import annotations

import asyncio
import json

import pytest

from creature_lab.mcp_server import READ_ONLY, TOOL_NAMES, Tools


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CREATURE_LAB_PLUGINS", raising=False)
    return tmp_path


def test_the_plugin_tools_describe_what_is_loaded_and_how_to_write_more(cache):
    tools = Tools(cache / "runs")
    listed = tools.list_plugins()
    names = {(p["kind"], p["name"]) for p in listed["plugins"]}
    assert ("disturbance", "moon") in names and ("fall_rule", "fall_direction") in names
    assert listed["failed_files"] == {}
    assert "No plug-in folder yet" in tools.plugin_folders()["note"]
    starter = tools.plugin_template()
    compile(starter["file"], "starter", "exec")
    assert any("policy.act at most once" in rule for rule in starter["rules"])


def test_a_robot_that_is_not_downloaded_answers_with_its_license_notice(cache):
    tools = Tools(cache / "runs")
    answer = tools.download_robot("microduck")
    assert answer["needs_license_acceptance"] and "CC BY-NC-SA" in answer["license_notice"]
    refused = tools.run_test("microduck", push_n=3.0)
    assert refused["ran"] is False and refused["needs_license_acceptance"]
    robots = {r["key"]: r for r in tools.list_robots()["robots"]}
    assert robots["microduck"]["downloaded"] is False
    assert robots["unitree_g1"]["terrains"][0].startswith("terrain_stairs")


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from pack_helpers import copy_example  # noqa: E402

from creature_lab.robots.pack import register_pack  # noqa: E402


@pytest.fixture
def stick_biped(cache):
    register_pack(copy_example(cache / "pack"))
    return cache


def test_run_test_explains_the_fall_saves_the_run_and_explain_run_reads_it_back(stick_biped):
    tools = Tools(stick_biped / "runs")
    answer = tools.run_test(
        "stick-biped",
        push_n=30.0,
        push_at_s=1.0,
        seconds=2.0,
        disturbances=["moon"],
        techniques=[{"name": "smooth_actions", "params": {"keep": 0.7}}],
    )
    assert answer["ran"] and answer["fell"] and answer["cause"] == "pushed"
    assert [p["name"] for p in answer["plugins"]] == ["smooth_actions", "moon"]
    assert answer["scenario"]["disturbances"] == [
        {"name": "moon", "params": {"gravity_scale": 0.165}}
    ]
    again = tools.explain_run(answer["run_folder"])
    assert again["verdict"] == answer["verdict"]
    json.dumps(answer)  # an MCP answer must be plain JSON
    assert tools.explain_run(str(stick_biped / "nowhere"))["error"].startswith("no robot_run.json")


def test_compare_checkups_reports_what_changed_with_a_technique(stick_biped):
    tools = Tools(stick_biped / "runs")
    plain = tools.run_checkup("stick_biped")
    smooth = tools.run_checkup("stick_biped", techniques=["smooth_actions:keep=0.6"])
    assert plain["ran"] and smooth["techniques"] == [
        {"name": "smooth_actions", "params": {"keep": 0.6}}
    ]
    assert smooth["report_html"].endswith("report.html")
    comparison = tools.compare_checkups(plain["checkup_folder"], smooth["checkup_folder"])
    assert comparison["robot"] == "stick_biped" and len(comparison["changes"]) > 10
    assert comparison["summary"] and isinstance(comparison["worse"], list)
    assert "error" in tools.compare_checkups(str(stick_biped), str(stick_biped))
    assert comparison["status"] in ("pass", "regression", "inconclusive")
    same = tools.compare_checkups(
        plain["checkup_folder"], plain["checkup_folder"], allow_legacy=True
    )
    assert same["status"] == "pass" and same["blockers"] == []


mcp = pytest.importorskip("mcp")


def _call(server, name: str, arguments: dict) -> dict:
    result = asyncio.run(server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def test_the_server_lists_every_tool_with_honest_read_only_hints(stick_biped):
    from creature_lab.mcp_server import build_server

    server = build_server(stick_biped / "runs")
    listed = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(listed) == set(TOOL_NAMES)
    for name, tool in listed.items():
        assert tool.annotations.read_only_hint == (name in READ_ONLY)
        assert tool.description
    assert listed["run_test"].input_schema["required"] == ["robot"]
    assert listed["download_robot"].annotations.open_world_hint


def test_mistakes_come_back_as_words_the_assistant_can_act_on(stick_biped):
    from creature_lab.mcp_server import build_server

    server = build_server(stick_biped / "runs")
    assert "choose one of" in _call(server, "run_test", {"robot": "nope"})["error"]
    unknown = _call(server, "run_test", {"robot": "stick_biped", "disturbances": ["lava"]})
    assert "no disturbance called 'lava'" in unknown["error"]
    side = _call(server, "run_test", {"robot": "stick_biped", "push_side": "up"})
    assert side["error"].startswith("invalid value: push_side")
    ran = _call(server, "run_test", {"robot": "stick_biped", "seconds": 1.0})
    assert ran["ran"] and not ran["fell"]


def test_a_misspelt_argument_fails_instead_of_being_dropped(stick_biped):
    from creature_lab.mcp_server import build_server

    server = build_server(stick_biped / "runs")
    try:
        result = asyncio.run(server.call_tool("run_test", {"robot": "stick_biped", "force_n": 50}))
    except Exception as error:  # the library raises its tool error
        text = str(error)
    else:
        text = result.content[0].text
    assert "force_n" in text
