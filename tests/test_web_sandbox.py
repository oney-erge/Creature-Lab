"""The browser app's sandbox: your own shove, plug-in settings, a check-up with a technique,
its comparison with the plain one, and the share card."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pack_helpers import copy_example

pytest.importorskip("fastapi")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient  # noqa: E402

from creature_lab.robots import plugins  # noqa: E402
from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.web import scene as scene_module  # noqa: E402
from creature_lab.web.jobs import Jobs  # noqa: E402
from creature_lab.web.server import create_app  # noqa: E402

HEADERS = {"X-Creature-Lab": "1"}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A plain check-up and one with a technique of the example robot (real simulation)."""
    root = tmp_path_factory.mktemp("sandbox")
    cache = root / "cache"
    import os

    old = os.environ.get("CREATURE_LAB_ROBOTS_DIR")
    os.environ["CREATURE_LAB_ROBOTS_DIR"] = str(cache)
    try:
        register_pack(copy_example(root / "pack"))
        from creature_lab.robots.checkup import run_checkup

        plugins.load_plugins(force=True)
        checkups = root / "checkups"
        run_checkup("stick_biped", "stand", checkups / "stick_biped-plain" / "stand")
        smooth = plugins.resolve("technique", "smooth_actions", {"keep": 0.6})
        newer = checkups / "stick_biped-smooth" / "stand"
        run_checkup("stick_biped", "stand", newer, techniques=[smooth])
        later = time.time() + 5  # the technique's check-up is the newest folder
        os.utime(newer.parent, (later, later))
    finally:
        if old is None:
            os.environ.pop("CREATURE_LAB_ROBOTS_DIR", None)
        else:
            os.environ["CREATURE_LAB_ROBOTS_DIR"] = old
    return root


@pytest.fixture
def client(results, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(results / "cache"))
    scene_module.load_scene.cache_clear()
    app = create_app(results / "checkups", static_dir=results / "no-ui")
    yield TestClient(app, base_url="http://localhost:8080", headers=HEADERS)
    scene_module.load_scene.cache_clear()


def _shove_run(client) -> dict:
    runs = client.get("/api/robots/stick_biped/runs").json()["runs"]
    shove = next(r for r in runs if r["kind"] == "shove")
    return client.get(f"/api/runs/{shove['id']}").json()


def test_the_main_view_stays_on_the_plain_check_up_after_testing_a_technique(client):
    runs = client.get("/api/robots/stick_biped/runs").json()["runs"]
    details = [client.get(f"/api/runs/{r['id']}").json() for r in runs[:3]]
    assert all(not d["scenario"].get("techniques") for d in details)


def test_the_plugins_are_listed_and_reloaded(client):
    listed = client.get("/api/plugins").json()
    names = {(p["kind"], p["name"]) for p in listed["plugins"]}
    assert ("disturbance", "moon") in names and ("technique", "smooth_actions") in names
    assert listed["failed"] == []
    assert client.post("/api/plugins/reload").status_code == 200
    unguarded = TestClient(client.app, base_url="http://localhost:8080")
    assert unguarded.post("/api/plugins/reload").status_code == 403


def test_a_run_offers_your_own_shove_and_plugin_settings(client):
    run = _shove_run(client)
    limits = run["shoveRange"]
    assert limits["maxN"] > limits["defaultN"] > 0 and 0 < limits["maxAtS"] < 10
    gust = next(o for o in run["whatIfs"] if o["key"] == "disturbance_gust")
    assert gust["kind"] == "disturbance" and gust["params"]["weight_fraction"] == 0.15
    plain = next(o for o in run["whatIfs"] if o["key"] == "harder")
    assert "params" not in plain


def test_your_own_shove_runs_and_bad_numbers_are_refused(client):
    run = _shove_run(client)
    asked = {
        "change": "own_shove",
        "shove": {"push_n": 12.5, "push_side": "right", "push_at_s": 1.5},
    }
    made = client.post(f"/api/runs/{run['id']}/whatif", json=asked)
    assert made.status_code == 200, made.text
    detail = client.get(f"/api/runs/{made.json()['run']['id']}").json()
    assert detail["whatIf"] == "Your shove: 12.5 N to its right at 1.5 s"
    scenario = detail["scenario"]
    assert (scenario["push_n"], scenario["push_side"], scenario["push_at_s"]) == (
        12.5,
        "right",
        1.5,
    )
    assert scenario["title"] == "Your 12.5 N shove to its right at 1.5 s"
    harder = {**asked, "shove": {**asked["shove"], "push_n": 20.0}}
    second = client.post(f"/api/runs/{run['id']}/whatif", json=harder).json()["run"]["id"]
    assert second != made.json()["run"]["id"]  # a different shove is a new run, not the first
    assert client.get(f"/api/runs/{second}").json()["scenario"]["push_n"] == 20.0
    again = client.post(f"/api/runs/{run['id']}/whatif", json=asked).json()["run"]["id"]
    assert again == made.json()["run"]["id"]  # the same shove is reused
    too_hard = {**asked, "shove": {**asked["shove"], "push_n": 1e6}}
    refused = client.post(f"/api/runs/{run['id']}/whatif", json=too_hard)
    assert refused.status_code == 422 and "at most" in refused.json()["detail"]
    sideways = {**asked, "shove": {**asked["shove"], "push_side": "up"}}
    assert client.post(f"/api/runs/{run['id']}/whatif", json=sideways).status_code == 422


def test_a_plugin_runs_with_the_settings_asked_for(client):
    run = _shove_run(client)
    asked = {"change": "disturbance_gust", "params": {"weight_fraction": 0.4, "from_side": "left"}}
    made = client.post(f"/api/runs/{run['id']}/whatif", json=asked)
    assert made.status_code == 200, made.text
    detail = client.get(f"/api/runs/{made.json()['run']['id']}").json()
    gust = detail["scenario"]["disturbances"][0]
    assert gust["params"]["weight_fraction"] == 0.4 and gust["params"]["from_side"] == "left"
    assert "weight_fraction=0.4" in detail["whatIf"]
    plain = client.post(f"/api/runs/{run['id']}/whatif", json={"change": "disturbance_gust"})
    plain_gust = client.get(f"/api/runs/{plain.json()['run']['id']}").json()
    assert plain_gust["scenario"]["disturbances"][0]["params"]["weight_fraction"] == 0.15
    bad = {"change": "disturbance_gust", "params": {"speed": 3}}
    assert client.post(f"/api/runs/{run['id']}/whatif", json=bad).status_code == 422


def test_a_technique_check_up_is_compared_with_the_plain_one(client):
    found = client.get("/api/robots/stick_biped/sandbox-checkups").json()["checkups"]
    assert len(found) == 1
    item = found[0]
    assert item["with"] == "smooth_actions(keep=0.6)" and item["policy"] == "stand"
    assert item["comparison"]["summary"]
    assert isinstance(item["comparison"]["better"], list)


def test_a_check_up_with_a_technique_starts_the_cli_with_it(results, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(results / "cache"))
    launched = []

    def launcher(args):
        launched.append(list(args))
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "report.html").write_text("<html></html>", encoding="utf-8")
        return SimpleNamespace(stdout=iter([]), wait=lambda: 0)

    jobs = Jobs(results / "jobs-checkups", launcher=launcher)
    app = create_app(results / "jobs-checkups", static_dir=results / "no-ui", jobs=jobs)
    client = TestClient(app, base_url="http://localhost:8080", headers=HEADERS)
    body = {"techniques": [{"name": "smooth_actions", "params": {"keep": 0.6}}]}
    started = client.post("/api/robots/stick_biped/checkup", json=body)
    assert started.status_code == 200, started.text
    assert started.json()["sandbox"] == ["--technique", "smooth_actions:keep=0.6"]
    for _ in range(50):
        if launched:
            break
        time.sleep(0.05)
    assert launched[0][-2:] == ["--technique", "smooth_actions:keep=0.6"]
    unknown = client.post(
        "/api/robots/stick_biped/checkup", json={"techniques": [{"name": "nope"}]}
    )
    assert unknown.status_code == 422 and "no technique called 'nope'" in unknown.json()["detail"]


def test_the_share_card_is_an_svg_with_a_line_to_paste(client):
    svg = client.get("/api/robots/stick_biped/card.svg")
    assert svg.status_code == 200 and svg.text.startswith("<svg")
    card = client.get("/api/robots/stick_biped/card").json()
    assert card["claim"] and card["svg"].endswith("policy=stand")
    assert "stick_biped-robustness-card.svg" in card["markdown"]
    assert client.get("/api/robots/microduck/card").status_code == 404
