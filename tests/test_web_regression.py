"""The browser app's regression tests: save one from a replay, open one from a file, rerun it."""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest
from pack_helpers import copy_example, make_policy_module

pytest.importorskip("fastapi")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient  # noqa: E402

from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.web import scene as scene_module  # noqa: E402
from creature_lab.web.server import create_app  # noqa: E402

HEADERS = {"X-Creature-Lab": "1"}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """The example robot with a real check-up, and a checkpoint file that falls on its own."""
    root = tmp_path_factory.mktemp("regression")
    old = os.environ.get("CREATURE_LAB_ROBOTS_DIR")
    os.environ["CREATURE_LAB_ROBOTS_DIR"] = str(root / "cache")
    try:
        register_pack(copy_example(root / "pack"))
        from creature_lab.robots.checkup import run_checkup

        run_checkup("stick_biped", "stand", root / "checkups" / "stick_biped-1" / "stand")
        module = make_policy_module()
        leaning = np.array([3.0, 0.0, 0.0, 3.0, 0.0, 0.0])
        (root / "lean.onnx").write_bytes(module.policy_bytes(np.zeros((27, 6)), leaning))
    finally:
        if old is None:
            os.environ.pop("CREATURE_LAB_ROBOTS_DIR", None)
        else:
            os.environ["CREATURE_LAB_ROBOTS_DIR"] = old
    return root


@pytest.fixture
def client(results, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(results / "cache"))
    # Each test starts with no saved tests, no added checkpoints and no test runs.
    shutil.rmtree(results / "cache" / "tests", ignore_errors=True)
    shutil.rmtree(results / "checkups" / "tests", ignore_errors=True)
    (results / "cache" / "checkpoints.json").unlink(missing_ok=True)
    scene_module.load_scene.cache_clear()
    app = create_app(results / "checkups", static_dir=results / "no-ui")
    yield TestClient(app, base_url="http://localhost:8080", headers=HEADERS)
    scene_module.load_scene.cache_clear()


def _ok_run(client) -> dict:
    runs = client.get("/api/robots/stick_biped/runs").json()["runs"]
    return next(r for r in runs if r["kind"] == "shove" and r["outcome"] == "walked")


def test_a_replay_is_saved_as_a_test_and_listed(client):
    run = _ok_run(client)

    saved = client.post(f"/api/runs/{run['id']}/save-test", json={"rule": "stays_up"})

    assert saved.status_code == 200, saved.text
    card = saved.json()["test"]
    assert card["robot"] == "stick_biped" and card["rule"] == "stays on its feet"
    assert saved.json()["content"]["schema_id"] == "creature-lab.regression-test/1"
    listed = client.get("/api/tests", params={"robot": "stick_biped"}).json()["tests"]
    assert [t["file"] for t in listed] == [card["file"]]
    assert client.get("/api/tests", params={"robot": "microduck"}).json()["tests"] == []
    download = client.get(f"/api/tests/{card['file']}")
    assert download.status_code == 200 and "attachment" in download.headers["content-disposition"]
    assert json.loads(download.content)["name"] == card["name"]


def test_a_saved_test_reruns_on_a_checkpoint_and_its_runs_open_in_the_replay(client, results):
    run = _ok_run(client)
    name = client.post(f"/api/runs/{run['id']}/save-test", json={}).json()["test"]["file"]
    added = client.post(
        "/api/robots/stick_biped/checkpoints",
        json={"path": str(results / "lean.onnx"), "key": "lean"},
    )
    assert added.status_code == 200 and added.json()["policy"] == "lean"
    robots = {r["key"]: r for r in client.get("/api/robots").json()["robots"]}
    assert {p["key"] for p in robots["stick_biped"]["policies"]} == {"stand", "lean"}

    result = client.post(f"/api/tests/{name}/run", json={"policy": "lean", "against": "stand"})

    assert result.status_code == 200, result.text
    answer = result.json()
    assert answer["status"] == "regression" and answer["exit_code"] == 1
    assert set(answer["runs"]) == {"lean", "stand"} and "Regression" in answer["markdown"]
    detail = client.get(f"/api/runs/{answer['runs']['lean']}").json()
    assert detail["outcome"] != "walked" and detail["whatIfs"] == []  # no what-ifs on a test run
    assert detail["pair"] == answer["runs"]["stand"]
    assert client.get(f"/api/runs/{answer['runs']['lean']}/poses").status_code == 200


def test_a_test_from_a_file_is_checked_before_it_is_kept(client):
    run = _ok_run(client)
    content = client.post(f"/api/runs/{run['id']}/save-test", json={}).json()["content"]

    opened = client.post("/api/tests/open", json={"text": json.dumps(content)})
    nonsense = client.post("/api/tests/open", json={"text": '{"name": "x"}'})
    huge = client.post("/api/tests/open", json={"text": "x" * 300_000})

    assert opened.status_code == 200 and opened.json()["test"]["robot"] == "stick_biped"
    assert nonsense.status_code == 422
    assert "not a Creature Lab regression test" in nonsense.json()["detail"]
    assert huge.status_code == 422  # too big to be a test


@pytest.mark.parametrize(
    "name", ["x.json", "NOPE.test.json", "a.test.json.exe", "missing.test.json"]
)
def test_a_test_is_asked_for_by_a_plain_file_name_only(client, name):
    assert client.get(f"/api/tests/{name}").status_code == 404
    assert client.post(f"/api/tests/{name}/run", json={}).status_code == 422


@pytest.mark.parametrize(
    "name", ["../../etc/passwd", "a/b.test.json", "..\\x.test.json", "", "/x.test.json"]
)
def test_a_name_that_leaves_the_tests_folder_is_never_resolved(client, name):
    from creature_lab.robots.recipe import RecipeError
    from creature_lab.web import regression

    with pytest.raises(RecipeError, match="not the name of a saved test"):
        regression.path_of(name)


def test_a_test_for_an_unknown_policy_says_what_to_choose_and_a_bad_checkpoint_is_refused(
    client, results
):
    run = _ok_run(client)
    name = client.post(f"/api/runs/{run['id']}/save-test", json={}).json()["test"]["file"]

    unknown = client.post(f"/api/tests/{name}/run", json={"policy": "nope"})
    missing = client.post(
        "/api/robots/stick_biped/checkpoints", json={"path": str(results / "x.onnx")}
    )
    notes = results / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    wrong = client.post("/api/robots/stick_biped/checkpoints", json={"path": str(notes)})

    assert unknown.status_code == 422 and "choose one of" in unknown.json()["detail"]
    assert missing.status_code == 422
    assert wrong.status_code == 422 and ".onnx, .pt" in wrong.json()["detail"]


def test_the_apps_name_box_takes_plain_words(client, results):
    added = client.post(
        "/api/robots/stick_biped/checkpoints",
        json={"path": str(results / "lean.onnx"), "key": "Lean from run 3"},
    )

    assert added.status_code == 200, added.text
    assert added.json()["policy"] == "lean_from_run_3"
    assert added.json()["title"] == "Lean from run 3"


def test_saving_and_running_need_the_guard_header(client):
    run = _ok_run(client)
    bare = TestClient(client.app, base_url="http://localhost:8080")  # no X-Creature-Lab header

    assert bare.post(f"/api/runs/{run['id']}/save-test", json={}).status_code == 403
    assert bare.post("/api/tests/open", json={"text": "{}"}).status_code == 403


def test_a_saved_test_can_be_removed_with_its_runs_and_robots_say_if_they_take_checkpoints(client):
    run = _ok_run(client)
    name = client.post(f"/api/runs/{run['id']}/save-test", json={}).json()["test"]["file"]
    client.post(f"/api/tests/{name}/run", json={"policy": "stand"})

    removed = client.delete(f"/api/tests/{name}")

    assert removed.status_code == 200 and removed.json() == {"removed": name}
    assert client.get("/api/tests").json()["tests"] == []
    assert client.get(f"/api/tests/{name}").status_code == 404
    assert client.delete(f"/api/tests/{name}").status_code == 404
    robots = {r["key"]: r for r in client.get("/api/robots").json()["robots"]}
    assert robots["stick_biped"]["acceptsCheckpoints"] is True
    # The G1's own policy came from unitree_rl_gym, so a policy trained there goes in too.
    assert robots["unitree_g1"]["acceptsCheckpoints"] is True
    assert robots["microduck"]["acceptsCheckpoints"] is False


def test_the_sample_runs_from_the_app_and_gives_a_first_visit_something_to_replay(
    tmp_path, monkeypatch
):
    """A fresh install: no robots with results. One call adds the sample robot, saves and reruns a
    test, gives the robot a check-up, and returns runs the replay can open."""
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    scene_module.load_scene.cache_clear()
    app = create_app(tmp_path / "checkups", static_dir=tmp_path / "no-ui")
    client = TestClient(app, base_url="http://localhost:8080", headers=HEADERS)

    answer = client.post("/api/sample")

    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert data["robot"] == "sample_biped" and data["status"] == "regression"
    assert set(data["runs"]) == {"leaning", "stand"}
    robots = {r["key"]: r for r in client.get("/api/robots").json()["robots"]}
    assert robots["sample_biped"]["hasResults"] and robots["sample_biped"]["acceptsCheckpoints"]
    detail = client.get(f"/api/runs/{data['runs']['leaning']}").json()
    assert detail["outcome"] != "walked"
    # The test's two runs are each other's twin, so the replay can show both with the pin.
    assert detail["pair"] == data["runs"]["stand"]
    twin = client.get(f"/api/runs/{data['runs']['stand']}").json()
    assert twin["pair"] == data["runs"]["leaning"] and twin["outcome"] == "walked"
    assert [t["file"] for t in client.get("/api/tests").json()["tests"]] == [data["file"]]
    again = client.post("/api/sample")  # nothing breaks the second time, and no second check-up
    assert again.status_code == 200 and again.json()["status"] == "regression"
    assert len(list((tmp_path / "checkups").glob("sample_biped-sample"))) == 1
    scene_module.load_scene.cache_clear()


def test_a_followed_training_run_shows_its_recommendation_and_chart(client, results):
    from creature_lab.robots.watch import watch

    module = make_policy_module()
    run = results / "logs" / "run-7"
    for name, bias in (("step_100", [0.0] * 6), ("step_200", [3, 0, 0, 3, 0, 0])):
        (run / "exported").mkdir(parents=True, exist_ok=True)
        (run / "exported" / f"{name}.onnx").write_bytes(
            module.policy_bytes(np.zeros((27, 6)), np.array(bias, dtype=float))
        )
    shutil.rmtree(results / "watch", ignore_errors=True)
    watch(run, "stick_biped", results / "watch" / "run-7", against="stand", once=True)

    found = client.get("/api/robots/stick_biped/watch").json()["runs"]

    assert [r["name"] for r in found] == ["run-7"]
    only = found[0]
    assert only["checkpoints"] == ["step_100", "step_200"] and only["baseline"] == "stand"
    assert only["recommendation"].startswith(("Keep step_", "No checkpoint"))
    assert only["firstWorse"] and all(v == "step_200" for v in only["firstWorse"].values())
    chart = client.get("/api/watch/run-7/history.svg")
    assert chart.status_code == 200 and chart.headers["content-type"] == "image/svg+xml"
    assert "default-src 'none'" in chart.headers["content-security-policy"]
    assert chart.content.startswith(b"<svg")
    assert client.get("/api/robots/microduck/watch").json() == {"runs": []}
    for name in ("..", "a b", "x/../y", "missing"):
        assert client.get(f"/api/watch/{name}/history.svg").status_code in (404, 405)
