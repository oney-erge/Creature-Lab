"""The FastAPI app behind the browser UI."""

from __future__ import annotations

import re
import shutil
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from creature_lab import VERSION
from creature_lab.robots.catalog import all_robots, robot_info
from creature_lab.robots.fetch import is_installed, missing_extra
from creature_lab.robots.pack import PackError, register_pack, unregister_pack
from creature_lab.robots.packcheck import PackReport, validate_pack
from creature_lab.robots.terrain import description as terrain_description
from creature_lab.web import regression
from creature_lab.web.builder import Builder, BuilderError
from creature_lab.web.creatures import (
    CreatureError,
    Designer,
    EngineMissing,
    NoSuchCreature,
    preset_catalog,
)
from creature_lab.web.jobs import Jobs, RecoveryError, known_robot
from creature_lab.web.library import Library
from creature_lab.web.live import LiveError, LiveRunner, save_pose
from creature_lab.web.pushmaps import PushMaps
from creature_lab.web.scene import load_scene, overlay_payload
from creature_lab.web.thumbs import Thumbnails, pick_time
from creature_lab.web.whatif import (
    OWN_SHOVE,
    WhatIfError,
    is_what_if,
    options,
    run_what_if,
    shove_limits,
)

STATIC_DIR = Path(__file__).parent / "static"
#: Browsers send this host name for pages served from this machine; anything else is another
#: site reaching this server through DNS rebinding.
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
#: What a check-up report may show beside it (its film and pictures), by file type.
_REPORT_FILES = {
    ".html": "text/html",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
}
#: Mutating requests must carry this header. A web page on another site cannot add it without a
#: CORS preflight, which this server never approves.
_GUARD_HEADER = "x-creature-lab"
_BINARY = "application/octet-stream"
_NO_STORE = {"Cache-Control": "no-store"}
#: One saved test runs at a time (they are short and use the CPU, like a what-if).
_tests_lock = threading.Lock()


class DownloadRequest(BaseModel):
    accept_license: bool = False


class PackRequest(BaseModel):
    """A folder on this computer that holds a robot pack (``robot.toml``), or a robot's URDF or
    MuJoCo model (or a folder holding one) to import. ``run`` adds a trained policy from where it
    was trained: an Isaac Lab run folder, or a unitree_rl_gym deploy config (``.yaml``, which
    names its own model, so ``path`` may then be left empty)."""

    path: str = ""
    run: str | None = None


class SaveTestRequest(BaseModel):
    rule: str = "stays_up"
    within_s: float = Field(default=2.0, gt=0, le=30)
    name: str | None = Field(default=None, max_length=120)


class OpenTestRequest(BaseModel):
    """A saved test's text, as the browser read it from a file."""

    text: str = Field(max_length=regression.MAX_BYTES)


class RunTestRequest(BaseModel):
    policy: str | None = None
    against: str | None = None


class CheckpointRequest(BaseModel):
    """A policy file on this computer to add to a robot."""

    path: str
    key: str | None = None
    title: str | None = None


class InterruptionReview(BaseModel):
    confirmed_stopped: bool = False


class BuilderRequest(BaseModel):
    preset: str


PluginValue = bool | int | float | str


class LiveStart(BaseModel):
    """Play a robot live: which robot, and which policy (default: holding still if it can)."""

    robot: str
    policy: str | None = None


class LiveCommand(BaseModel):
    """Changes to a live robot; anything left out stays as it is."""

    #: Joint angles to move to, by joint name (posing by hand; the policy steps aside).
    targets: dict[str, float] | None = None
    #: Give the robot back to its policy (or to its default pose).
    release: bool = False
    #: A push: newtons along x, y and z, on a body (an index into the scene's bodies).
    push: list[float] | None = Field(default=None, min_length=3, max_length=3)
    push_body: int | None = Field(default=None, alias="pushBody")
    push_seconds: float = Field(default=0.2, alias="pushSeconds")
    load_kg: float | None = Field(default=None, alias="loadKg")
    gravity: float | None = None
    grip: float | None = None
    paused: bool | None = None
    reset: bool = False

    model_config = {"populate_by_name": True}


class OwnShove(BaseModel):
    """ "Your own shove": strength, side and moment (checked against limits in ``whatif.py``)."""

    push_n: float
    push_side: str
    push_at_s: float


class WhatIfRequest(BaseModel):
    """A change from the menu in ``web/whatif.py``, with your own shove or a plug-in's settings
    when asked for; never paths or code."""

    change: str
    shove: OwnShove | None = None
    params: dict[str, PluginValue] | None = Field(default=None, max_length=16)


class PluginRequest(BaseModel):
    name: str = Field(max_length=48)
    params: dict[str, PluginValue] = Field(default_factory=dict, max_length=16)


class CheckupRequest(BaseModel):
    """A check-up, optionally with sandbox plug-ins on every test (to prove a fix)."""

    techniques: list[PluginRequest] = Field(default_factory=list, max_length=4)
    disturbances: list[PluginRequest] = Field(default_factory=list, max_length=4)


class ImproveRequest(BaseModel):
    """How many small changes "Improve it" may try (clamped to a safe range)."""

    tries: int = 30


class BuildRequest(BaseModel):
    """A creature to design: a preset, its parameters, and a goal to run it toward."""

    preset: str
    params: dict[str, float] = {}
    goal: str = "move_forward"
    simulate: bool = False


def _pack_report(report: PackReport) -> dict:
    """What the Add-a-robot dialog shows about a checked folder."""
    pack = report.pack
    return {
        "ok": report.ok,
        "errors": report.errors,
        "warnings": report.warnings,
        "facts": [{"name": name, "value": value} for name, value in report.facts.items()],
        "title": pack.spec.title if pack else None,
        "key": pack.spec.key if pack else None,
    }


def _host_name(request: Request) -> str:
    host = request.headers.get("host", "")
    return host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"


#: A run id that is not (or no longer) here: an old link, or a check-up that was run again.
NO_RUN = "That run is not here: the link is old, or its check-up was run again."


def create_app(
    checkup_root: Path = Path("outputs") / "checkup",
    *,
    static_dir: Path | None = None,
    jobs: Jobs | None = None,
    thumbnails: Thumbnails | None = None,
    builder: Builder | None = None,
    designer: Designer | None = None,
    allowed_hosts: set[str] | None = None,
) -> FastAPI:
    """Build the app. ``checkup_root`` is where check-up results live and are written."""
    app = FastAPI(title="Creature Lab", version=VERSION, docs_url=None, redoc_url=None)
    library = Library(checkup_root)
    jobs = jobs or Jobs(checkup_root)
    pushmaps = PushMaps(checkup_root.parent / "weakest")
    live = LiveRunner()
    designer = designer or Designer()
    thumbnails = thumbnails or Thumbnails()
    builder = builder or Builder()
    hosts = allowed_hosts or _LOCAL_HOSTS
    static = static_dir if static_dir is not None else STATIC_DIR

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        if _host_name(request) not in hosts:
            return JSONResponse({"error": "unknown host"}, status_code=403)
        if request.method not in {"GET", "HEAD"} and _GUARD_HEADER not in request.headers:
            return JSONResponse({"error": "missing X-Creature-Lab header"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"  # results change as check-ups run
        return response

    # ---- state ---------------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        return {"service": "creature-lab", "version": VERSION}

    @app.get("/api/robots")
    def robots() -> dict:
        have = library.robots_with_results()
        items = []
        for key, info in all_robots().items():
            summary = library.checkup_summary(key) if key in have else None
            clip = static / "clips" / f"{key}.webp"
            # A picture to show before the robot is downloaded (rendered from its model; shipped
            # only for models whose license allows it, so the Microduck has none).
            preview = static / "previews" / f"{key}.jpg"
            items.append(
                {
                    "key": key,
                    "title": info.title,
                    "maker": info.maker,
                    "summary": info.summary,
                    "heightCm": info.height_cm,
                    "base": info.base,
                    #: A policy file of the person's can be added to a robot pack, not to the
                    #: hand-written adapters.
                    "acceptsCheckpoints": info.accepts_checkpoints,
                    "credit": info.credit,
                    "licenseNotice": info.license_notice,
                    "nonCommercial": info.non_commercial,
                    "installed": is_installed(key),
                    "hasResults": key in have,
                    "firstRunSeconds": info.first_run_s,
                    "custom": info.folder is not None,
                    "folder": str(info.folder) if info.folder is not None else None,
                    "shoveReferenceN": info.staging.shove_reference_n,
                    "introClip": f"/clips/{key}.webp" if clip.is_file() else None,
                    "preview": f"/previews/{key}.jpg" if preview.is_file() else None,
                    "policies": [
                        {
                            "key": p.key,
                            "title": p.title,
                            "summary": p.summary,
                            "getsUp": p.gets_up,
                            "walks": p.walks,
                        }
                        for p in info.policies
                    ],
                    "checkup": summary,
                }
            )
        return {"robots": items, "missingPackages": missing_extra()}

    def _pack_folder(text: str) -> Path:
        folder = Path(text.strip().strip('"')).expanduser()
        if not text.strip():
            raise HTTPException(
                422, "Type the folder that holds your robot.toml, or your robot's URDF or model."
            )
        if re.match(r"^[a-z][a-z0-9+.-]*://", text.strip(), re.IGNORECASE):
            raise HTTPException(
                422,
                "That is a link: Creature Lab never downloads from one. Download the files to "
                "this computer first, then give the path to the folder or the model file.",
            )
        if not folder.exists():
            raise HTTPException(422, f"There is no folder or file at {folder}.")
        return folder

    def _is_pack(path: Path) -> bool:
        return path.name == "robot.toml" or (path / "robot.toml").is_file()

    def _imported(path: Path, folder: Path | None) -> tuple[dict, Path | None, bool]:
        """Import a URDF or MuJoCo model into ``folder`` (a scratch folder when None, to check
        it only); the report says what was assumed, and whether it is an arm."""
        from creature_lab.robots.importer import ImportFailed, import_robot

        scratch = None
        if folder is None:
            import tempfile

            scratch = Path(tempfile.mkdtemp(prefix="creature-lab-import-"))
        try:
            result = import_robot(
                path, folder or scratch / "robot", register=False, replace=folder is not None
            )
        except (ImportFailed, PackError, OSError) as error:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
            return {"ok": False, "errors": [str(error)], "warnings": [], "facts": []}, None, False
        report = _pack_report(validate_pack(result.folder))
        arm = result.base == "fixed"
        report["facts"] = [
            {"name": "imported from", "value": path.name},
            {
                "name": "stands",
                "value": f"bolted down, an arm ({result.base_reason})"
                if arm
                else f"on the floor ({result.base_reason})",
            },
            *({"name": "assumed", "value": line} for line in result.assumed),
            *report["facts"],
        ]
        if arm:
            shown = result.key.replace("_", "-")
            report["warnings"] = [
                "This is an arm: the app plays it live (pose it, drag it, hang a load on its tip) "
                "and sizes its motors. Its holding check runs from a terminal: "
                f"creature-lab robots checkup {shown}",
                *report["warnings"],
            ]
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        return report, result.folder, arm

    def _with_name_check(report: dict, folder: Path) -> dict:
        """A pack whose key is already in the list from another folder is not ready to add: say
        so at the check, not after Add."""
        from creature_lab.robots.pack import PackError, load_pack, name_taken

        try:
            clash = name_taken(load_pack(folder).spec.key, folder)
        except PackError:
            return report
        if clash is None:
            return report
        return {**report, "ok": False, "errors": [*report["errors"], clash]}

    def _from_run(body: PackRequest, folder: Path | None) -> tuple[dict, Path | None]:
        """Import the model and draft its pack from a training run (Isaac Lab or unitree_rl_gym)
        into ``folder`` (a scratch folder when None, to check it only), then validate it."""
        from creature_lab.robots.importer import ImportFailed, import_robot
        from creature_lab.robots.isaaclab import read_run
        from creature_lab.robots.packinit import (
            draft_pack,
            read_deploy_config,
            robot_model,
            write_draft,
        )

        run = _pack_folder(body.run or "")
        deploy = lab = None
        try:
            if run.suffix.lower() in (".yaml", ".yml"):
                deploy = read_deploy_config(run)
                model_path = deploy.model
                if model_path is not None and model_path.is_file():
                    found = robot_model([model_path, *model_path.parent.glob("*.xml")])
                    model_path = found or model_path
                policy = deploy.policy
            else:
                lab = read_run(run)
                model_path = _pack_folder(body.path) if body.path.strip() else None
                policy = lab.policy
        except PackError as error:
            return {"ok": False, "errors": error.problems, "warnings": [], "facts": []}, None
        if model_path is None or not Path(model_path).exists():
            return {
                "ok": False,
                "errors": ["Give the robot's URDF or MuJoCo model: the run does not name one."],
                "warnings": [],
                "facts": [],
            }, None
        if policy is None or not Path(policy).is_file():
            return {
                "ok": False,
                "errors": [f"No policy file in {run} (exported/ or model_*.pt)."],
                "warnings": [],
                "facts": [],
            }, None
        scratch = None
        if folder is None:
            import tempfile

            scratch = Path(tempfile.mkdtemp(prefix="creature-lab-run-"))
        target = folder or scratch / "robot"
        try:
            imported = import_robot(Path(model_path), target, register=False, replace=True)
            copied = target / f"{(lab.folder.name if lab else run.stem)}{Path(policy).suffix}"
            shutil.copy2(policy, copied)
            text = draft_pack(
                target / "model.xml",
                [copied],
                key=imported.key,
                title=imported.title,
                deploy=deploy,
                isaaclab=lab,
            )
            # Nothing to edit in the app: what only a person knows gets a plain stand-in.
            framework = "Isaac Lab" if lab else "unitree_rl_gym"
            for todo, value in (
                (
                    'maker = "TODO: who made the robot"',
                    f'maker = "Imported from {Path(model_path).name}"',
                ),
                (
                    'summary = "TODO: one sentence about the robot"',
                    f'summary = "Trained with {framework}."',
                ),
                (
                    'notice = "TODO: where the model and the policy come from, '
                    'and under what license"',
                    'notice = "Your own model and policy; Creature Lab does not know their '
                    'license."',
                ),
                (
                    'credit = "TODO: one line printed on every report and video"',
                    f'credit = "{imported.title}: your model and policy"',
                ),
            ):
                text = text.replace(todo, value)
            text = text.replace("  # TODO: seconds per stride", "")
            write_draft(target, text, force=True)
            report = _pack_report(validate_pack(target))
        except (ImportFailed, PackError, OSError, ValueError) as error:
            problems = error.problems if isinstance(error, PackError) else [str(error)]
            report = {"ok": False, "errors": problems, "warnings": [], "facts": []}
        report["facts"] = [
            {"name": "trained with", "value": "Isaac Lab" if lab else "unitree_rl_gym"},
            {"name": "policy", "value": Path(policy).name},
            *report.get("facts", []),
        ]
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
            return report, None
        return report, target

    @app.post("/api/robots/validate")
    def validate_robot(body: PackRequest) -> dict:
        """Check a robot pack, or import a URDF or MuJoCo model to check it (a few seconds: it
        walks or stands the robot), without adding it. With ``run``, draft it from where its
        policy was trained."""
        if body.run and body.run.strip():
            report, _ = _from_run(body, None)
            return report
        path = _pack_folder(body.path)
        if _is_pack(path):
            report = _pack_report(validate_pack(path))
            return _with_name_check(report, path)
        report, _, _ = _imported(path, None)
        return report

    @app.post("/api/robots/add")
    def add_robot(body: PackRequest) -> dict:
        """Check a robot pack (or import a URDF or MuJoCo model) and, if nothing is wrong with it,
        add it to the list."""
        from creature_lab.robots.importer import ImportFailed, default_folder, planned_key

        if body.run and body.run.strip():
            source = Path(body.path.strip().strip('"')) if body.path.strip() else None
            name_from = source if source is not None and source.exists() else Path(body.run)
            try:
                target = default_folder(planned_key(name_from))
            except ImportFailed as error:
                return {
                    "ok": False,
                    "errors": [str(error)],
                    "warnings": [],
                    "facts": [],
                    "added": False,
                }
            report, folder = _from_run(body, target)
            result = {**report, "added": False}
            if not report["ok"] or folder is None:
                return result
            try:
                register_pack(folder)
            except PackError as error:
                return {**result, "ok": False, "errors": error.problems}
            load_scene.cache_clear()
            from creature_lab.robots.pack import load_pack

            return {**result, "added": True, "key": load_pack(folder).spec.key}
        path = _pack_folder(body.path)
        if _is_pack(path):
            report = _pack_report(validate_pack(path))
            folder = path
        else:
            try:
                target = default_folder(planned_key(path))
            except ImportFailed as error:
                return {
                    "ok": False,
                    "errors": [str(error)],
                    "warnings": [],
                    "facts": [],
                    "added": False,
                }
            report, folder, _ = _imported(path, target)
        result = {**report, "added": False}
        if not report["ok"] or folder is None:
            return result
        try:
            register_pack(folder)
        except PackError as error:
            return {**result, "ok": False, "errors": error.problems}
        load_scene.cache_clear()
        return {**result, "added": True}

    @app.delete("/api/robots/{key}")
    def remove_robot(key: str) -> dict:
        """Forget a robot the person added. Its files stay where they are."""
        _require_robot(key)
        if robot_info(key).folder is None:
            raise HTTPException(409, f"{robot_info(key).title} is built in and cannot be removed")
        unregister_pack(key)
        load_scene.cache_clear()
        return {"removed": key}

    def _require_robot(key: str) -> None:
        if not known_robot(key):
            raise HTTPException(404, f"unknown robot {key!r}")

    def _require_installed(key: str) -> None:
        _require_robot(key)
        if not is_installed(key):
            raise HTTPException(409, f"{robot_info(key).title} is not downloaded yet")

    # ---- live play ------------------------------------------------------------------------
    @app.post("/api/live/start")
    def live_start(body: LiveStart) -> dict:
        """Start simulating a robot live (stopping any other live robot)."""
        _require_installed(body.robot)
        try:
            session = live.start(body.robot, body.policy)
        except KeyError as error:
            raise HTTPException(422, str(error).strip("'")) from error
        return session.describe()

    def _live(session_id: str):
        try:
            return live.get(session_id)
        except KeyError as error:
            raise HTTPException(404, "that live robot has stopped; start it again") from error

    @app.get("/api/live/{session_id}/frame")
    def live_frame(session_id: str) -> dict:
        return _live(session_id).frame()

    @app.post("/api/live/{session_id}/command")
    def live_command(session_id: str, body: LiveCommand) -> dict:
        session = _live(session_id)
        try:
            if body.reset:
                session.reset()
            if body.release:
                session.release()
            if body.targets:
                session.set_targets(body.targets)
            if body.push is not None:
                session.push(body.push, body.push_body, body.push_seconds)
            if body.load_kg is not None or body.gravity is not None or body.grip is not None:
                session.set_world(load_kg=body.load_kg, gravity=body.gravity, grip=body.grip)
            if body.paused is not None:
                session.set_paused(body.paused)
        except LiveError as error:
            raise HTTPException(422, str(error)) from error
        return {"ok": True}

    @app.post("/api/live/{session_id}/stop")
    def live_stop(session_id: str) -> dict:
        live.stop(session_id)
        return {"stopped": session_id}

    @app.post("/api/live/{session_id}/save-pose")
    def live_save_pose(session_id: str) -> dict:
        """Write the live pose as the robot's default pose (an imported robot's robot.toml)."""
        session = _live(session_id)
        try:
            path = save_pose(session.robot, session.targets())
        except LiveError as error:
            raise HTTPException(409, str(error)) from error
        load_scene.cache_clear()
        return {"saved": path.name}

    @app.get("/api/robots/{key}/torques")
    def robot_torques(key: str, load_kg: float = 0.0) -> dict:
        """Motor sizing: the torque each joint needs to hold the robot up (see torques.py)."""
        _require_installed(key)
        if not 0 <= load_kg <= 2000:
            raise HTTPException(422, "load_kg is 0 to 2000")
        from creature_lab.robots.torques import motor_sizing

        return motor_sizing(key, load_kg=load_kg, samples=300).to_dict()

    # ---- robot meshes --------------------------------------------------------------------
    @app.get("/api/robots/{key}/scene")
    def scene(key: str) -> dict:
        _require_installed(key)
        return load_scene(key).description()

    @app.get("/api/robots/{key}/mesh/{mesh_id}")
    def mesh(key: str, mesh_id: int) -> Response:
        _require_installed(key)
        data = load_scene(key)
        if mesh_id not in data.meshes:
            raise HTTPException(404, "no such mesh")
        return Response(
            data.mesh_payload(mesh_id),
            media_type=_BINARY,
            headers={"Cache-Control": "public, max-age=86400, immutable"},
        )

    @app.get("/api/robots/{key}/thumbnail")
    def robot_thumbnail(key: str) -> Response:
        _require_installed(key)
        runs = library.runs(key)
        baseline = next((r for r in runs if r.kind == "baseline"), None)
        try:
            data = thumbnails.for_robot(
                key,
                baseline.folder if baseline else None,
                pick_time(baseline.analysis, 0.0, 10.0) if baseline else 0.0,
            )
        except Exception as error:  # no OpenGL, etc.: the card falls back to a drawing
            raise HTTPException(503, f"cannot render a picture here: {error}") from error
        return Response(data, media_type="image/jpeg", headers=_NO_STORE)

    # ---- runs ----------------------------------------------------------------------------
    @app.get("/api/robots/{key}/runs")
    def runs(key: str) -> dict:
        _require_robot(key)
        return {"runs": [entry.card() for entry in library.runs(key)]}

    def _run(run_id: str):
        try:
            return library.load(run_id)
        except KeyError:
            raise HTTPException(404, NO_RUN) from None

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict:
        entry, run = _run(run_id)
        analysis = entry.analysis
        scenario = entry.scenario
        info = robot_info(entry.robot)
        return {
            **entry.card(),
            "fps": 50,
            "frames": len(run),
            "duration": float(run.time[-1]),
            "scenario": scenario,
            "cause": analysis.cause,
            "causeText": analysis.cause_text,
            "evidence": [e.model_dump() for e in analysis.evidence],
            "peakTiltDeg": round(analysis.peak_tilt_deg, 1),
            "events": {
                "pushAt": scenario["push_at_s"] if scenario["push_n"] > 0 else None,
                "pushFor": scenario["push_for_s"],
                "pushN": scenario["push_n"],
                "pushSide": scenario["push_side"],
                "fallAt": analysis.fall_time_s,
                "recoveredAt": analysis.recovered_time_s,
            },
            "tilt": _tilt_series(run),
            "credit": info.credit,
            "whatIfs": _what_ifs(entry),
            "shoveRange": _shove_range(entry),
            "terrain": terrain_description(run.scenario.terrain),
        }

    def _what_ifs(entry: Any) -> list[dict]:
        """The one-click changes offered for a run (none for a what-if run or a missing robot)."""
        if entry.what_if is not None or entry.is_test or not is_installed(entry.robot):
            return []
        if missing_extra():
            return []
        return [
            {"key": o.key, "label": o.label}
            if o.kind is None
            else {
                "key": o.key,
                "label": o.label,
                "kind": o.kind,
                "params": o.params,
                "summary": o.summary,
            }
            for o in options(entry.scenario, entry.robot)
        ]

    def _shove_range(entry: Any) -> dict | None:
        """Limits for "your own shove" on this run (none for a what-if or a missing robot)."""
        if entry.what_if is not None or entry.is_test or not is_installed(entry.robot):
            return None
        if missing_extra():
            return None
        return shove_limits(entry.scenario, entry.robot)

    @app.post("/api/runs/{run_id}/whatif")
    def what_if(run_id: str, body: WhatIfRequest) -> dict:
        try:
            entry = library.run(run_id)
        except KeyError:
            raise HTTPException(404, NO_RUN) from None
        _require_installed(entry.robot)
        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        if is_what_if(entry.name):
            raise HTTPException(409, "ask from the original run, not from a what-if")
        try:
            folder = run_what_if(
                entry.folder,
                entry.scenario,
                entry.robot,
                entry.title,
                body.change,
                shove=body.shove.model_dump() if body.shove and body.change == OWN_SHOVE else None,
                params=body.params,
            )
        except WhatIfError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            raise HTTPException(503, f"could not run that here: {error}") from error
        made = next((e for e in library.runs(entry.robot) if e.folder == folder), None)
        if made is None:
            raise HTTPException(500, "the run was saved but cannot be listed")
        return {"run": made.card()}

    @app.get("/api/runs/{run_id}/poses")
    def run_poses(run_id: str) -> Response:
        entry, run = _run(run_id)
        _require_installed(entry.robot)
        return Response(load_scene(entry.robot).pose_payload(run), media_type=_BINARY)

    @app.get("/api/runs/{run_id}/overlay")
    def run_overlay(run_id: str) -> Response:
        _, run = _run(run_id)
        return Response(overlay_payload(run), media_type=_BINARY)

    @app.get("/api/runs/{run_id}/thumbnail")
    def run_thumbnail(run_id: str) -> Response:
        entry, _ = _run(run_id)
        _require_installed(entry.robot)
        at = pick_time(entry.analysis, entry.scenario["push_at_s"], entry.scenario["seconds"])
        try:
            data = thumbnails.for_run(entry.folder, at)
        except Exception as error:
            raise HTTPException(503, f"cannot render a picture here: {error}") from error
        return Response(data, media_type="image/jpeg", headers=_NO_STORE)

    # ---- jobs ----------------------------------------------------------------------------
    @app.post("/api/robots/{key}/download")
    def download(key: str, body: DownloadRequest) -> dict:
        _require_robot(key)
        if not body.accept_license:
            raise HTTPException(400, "the license must be accepted before downloading")
        try:
            return jobs.start_download(key).snapshot()
        except RecoveryError as exc:
            raise HTTPException(503, str(exc)) from exc

    def _require_policy(key: str, policy: str) -> None:
        _require_robot(key)
        try:
            robot_info(key).policy(policy)
        except KeyError as error:
            raise HTTPException(404, str(error.args[0])) from error

    @app.get("/api/robots/{key}/weakest/{policy}")
    def weakest(key: str, policy: str) -> dict:
        """The push map of a policy: found on disk, being searched, or not made yet."""
        _require_policy(key, policy)
        return pushmaps.status(key, policy)

    @app.post("/api/robots/{key}/weakest/{policy}")
    def find_weakest(key: str, policy: str) -> dict:
        """Search for the smallest toppling shove (a couple of minutes, in the background)."""
        _require_installed(key)
        _require_policy(key, policy)
        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        if robot_info(key).base == "fixed":
            raise HTTPException(409, "an arm is bolted down: it is not shoved over")
        return pushmaps.start(key, policy)

    @app.post("/api/robots/{key}/checkup")
    def checkup(key: str, body: CheckupRequest | None = None) -> dict:
        _require_installed(key)
        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        sandbox = _sandbox_args(body) if body else []
        try:
            return jobs.start_checkup(key, sandbox).snapshot()
        except RecoveryError as exc:
            raise HTTPException(503, str(exc)) from exc

    def _sandbox_args(body: CheckupRequest) -> list[str]:
        """Each plug-in checked by its own declaration, as the CLI's --technique/--disturb."""
        from creature_lab.robots.plugins import PluginError, load_plugins, resolve

        load_plugins()
        args: list[str] = []
        for flag, kind, items in (
            ("--technique", "technique", body.techniques),
            ("--disturb", "disturbance", body.disturbances),
        ):
            for item in items:
                try:
                    use = resolve(kind, item.name, item.params)  # type: ignore[arg-type]
                except PluginError as error:
                    raise HTTPException(422, str(error)) from error
                values = [f"{k}={v}" for k, v in use.params.items()]
                if any(ch in value for value in values for ch in ",:"):
                    raise HTTPException(422, "a setting cannot contain ',' or ':'")
                args += [flag, use.name + (":" + ",".join(values) if values else "")]
        return args

    # ---- sandbox plug-ins ----------------------------------------------------------------
    def _plugins_payload(force: bool) -> dict:
        from creature_lab.robots.plugins import load_plugins, plugin_folders, plugins

        failed = load_plugins(force=force)
        return {
            "plugins": [{**p.card(), "menu": p.menu} for p in plugins()],
            "failed": [{"file": file, "error": error} for file, error in failed.items()],
            "folders": [str(folder) for folder in plugin_folders()],
        }

    # ---- regression tests ---------------------------------------------------------------
    def _recipe_error(error: Exception) -> HTTPException:
        return HTTPException(422, str(error))

    @app.post("/api/runs/{run_id}/save-test")
    def save_test_from_run(run_id: str, body: SaveTestRequest) -> dict:
        """Save this replay as a regression test. The test is kept in the app's tests folder and
        returned, so the browser can offer it as a file to keep in a repository."""
        from creature_lab.robots.recipe import RecipeError, save_test

        try:
            entry = library.run(run_id)
        except KeyError:
            raise HTTPException(404, NO_RUN) from None
        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        try:
            test, _ = save_test(
                entry.folder, None, rule=body.rule, within_s=body.within_s, name=body.name
            )
            name = regression.store(test)
        except (RecipeError, KeyError) as error:
            raise _recipe_error(error) from error
        return {"test": regression.card(name, test), "content": test.model_dump(mode="json")}

    @app.get("/api/tests")
    def saved_tests(robot: str | None = None) -> dict:
        return {"tests": regression.listing(robot)}

    @app.get("/api/tests/{name}")
    def saved_test_file(name: str) -> Response:
        from creature_lab.robots.recipe import RecipeError

        try:
            path = regression.path_of(name)
        except RecipeError as error:
            raise HTTPException(404, str(error)) from error
        return Response(
            path.read_bytes(),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.delete("/api/tests/{name}")
    def delete_saved_test(name: str) -> dict:
        """Forget a saved test, and the runs it made (the folder named for it, inside the app's
        own tests folder)."""
        from creature_lab.robots.recipe import RecipeError

        try:
            test = regression.read(name)
            regression.remove(name)
        except RecipeError as error:
            raise HTTPException(404, str(error)) from error
        shutil.rmtree(
            library.tests_root / test.robot / name.removesuffix(".test.json"), ignore_errors=True
        )
        return {"removed": name}

    @app.post("/api/tests/open")
    def open_test(body: OpenTestRequest) -> dict:
        """Keep a test the browser read from a file (checked, never run as code)."""
        from creature_lab.robots.recipe import RecipeError

        try:
            name, test = regression.store_text(body.text)
        except RecipeError as error:
            raise _recipe_error(error) from error
        return {"test": regression.card(name, test)}

    @app.post("/api/tests/{name}/run")
    def run_saved_test(name: str, body: RunTestRequest) -> dict:
        """Rerun a saved test on a policy (a checkpoint you added counts), and keep the runs so the
        app can replay them. A test takes a few seconds."""
        from creature_lab.robots.plugins import PluginError
        from creature_lab.robots.recipe import RecipeError

        try:
            return _run_and_register(name, body.policy, body.against)
        except (RecipeError, PluginError) as error:
            raise _recipe_error(error) from error
        except KeyError as error:
            raise HTTPException(404, str(error.args[0]) if error.args else "not found") from error

    def _run_and_register(name: str, policy: str | None, against: str | None) -> dict:
        from creature_lab.robots.recipe import run_test

        test = regression.read(name)
        _require_installed(test.robot)
        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        chosen = policy or (test.reference.policy if test.reference else None)
        chosen = chosen or robot_info(test.robot).default_policy
        folder = library.tests_root / test.robot / name.removesuffix(".test.json")
        with _tests_lock:
            result = run_test(test, chosen, against=against, out_dir=folder)
        runs: dict[str, str] = {}
        for attempt in (result.candidate, result.reference):
            if attempt is not None and attempt.run_folder is not None:
                runs[attempt.policy] = library.register_test_run(attempt.run_folder).id
        if result.candidate and result.reference and result.reference.run_folder:
            first, second = runs[result.candidate.policy], runs[result.reference.policy]
            library.run(first).pair, library.run(second).pair = second, first
        answer = result.to_dict()
        answer["runs"] = runs
        answer["markdown"] = result.to_markdown()
        return answer

    # ---- training runs followed by `robots watch` -------------------------------------------
    watch_name = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

    def _watch_root() -> Path:
        """`robots watch` writes beside the check-ups by default: outputs/watch/<run name>."""
        return library.root.parent / "watch"

    @app.get("/api/robots/{key}/watch")
    def followed_runs(key: str) -> dict:
        """Training runs followed for this robot: how many checkpoints, the recommendation, and
        where each case first got worse."""
        from creature_lab.robots.watch import analyse, read_history, recommendation_text

        _require_robot(key)
        found = []
        root = _watch_root()
        for folder in sorted(root.glob("*/history.json")) if root.is_dir() else []:
            history = read_history(folder.parent)
            if history.get("robot") != key or not history["checkpoints"]:
                continue
            info = analyse(history)
            found.append(
                {
                    "name": folder.parent.name,
                    "checkpoints": [row["label"] for row in history["checkpoints"]],
                    "cases": len(history.get("cases", [])),
                    "baseline": (history.get("baseline") or {}).get("policy"),
                    "recommendation": recommendation_text(history),
                    "recommended": info["recommended"],
                    "firstWorse": info["first_worse"],
                    "updated": folder.stat().st_mtime,
                }
            )
        found.sort(key=lambda item: -item["updated"])
        return {"runs": found}

    @app.get("/api/watch/{name}/history.svg")
    def followed_run_chart(name: str) -> Response:
        if not watch_name.match(name):
            raise HTTPException(404, "no such followed run")
        file = _watch_root() / name / "history.svg"
        if not file.is_file():
            raise HTTPException(404, "no such followed run")
        return Response(
            file.read_bytes(),
            media_type="image/svg+xml",
            headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
        )

    @app.post("/api/sample")
    def run_the_sample() -> dict:
        """The whole workflow on the sample robot that ships in the package, so a first visit has
        something to look at: the robot is added, a 12 N shove is saved as a test, the test is rerun
        on a leaning checkpoint, and the robot gets a check-up so its page has runs. A few seconds
        for the test, about fifteen for the check-up (once)."""
        from creature_lab.robots.checkup import run_checkup
        from creature_lab.robots.plugins import PluginError
        from creature_lab.robots.recipe import RecipeError
        from creature_lab.robots.sample import KEY, make_reference_test, prepare_sample

        if missing_extra():
            raise HTTPException(409, f"missing packages: {', '.join(missing_extra())}")
        try:
            with _tests_lock:
                prepare_sample()
                load_scene.cache_clear()
                test, _ = make_reference_test(library.tests_root / KEY / "sample-source")
                name = regression.store(test)
                if library.newest_folder(KEY) is None:
                    run_checkup(
                        KEY, "stand", library.root / f"{KEY}-sample" / "stand", workers=None
                    )
            answer = _run_and_register(name, "leaning", "stand")
        except (RecipeError, PluginError) as error:
            raise _recipe_error(error) from error
        return {**answer, "robot": KEY, "file": name}

    @app.post("/api/robots/{key}/checkpoints")
    def add_robot_checkpoint(key: str, body: CheckpointRequest) -> dict:
        """Add a policy file of the person's to a robot, so tests can run it."""
        from creature_lab.robots.checkpoints import CheckpointError, add_checkpoint, key_from_name

        _require_robot(key)
        try:
            # The app's name box takes any words: they become the title, and the key is made
            # from them ("Motion from rl_gym" -> motion_from_rl_gym).
            name = (body.key or "").strip()
            title = (body.title or "").strip() or None
            if name and not re.match(r"^[a-z][a-z0-9_]{0,47}$", name):
                title = title or name
                name = key_from_name(name)
            entry = add_checkpoint(key, _pack_folder(body.path), key=name or None, title=title)
        except CheckpointError as error:
            raise HTTPException(422, str(error)) from error
        load_scene.cache_clear()
        return {
            "policy": entry["key"],
            "title": entry["title"],
            "source": entry.get("source", ""),
            "notes": entry.get("notes", []),
        }

    @app.get("/api/plugins")
    def plugin_list() -> dict:
        return _plugins_payload(force=False)

    @app.post("/api/plugins/reload")
    def plugin_reload() -> dict:
        return _plugins_payload(force=True)

    @app.get("/api/robots/{key}/sandbox-checkups")
    def sandbox_checkups(key: str) -> dict:
        """Check-ups run with plug-ins, each compared with the plain one, policy by policy."""
        from creature_lab.robots.checkup import read_checkup
        from creature_lab.robots.compare import CompareError, compare_checkups

        _require_robot(key)
        plain = library.newest_folder(key)
        plain_by_policy = {}
        if plain is not None:
            for file in plain.glob("*/checkup.json"):
                checkup = read_checkup(file.parent)
                if not (checkup.techniques or checkup.disturbances):
                    plain_by_policy[checkup.policy] = checkup
        found = []
        for folder in library.sandbox_folders(key):
            for file in sorted(folder.glob("*/checkup.json")):
                after = read_checkup(file.parent)
                before = plain_by_policy.get(after.policy)
                item: dict[str, Any] = {
                    "folder": folder.name,
                    "policy": after.policy,
                    "policyTitle": robot_info(key).policy(after.policy).title,
                    "techniques": [t.model_dump() for t in after.techniques],
                    "disturbances": [d.model_dump() for d in after.disturbances],
                    "with": ", ".join(u.text() for u in [*after.techniques, *after.disturbances]),
                    "neverFallsUpTo": after.never_falls_up_to_n,
                    "comparison": None,
                }
                if before is not None:
                    try:
                        comparison = compare_checkups(before, after)
                    except CompareError:
                        comparison = None
                    if comparison is not None:
                        item["comparison"] = {
                            "summary": comparison.summary(),
                            "better": [c.label for c in comparison.improvements],
                            "worse": [c.label for c in comparison.regressions],
                            "inconclusive": [c.label for c in comparison.inconclusive],
                            "status": comparison.status,
                            "neverFallsUpToBefore": before.never_falls_up_to_n,
                        }
                found.append(item)
        return {"checkups": found}

    # ---- share --------------------------------------------------------------------------
    def _plain_checkup(key: str, policy: str | None):
        from creature_lab.robots.checkup import read_checkup

        folder = library.newest_folder(key)
        files = sorted(folder.glob("*/checkup.json")) if folder else []
        chosen = [f for f in files if policy is None or f.parent.name == policy] or files
        if not chosen:
            raise HTTPException(404, "no check-up yet")
        return read_checkup(chosen[0].parent)

    @app.get("/api/robots/{key}/card.svg")
    def share_card_svg(key: str, policy: str | None = None) -> Response:
        """The robustness card (SVG) of the newest check-up, for a README, a post or a slide."""
        from creature_lab.robots.card import card_svg

        _require_robot(key)
        return Response(
            card_svg(_plain_checkup(key, policy)), media_type="image/svg+xml", headers=_NO_STORE
        )

    @app.get("/api/robots/{key}/card")
    def share_card(key: str, policy: str | None = None) -> dict:
        from creature_lab.robots.card import claim, markdown

        _require_robot(key)
        checkup = _plain_checkup(key, policy)
        return {
            "claim": claim(checkup),
            "markdown": markdown(checkup, f"{key}-robustness-card.svg"),
            "svg": f"/api/robots/{key}/card.svg?policy={checkup.policy}",
        }

    @app.post("/api/builder")
    def open_builder(body: BuilderRequest) -> dict:
        try:
            return {"url": builder.open(body.preset)}
        except BuilderError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/robots/{key}/report", include_in_schema=False)
    def report_redirect(key: str) -> Response:
        # The report links to its film by a relative name, so it must live in a directory URL.
        return RedirectResponse(f"/api/robots/{key}/report/")

    @app.get("/api/robots/{key}/report/{name}", include_in_schema=False)
    @app.get("/api/robots/{key}/report/", include_in_schema=False)
    def report(key: str, name: str = "") -> Response:
        """The newest check-up's report page and the film or pictures it shows beside it."""
        _require_robot(key)
        folder = library.newest_folder(key)
        name = name or "report.html"
        # One plain file name from the allow-list, never a path: nothing else is readable here.
        page = folder / name if folder and Path(name).name == name else None
        if page is None or page.suffix.lower() not in _REPORT_FILES or not page.is_file():
            raise HTTPException(404, "no report yet: run a check-up first")
        return FileResponse(page, media_type=_REPORT_FILES[page.suffix.lower()])

    # ---- designing a creature -------------------------------------------------------------
    @app.get("/api/creatures/presets")
    def creature_presets() -> dict:
        return preset_catalog()

    @app.post("/api/creatures/build")
    def build_creature(body: BuildRequest) -> dict:
        """A resting preview, or a simulated run toward the goal, of a preset creature."""
        try:
            built = designer.build(body.preset, body.params, body.goal, simulate=body.simulate)
        except EngineMissing as error:
            raise HTTPException(409, str(error)) from error
        except CreatureError as error:
            raise HTTPException(400, str(error)) from error
        return {"scene": built.scene, "run": built.detail, "creature": built.creature}

    def _built(creature_id: str):
        try:
            return designer.get(creature_id)
        except CreatureError as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/api/creatures/{creature_id}/scene")
    def creature_scene(creature_id: str) -> dict:
        return _built(creature_id).scene

    @app.get("/api/creatures/{creature_id}/mesh/{mesh_id}")
    def creature_mesh(creature_id: str, mesh_id: int) -> Response:
        meshes = _built(creature_id).meshes
        if mesh_id not in meshes:
            raise HTTPException(404, "no such mesh")
        return Response(meshes[mesh_id], media_type=_BINARY)

    @app.get("/api/creatures/{creature_id}/poses")
    def creature_poses(creature_id: str) -> Response:
        return Response(_built(creature_id).poses, media_type=_BINARY)

    @app.get("/api/creatures/{creature_id}/overlay")
    def creature_overlay(creature_id: str) -> Response:
        return Response(_built(creature_id).overlay, media_type=_BINARY)

    @app.post("/api/creatures/{creature_id}/shove")
    def creature_shove(creature_id: str) -> dict:
        """Shove the creature at rising strengths and say how hard before it topples."""
        try:
            return designer.shove(creature_id)
        except NoSuchCreature as error:
            raise HTTPException(404, str(error)) from error
        except EngineMissing as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/creatures/{creature_id}/improve")
    def creature_improve(creature_id: str, body: ImproveRequest) -> dict:
        """Try small design changes; the answer carries a new run only if one is clearly better."""
        try:
            return designer.improve(creature_id, body.tries)
        except NoSuchCreature as error:
            raise HTTPException(404, str(error)) from error
        except EngineMissing as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/creatures/{creature_id}/export/{fmt}")
    def creature_export(creature_id: str, fmt: str) -> Response:
        """The creature as a file: its JSON spec, a MuJoCo model (MJCF) or a URDF."""
        try:
            text, media_type, filename = designer.export(creature_id, fmt)
        except NoSuchCreature as error:
            raise HTTPException(404, str(error)) from error
        except CreatureError as error:
            raise HTTPException(400, str(error)) from error
        return Response(
            text,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', **_NO_STORE},
        )

    @app.get("/api/jobs")
    def running_jobs() -> dict:
        return {"jobs": [j.snapshot() for j in jobs.active()]}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict:
        try:
            return jobs.get(job_id).snapshot()
        except KeyError:
            raise HTTPException(404, "no such job") from None

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        try:
            return jobs.cancel(job_id).snapshot()
        except KeyError:
            raise HTTPException(404, "no such job") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except RecoveryError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/api/jobs/{job_id}/acknowledge-interruption")
    def acknowledge_interruption(job_id: str, body: InterruptionReview) -> dict:
        if not body.confirmed_stopped:
            raise HTTPException(400, "confirm the check-up process has stopped before retrying")
        try:
            return jobs.acknowledge_interruption(job_id).snapshot()
        except KeyError:
            raise HTTPException(404, "no such job") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # ---- the UI --------------------------------------------------------------------------
    if (static / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=static / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:
        if path.startswith("api/"):
            raise HTTPException(404, "no such endpoint")
        target = (static / path).resolve()
        if path and target.is_file() and static.resolve() in target.parents:
            return FileResponse(target)
        index = static / "index.html"
        if not index.is_file():
            return JSONResponse(
                {"error": "the UI is not built; run `npm run build` in web-ui/"}, status_code=503
            )
        return FileResponse(index, headers=_NO_STORE)

    return app


def _tilt_series(run: Any, points: int = 250) -> list[float]:
    """The trunk's lean angle in degrees, thinned to about ``points`` samples."""
    import numpy as np

    tilt = np.degrees(np.arccos(np.clip(run.upright, -1.0, 1.0)))
    step = max(1, len(tilt) // points)
    return [round(float(v), 1) for v in tilt[::step]]
