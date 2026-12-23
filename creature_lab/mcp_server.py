"""``creature-lab mcp``: Creature Lab as tools for AI assistants (Model Context Protocol, stdio).

An assistant can list the robots and the sandbox plug-ins, shove a robot and read why it fell,
run a full check-up with plug-ins on every test, and compare two check-ups. It cannot add a
plug-in folder (plug-ins are code; a person adds folders with ``robots plugins add``) and it
must not accept a robot's license for the person: ``download_robot`` returns the notice first.

Every tool here is a plain function returning JSON-ready data, so it is tested without MCP;
``build_server`` registers them with the MCP SDK (the optional ``mcp`` extra).
"""

from __future__ import annotations

import functools
from datetime import datetime
from pathlib import Path
from typing import Any

from creature_lab import VERSION

INSTRUCTIONS = """Creature Lab runs published walking robots (Unitree G1 and H1, Pollen's \
Microduck, and robot packs people add) with their real trained policies in MuJoCo on the CPU, \
shoves them, and explains every fall from the recorded evidence.

Start with list_robots. A robot that is not downloaded needs its license accepted: call \
download_robot without accept_license, show the person the notice, and only call it again with \
accept_license=true after they agree. Never accept on their behalf.

run_test runs one walk (about a second) with an optional shove, floor grip, load, delay, terrain \
and sandbox plug-ins, and returns the verdict, the cause and the evidence. run_checkup runs the \
full check-up (a minute or two). compare_checkups says what got better or worse, e.g. a policy \
with and without a technique. list_plugins shows the disturbances (world changes), techniques \
(wrappers around the policy) and fall rules that are loaded; plugin_template returns a starter \
file to write into one of plugin_folders, then reload_plugins. Results are simulation, not \
hardware.

A person's own robot comes in with import_robot from its URDF or MuJoCo model, with no trained \
policy: it holds its pose. Tell the person every value the import says it assumed (torque \
limits, servo gains, the default pose) and ask for the real ones. A robot on legs then gets \
run_test and run_checkup (shoves while standing, a weak motor, loads); an arm gets run_checkup \
(its holding check: loads at its tip) and robot_torques (motor sizing).

A robot that exists only on paper (datasheets, drawings, notes) is drafted with draft_robot: \
read the person's documents, describe each part as a simple shape with its mass and each joint \
with its axis, range, torque and speed, and give every number a source ("datasheet p. 4"). \
draft_template shows the format. draft_robot builds it, imports it and checks it; then show \
the person what it lists as unsourced or assumed and ask for those values, show_robot to compare \
the picture with their drawings, and check_robot again after each correction. Never invent a \
number silently: a guess goes in with a source that says it is assumed."""


def _runs_root(runs_dir: Path | None) -> Path:
    if runs_dir is not None:
        return Path(runs_dir)
    from creature_lab.robots.fetch import cache_root

    return cache_root().parent / "runs"


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def _hardware_or_none(folder: Path) -> dict | None:
    from creature_lab.robots.hardware import hardware_check

    try:
        return hardware_check(folder).to_dict()
    except FileNotFoundError:
        return None


def _gait_or_none(folder: Path) -> dict | None:
    from creature_lab.robots.gait import gait_of

    try:
        return gait_of(folder).to_dict()
    except FileNotFoundError:
        return None


def _analysis(why: Any) -> dict:
    return {
        "outcome": why.outcome,
        "fell": why.fell,
        "verdict": why.verdict,
        "cause": why.cause,
        "cause_text": why.cause_text,
        "fall_time_s": why.fall_time_s,
        "distance_m": round(why.distance_m, 3),
        "peak_tilt_deg": round(why.peak_tilt_deg, 1),
        "evidence": [item.model_dump() for item in why.evidence],
    }


class Tools:
    """The tools, bound to the folder runs and check-ups are saved in."""

    def __init__(self, runs_dir: Path | None = None) -> None:
        self.runs_dir = _runs_root(runs_dir)

    # ---- what is there -------------------------------------------------------------------------

    def list_robots(self) -> dict:
        """The robots Creature Lab can run: policies, size, whether downloaded, license notice,
        and the terrain courses run_test accepts."""
        from creature_lab.robots.catalog import all_robots
        from creature_lab.robots.fetch import is_installed
        from creature_lab.robots.terrain import course
        from creature_lab.robots.terrain import key as terrain_key

        robots = []
        for key, info in all_robots().items():
            try:
                installed = is_installed(key)
            except Exception:
                installed = False
            robots.append(
                {
                    "key": key,
                    "title": info.title,
                    "maker": info.maker,
                    "summary": info.summary,
                    "height_cm": info.height_cm,
                    "downloaded": installed,
                    "base": "bolted down (an arm)" if info.base == "fixed" else "free",
                    "non_commercial": info.non_commercial,
                    "license_notice": info.license_notice,
                    "walk_command": info.walk_command,
                    "default_policy": info.default_policy,
                    "policies": [
                        {
                            "key": p.key,
                            "title": p.title,
                            "summary": p.summary,
                            "gets_up": p.gets_up,
                        }
                        for p in info.policies
                    ],
                    "checkup_shoves_n": list(info.levels.shoves_n),
                    "terrains": [terrain_key(t) for t in course(info.height_cm)],
                }
            )
        return {"robots": robots, "creature_lab": VERSION}

    def list_plugins(self) -> dict:
        """The loaded sandbox plug-ins (disturbances, techniques, fall rules) with their
        settings and defaults, plus any plug-in file that failed to load."""
        from creature_lab.robots.plugins import load_plugins, plugins

        failed = load_plugins()
        return {
            "plugins": [plugin.card() for plugin in plugins()],
            "failed_files": failed,
            "how_to_use": (
                "Pass names to run_test or run_checkup, e.g. disturbances=['moon'] or "
                "techniques=[{'name': 'smooth_actions', 'params': {'keep': 0.7}}]."
            ),
        }

    def plugin_folders(self) -> dict:
        """The folders plug-in files are loaded from (a person adds them), for writing a new
        plug-in file into one."""
        from creature_lab.robots.plugins import plugin_folders

        folders = [str(folder) for folder in plugin_folders()]
        return {
            "folders": folders,
            "note": (
                "Write a new .py file into one of these, then call reload_plugins."
                if folders
                else "No plug-in folder yet: ask the person to run "
                "`creature-lab robots plugins add FOLDER` (plug-ins are code)."
            ),
        }

    def plugin_template(self) -> dict:
        """A starter plug-in file with one disturbance, one technique and one fall rule, and the
        rules for writing them."""
        from creature_lab.robots.plugins import template

        return {
            "file": template(),
            "rules": [
                "A disturbance is fn(world, t, **settings) or a class with setup(world) and "
                "step(world, t); world.push((fx, fy, fz)) adds a force for one 50 Hz step; "
                "world.model / world.data are MuJoCo's; world.rng is seeded per run.",
                "A technique is fn(observation, policy, ctx, **settings) or a class with "
                "act(observation, policy, ctx) and reset(); call policy.act at most once per step "
                "and return an action of the same shape.",
                "A fall rule is fn(run, analysis) returning Finding(sentence, evidence=[(label, "
                "value, detail)], explains_fall=False) or None.",
                "Settings are declared as params={name: default}; the default's type is the "
                "setting's type. Robots walk along +x, +y is their left.",
            ],
        }

    def reload_plugins(self) -> dict:
        """Load the plug-in folders again (after a file was written or edited)."""
        from creature_lab.robots.plugins import load_plugins, plugins

        failed = load_plugins(force=True)
        return {"loaded": [f"{p.kind}:{p.name}" for p in plugins()], "failed_files": failed}

    # ---- running -------------------------------------------------------------------------------

    def download_robot(self, robot: str, accept_license: bool = False) -> dict:
        """Download a robot's files. Without accept_license it only returns the license notice:
        show it to the person and set accept_license=true only after they agree to it."""
        from creature_lab.sandbox import LicenseNotAccepted, download_robot

        try:
            folder = download_robot(robot, accept_license=accept_license)
        except LicenseNotAccepted as error:
            return {
                "downloaded": False,
                "needs_license_acceptance": True,
                "license_notice": error.notice,
            }
        return {"downloaded": True, "folder": str(folder)}

    def run_test(
        self,
        robot: str,
        policy: str | None = None,
        push_n: float = 0.0,
        push_side: str = "left",
        push_at_s: float = 4.0,
        seconds: float = 10.0,
        command: float | None = None,
        grip: float = 1.0,
        payload_kg: float = 0.0,
        delay_ms: float = 0.0,
        terrain: str | None = None,
        weak_joint: str | None = None,
        weak_strength: float = 1.0,
        disturbances: list[Any] | None = None,
        techniques: list[Any] | None = None,
    ) -> dict:
        """Run one walk with an optional sideways shove (push_n newtons; push_side "left" pushes
        the robot toward its left; push_at_s start time), floor grip (1 = normal), trunk load,
        command delay, terrain course key, a weak motor, and sandbox plug-ins; returns the
        verdict, the cause and the evidence, and saves the run."""
        from creature_lab.sandbox import LicenseNotAccepted, run_test

        fields: dict[str, Any] = {
            "push_n": push_n,
            "push_side": push_side,
            "push_at_s": push_at_s,
            "seconds": seconds,
            "grip": grip,
            "payload_kg": payload_kg,
            "delay_ms": delay_ms,
            "terrain": terrain,
            "weak_joint": weak_joint,
            "weak_strength": weak_strength,
        }
        if command is not None:
            fields["command"] = command
        folder = self.runs_dir / f"{robot.replace('-', '_')}-{_stamp()}"
        try:
            run, why = run_test(
                robot,
                policy,
                disturbances=disturbances or [],
                techniques=techniques or [],
                save_to=folder,
                **fields,
            )
        except LicenseNotAccepted as error:
            return {
                "ran": False,
                "needs_license_acceptance": True,
                "license_notice": error.notice,
                "next": "Show the person the notice; if they agree, call download_robot with "
                "accept_license=true.",
            }
        return {
            "ran": True,
            "robot": run.scenario.robot,
            "policy": run.scenario.policy,
            "scenario": run.scenario.model_dump(mode="json"),
            **_analysis(why),
            "plugins": run.provenance.get("plugins", []),
            "run_folder": str(folder),
        }

    def explain_run(self, run_folder: str) -> dict:
        """Explain a saved run again (with the plug-ins and fall rules loaded now)."""
        from creature_lab.robots.analysis import analyze
        from creature_lab.robots.plugins import load_plugins
        from creature_lab.robots.types import RobotRun

        folder = Path(run_folder)
        if not (folder / "robot_run.json").is_file():
            return {"error": f"no robot_run.json in {folder}"}
        load_plugins()
        run = RobotRun.read(folder)
        return {"scenario": run.scenario.model_dump(mode="json"), **_analysis(analyze(run))}

    def run_checkup(
        self,
        robot: str,
        policy: str | None = None,
        disturbances: list[Any] | None = None,
        techniques: list[Any] | None = None,
    ) -> dict:
        """The full check-up of one policy: shoves of rising strength at several moments of the
        stride, stairs, ramps, rough ground, stepping stones, weak motors, late commands, slippery
        floors and loads, with the plug-ins on every test. Takes a minute or two. ``train_next``
        lists what the failures suggest changing in training (pushes, foot friction, motor
        strength, command delay, carried mass, terrain, commands), with the setting in mjlab,
        Isaac Lab and legged_gym; ``hardware`` says whether its normal walking would be safe for
        the real joints and motors."""
        from creature_lab.robots.advice import train_next
        from creature_lab.robots.catalog import robot_info
        from creature_lab.robots.report import PolicyResult, write_report
        from creature_lab.sandbox import LicenseNotAccepted, robot_key
        from creature_lab.sandbox import run_checkup as full_checkup

        key = robot_key(robot)
        if robot_info(key).base == "fixed":
            return self._holdcheck(key)
        chosen = policy or robot_info(key).default_policy
        out_root = self.runs_dir / f"checkup-{key}-{_stamp()}"
        folder = out_root / chosen
        try:
            checkup = full_checkup(
                key,
                chosen,
                folder,
                disturbances=disturbances or [],
                techniques=techniques or [],
                workers=None,
            )
        except LicenseNotAccepted as error:
            return {
                "ran": False,
                "needs_license_acceptance": True,
                "license_notice": error.notice,
            }
        report = write_report(out_root, [PolicyResult(checkup, folder)])
        return {
            "ran": True,
            "robot": key,
            "policy": checkup.policy,
            "train_next": [item.to_dict() for item in train_next(checkup)],
            "hardware": _hardware_or_none(folder),
            "gait": _gait_or_none(folder),
            "never_falls_up_to_n": checkup.never_falls_up_to_n,
            "never_stays_down_up_to_n": checkup.never_stays_down_up_to_n,
            "baseline": checkup.baseline.verdict,
            "shoves": [
                {
                    "force_n": row.force_n,
                    "of": row.total,
                    "stayed_up": row.stayed_up,
                    "got_up": row.got_up,
                    "stayed_down": row.stayed_down,
                }
                for row in checkup.shoves
            ],
            "conditions": [
                {
                    "test": item.label,
                    "passed": item.passed,
                    "verdict": item.analysis.verdict,
                    "cause": item.analysis.cause,
                }
                for item in checkup.conditions
            ],
            "disturbances": [item.model_dump() for item in checkup.disturbances],
            "techniques": [item.model_dump() for item in checkup.techniques],
            "checkup_folder": str(folder),
            "report_html": str(report),
        }

    def _holdcheck(self, key: str) -> dict:
        """An arm's check-up: holding its pose, then loads at its tip, then a weak motor."""
        from creature_lab.robots.holdcheck import run_holdcheck

        folder = self.runs_dir / f"holdcheck-{key}-{_stamp()}"
        result = run_holdcheck(key, folder)
        return {
            "ran": True,
            "robot": key,
            "kind": "holding check (an arm)",
            "summary": result.summary(),
            "holds_up_to_kg": result.holds_up_to_kg,
            "tip": result.tip,
            "reach_m": result.reach_m,
            "tests": [
                row.model_dump(exclude={"run"})
                for row in [result.baseline, *result.loads, *result.weak_motor]
            ],
            "motor_sizing": result.sizing,
            "checkup_folder": str(folder),
        }

    def import_robot(
        self,
        model_path: str,
        title: str | None = None,
        maker: str | None = None,
        base: str = "auto",
    ) -> dict:
        """Bring in the person's own robot from a URDF, xacro or MuJoCo model file (or a folder
        holding one), with no trained policy: it holds its pose. base is "free" (it stands on the
        floor), "fixed" (bolted down, like an arm) or "auto". Returns every joint with its range,
        default angle and torque limit, what was assumed (tell the person and ask for the real
        values), and a five-second trial. The robot is then added for run_test, run_checkup and
        robot_torques."""
        from creature_lab.robots.importer import ImportFailed
        from creature_lab.robots.importer import import_robot as do_import
        from creature_lab.robots.pack import PackError, register_pack
        from creature_lab.robots.packcheck import validate_pack

        if base not in ("auto", "free", "fixed"):
            return {"error": "base is free, fixed or auto"}
        try:
            result = do_import(
                Path(model_path), title=title, maker=maker, base=base, register=False
            )
        except (ImportFailed, PackError, OSError) as error:
            return {"imported": False, "error": str(error)}
        report = validate_pack(result.folder)
        added = False
        if report.ok:
            register_pack(result.folder)
            added = True
        return {
            "imported": True,
            "added": added,
            "robot": result.key,
            "title": result.title,
            "base": result.base,
            "why_that_base": result.base_reason,
            "tip": result.tip,
            "mass_kg": round(result.mass_kg, 3),
            "height_cm": result.height_cm,
            "joints": [
                {
                    "joint": joint.name,
                    "range": joint.range,
                    "default": round(joint.default, 4),
                    "torque_limit": round(joint.torque_limit, 4),
                    "torque_limit_from": joint.limit_source,
                }
                for joint in result.joints
            ],
            "assumed": result.assumed,
            "notes": result.notes,
            "trial": {k: v for k, v in report.facts.items() if k.startswith("trial")},
            "errors": report.errors,
            "warnings": report.warnings,
            "pack_folder": str(result.folder),
            "edit_to_correct": str(result.folder / "robot.toml"),
        }

    def robot_torques(self, robot: str, load_kg: float = 0.0) -> dict:
        """Motor sizing: the torque each joint needs to hold the robot up, as a share of its
        limit. An arm: its default pose and the worst of 500 poses, with and without load_kg at
        its tip, and the heaviest load each joint can hold. A robot on legs: standing still, with
        and without load_kg on its trunk."""
        from creature_lab.robots.torques import motor_sizing
        from creature_lab.sandbox import robot_key

        if not 0 <= load_kg <= 2000:
            return {"error": "load_kg is 0 to 2000"}
        return motor_sizing(robot_key(robot), load_kg=load_kg).to_dict()

    def draft_template(self) -> dict:
        """The format draft_robot takes: an example (a small desk arm, every number sourced) and
        the JSON schema. Parts are simple shapes (box, cylinder, sphere, capsule) with a mass;
        each part but the base has a joint to its parent with an axis, a range in degrees (metres
        for a slide), a torque (N·m) and a speed (deg/s), and a "sources" entry per number."""
        from creature_lab.robots.draft import RobotDraft

        return {"example": _DRAFT_EXAMPLE, "schema": RobotDraft.model_json_schema()}

    def draft_robot(self, draft: dict) -> dict:
        """Build a robot from what its documents say (the format: draft_template). It writes a
        URDF, imports it with no trained policy (it holds its pose), checks it, and returns what
        was given without a source, what was assumed, and any problem (parts overlapping at rest,
        a motor that cannot hold it up, a total mass that does not match). Drafting the same
        name again replaces the earlier draft."""
        from creature_lab.robots.draft import RobotDraft, draft_robot

        return draft_robot(RobotDraft.model_validate(draft))

    def check_robot(self, robot: str, total_mass_kg: float | None = None) -> dict:
        """What does not add up about a robot: parts overlapping at rest, motors that cannot hold
        its default pose, a total mass far from total_mass_kg, and whether it stands (or holds)
        by itself."""
        from creature_lab.robots.robotcheck import check_robot
        from creature_lab.sandbox import robot_key

        return check_robot(robot_key(robot), total_mass_kg)

    def show_robot(self, robot: str) -> dict:
        """A picture of the robot in its default pose, three-quarters on (a PNG file; the
        assistant also receives it as an image), to compare with its drawings."""
        from creature_lab.robots.robotcheck import picture
        from creature_lab.sandbox import robot_key

        key = robot_key(robot)
        path = picture(key, self.runs_dir / "pictures" / f"{key}-{_stamp()}.png")
        return {"robot": key, "picture": str(path)}

    def compare_checkups(
        self, before_folder: str, after_folder: str, allow_legacy: bool = False
    ) -> dict:
        """What got better or worse between two check-ups of the same robot (folders returned by
        run_checkup or written by `creature-lab robots checkup`). The status is pass, regression
        or inconclusive (with the reasons). allow_legacy compares a check-up saved by an older
        version as it is."""
        from creature_lab.robots.compare import CompareError
        from creature_lab.sandbox import compare

        try:
            comparison = compare(before_folder, after_folder, allow_legacy=allow_legacy)
        except (CompareError, FileNotFoundError) as error:
            return {"error": str(error)}
        return {
            "summary": comparison.summary(),
            "status": comparison.status,
            "worse": [change.label for change in comparison.regressions],
            "better": [change.label for change in comparison.improvements],
            "inconclusive": [change.label for change in comparison.inconclusive],
            **comparison.model_dump(mode="json"),
        }

    def diagnose_policy(self, robot: str, policy: str | None = None, seconds: float = 5.0) -> dict:
        """Why does this walking policy not walk? Walk the pack; if it falls or stalls, walk it
        again with one suspected mistake corrected at a time (gravity sign, joint order, action
        scale, joint-velocity scale, default pose, gains) and name the one change that works,
        with the line to change. It never edits the pack."""
        from creature_lab.robots.catalog import robot_info
        from creature_lab.robots.doctor import diagnose
        from creature_lab.robots.pack import pack_for
        from creature_lab.sandbox import LicenseNotAccepted, _require_installed, robot_key

        key = robot_key(robot)
        info = robot_info(key)
        if not info.pack:
            raise ValueError(f"{info.title} is not a robot pack: the doctor checks packs")
        chosen = policy or info.default_policy
        if not info.policy(chosen).walks:
            raise ValueError(f"{chosen} only holds a pose; the doctor checks walking policies")
        try:
            _require_installed(key)
        except LicenseNotAccepted as error:
            return {"ran": False, "needs_license_acceptance": True, "license_notice": error.notice}
        diagnosis = diagnose(pack_for(key), chosen, seconds=seconds)
        return {"ran": True, **diagnosis.to_dict(), "summary": diagnosis.summary()}

    def save_regression_test(
        self,
        run_folder: str,
        rule: str = "stays_up",
        within_s: float = 2.0,
        name: str | None = None,
        note: str = "",
        view: str | None = None,
    ) -> dict:
        """Save a run (a folder with robot_run.json, from run_test or a check-up) as a regression
        test: the exact case, a pass rule ("stays_up", "walks", or "recovers_speed": the forward
        speed back within within_s seconds of the shove ending) and what the run did. Rerun it
        on any policy with run_regression_test. view: an https link where anyone can watch the
        case, such as the case in a public demo."""
        from creature_lab.robots.recipe import save_test

        out = self.runs_dir / f"test-{_stamp()}.test.json"
        test, path = save_test(
            Path(run_folder), out, rule=rule, within_s=within_s, name=name, note=note, view=view
        )
        return {"saved": str(path), "test": test.model_dump(mode="json")}

    def run_regression_test(
        self,
        test_file: str,
        policy: str | None = None,
        against: str | None = None,
        rerun_reference: bool = False,
    ) -> dict:
        """Rerun a saved regression test on a policy or checkpoint (see add_checkpoint). The
        answer's status is pass, fixed, fail, regression (the reference passes where this policy
        does not), still_failing or inconclusive (the robot's model or the setup differs), with
        the reasons. Give against to run a second policy for comparison."""
        from creature_lab.robots.catalog import robot_info
        from creature_lab.robots.recipe import read_test, run_test, write_result
        from creature_lab.sandbox import LicenseNotAccepted, _require_installed

        test = read_test(Path(test_file))
        try:
            _require_installed(test.robot)
        except LicenseNotAccepted as error:
            return {
                "ran": False,
                "needs_license_acceptance": True,
                "license_notice": error.notice,
            }
        chosen = policy or (test.reference.policy if test.reference else None)
        chosen = chosen or robot_info(test.robot).default_policy
        out = self.runs_dir / f"test-run-{_stamp()}"
        result = run_test(
            test, chosen, against=against, rerun_reference=rerun_reference, out_dir=out
        )
        write_result(result, out)
        return {"ran": True, **result.to_dict(), "result_folder": str(out)}

    def add_checkpoint(
        self, robot: str, file: str, key: str | None = None, title: str | None = None
    ) -> dict:
        """Add a policy file of your own to a robot so tests can run it under the name key: .onnx,
        .pt (a TorchScript export or an rsl_rl checkpoint such as model_1500.pt, read without
        PyTorch) or .npz. Nothing is copied; the file's hash is recorded. ``notes`` warns, for
        one, about an ONNX export whose memory restarts every step."""
        from creature_lab.robots.checkpoints import add_checkpoint
        from creature_lab.sandbox import robot_key

        return add_checkpoint(robot_key(robot), Path(file), key=key, title=title)

    def find_weakest_point(self, robot: str, policy: str | None = None) -> dict:
        """The smallest shove that topples the policy, searched in eight directions at four
        moments of the stride, eight from each side (a push-recovery map; a couple of minutes),
        with the weakest case saved as two regression tests (just under the limit: it stands;
        just over: it falls)."""
        from creature_lab.robots.catalog import robot_info
        from creature_lab.robots.weakest import push_map, push_map_svg, save_weakest_tests
        from creature_lab.sandbox import robot_key

        key = robot_key(robot)
        chosen = policy or robot_info(key).default_policy
        found = push_map(key, chosen, workers=None)
        folder = self.runs_dir / f"weakest-{key}-{_stamp()}"
        tests = save_weakest_tests(found, folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "push_map.svg").write_text(push_map_svg(found), encoding="utf-8")
        return {**found.to_dict(), "tests": [str(t) for t in tests], "folder": str(folder)}

    def hardware_check(self, results_folder: str, policy: str | None = None) -> dict:
        """Ready for hardware? From a check-up's runs of normal walking: joints at their end
        stops, motors at their torque limit, motor heat, chatter, joint speed, landing force and
        the cost of transport, each ok, check, risk or info, with where it happened."""
        from creature_lab.robots.compare import find_checkup
        from creature_lab.robots.hardware import hardware_check

        return hardware_check(find_checkup(Path(results_folder), policy)).to_dict()


#: Tools that only read: a client may call them without asking each time.
READ_ONLY = (
    "list_robots",
    "list_plugins",
    "plugin_folders",
    "plugin_template",
    "explain_run",
    "robot_torques",
    "draft_template",
    "check_robot",
    "hardware_check",
)
TOOL_NAMES = (
    "list_robots",
    "list_plugins",
    "plugin_folders",
    "plugin_template",
    "reload_plugins",
    "download_robot",
    "run_test",
    "explain_run",
    "run_checkup",
    "compare_checkups",
    "import_robot",
    "robot_torques",
    "draft_template",
    "draft_robot",
    "check_robot",
    "show_robot",
    "diagnose_policy",
    "save_regression_test",
    "run_regression_test",
    "add_checkpoint",
    "find_weakest_point",
    "hardware_check",
)

#: draft_template's example: a small desk arm, as an assistant would write it from a datasheet.
_DRAFT_EXAMPLE = {
    "name": "Desk arm",
    "maker": "Example Robotics",
    "base": "fixed",
    "total_mass_kg": 2.8,
    "documents": ["DA-4 datasheet rev C", "DA-4 assembly drawing"],
    "links": [
        {
            "name": "base",
            "shape": "cylinder",
            "size": [0.07, 0.06],
            "mass_kg": 1.2,
            "sources": {"mass_kg": "datasheet p. 2", "size": "drawing A-1"},
        },
        {
            "name": "turret",
            "parent": "base",
            "joint": "yaw",
            "axis": [0, 0, 1],
            "origin": [0, 0, 0.03],
            "range": [-170, 170],
            "torque": 4.0,
            "speed": 180,
            "shape": "cylinder",
            "size": [0.045, 0.08],
            "along": "z",
            "mass_kg": 0.5,
            "sources": {
                "mass_kg": "datasheet p. 2",
                "torque": "datasheet p. 3 (J1 rated torque)",
                "range": "datasheet p. 3",
                "speed": "datasheet p. 3",
                "size": "drawing A-2",
                "origin": "drawing A-2",
            },
        },
        {
            "name": "upper_arm",
            "parent": "turret",
            "joint": "shoulder",
            "axis": [0, 1, 0],
            "origin": [0, 0, 0.08],
            "range": [-90, 90],
            "torque": 6.0,
            "speed": 120,
            "shape": "box",
            "size": [0.25, 0.05, 0.05],
            "along": "x",
            "mass_kg": 0.7,
            "sources": {
                "mass_kg": "datasheet p. 2",
                "torque": "datasheet p. 3 (J2 rated torque)",
                "range": "datasheet p. 3",
                "speed": "datasheet p. 3",
                "size": "drawing A-3",
                "origin": "drawing A-3",
            },
        },
        {
            "name": "forearm",
            "parent": "upper_arm",
            "joint": "elbow",
            "axis": [0, 1, 0],
            "origin": [0.25, 0, 0],
            "range": [-135, 135],
            "torque": 3.0,
            "speed": 120,
            "shape": "box",
            "size": [0.2, 0.04, 0.04],
            "along": "x",
            "mass_kg": 0.4,
            "sources": {
                "mass_kg": "datasheet p. 2",
                "torque": "assumed: J3 is the same servo as J4 x 2.5, not in the datasheet",
                "range": "datasheet p. 3",
                "speed": "datasheet p. 3",
                "size": "drawing A-4",
                "origin": "drawing A-4",
            },
        },
    ],
}


def _answer_mistakes(method):
    """A tool that returns ``{"error": ...}`` for a wrong robot, plug-in, setting or folder, so
    the assistant reads what to fix instead of a generic tool failure."""
    from pydantic import ValidationError

    from creature_lab.robots.plugins import PluginError

    @functools.wraps(method)
    def tool(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors()
            )
            return {"error": f"invalid value: {problems}"}
        except KeyError as error:
            return {"error": str(error.args[0]) if error.args else "not found"}
        except (PluginError, ValueError, FileNotFoundError, RuntimeError) as error:
            return {"error": str(error)}

    return tool


def _with_picture(method):
    """show_robot's answer plus the picture itself, as an image the assistant can look at."""

    @functools.wraps(method)
    def tool(*args, **kwargs):
        answer = method(*args, **kwargs)
        if not isinstance(answer, dict) or "picture" not in answer:
            return answer
        from mcp.server.mcpserver import Image

        return [answer, Image(path=answer["picture"])]

    return tool


def build_server(runs_dir: Path | None = None):
    """The MCP server with every tool registered (needs the ``mcp`` extra)."""
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    tools = Tools(runs_dir)
    server = MCPServer(
        "creature-lab",
        title="Creature Lab",
        instructions=INSTRUCTIONS,
        version=VERSION,
        website_url="https://github.com/oney-erge/Creature-Lab",
    )
    for name in TOOL_NAMES:
        method = getattr(tools, name)
        annotations = ToolAnnotations(
            read_only_hint=name in READ_ONLY,
            destructive_hint=False,
            open_world_hint=name == "download_robot",
        )
        tool = _answer_mistakes(method)
        if name == "show_robot":
            tool = _with_picture(tool)
        server.tool(name=name, annotations=annotations)(tool)
        _refuse_unknown_arguments(server, name)
    return server


def _refuse_unknown_arguments(server, name: str) -> None:
    """A misspelt argument must fail, not be dropped: ``force_n`` for ``push_n`` would run the
    case with no shove and report that the robot stood."""
    manager = getattr(server, "_tool_manager", None)
    tool = manager.get_tool(name) if manager is not None else None
    model = getattr(getattr(tool, "fn_metadata", None), "arg_model", None)
    if model is None:  # a library version that works differently keeps its own behaviour
        return
    model.model_config = {**model.model_config, "extra": "forbid"}
    model.model_rebuild(force=True)


def main(runs_dir: Path | None = None) -> None:
    build_server(runs_dir).run("stdio")
