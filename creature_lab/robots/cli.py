"""``creature-lab robots``: fetch published robots and check them up."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from creature_lab.robots.catalog import all_robots, robot_info
from creature_lab.robots.fetch import (
    FetchError,
    cache_root,
    ensure_robot,
    is_installed,
    missing_extra,
    robot_dir,
)
from creature_lab.robots.pack import (
    PackError,
    register_pack,
    registry_status,
    unregister_pack,
)

robots_app = typer.Typer(
    help="Check up a walking policy, a published robot's or your own: shoves, terrain, weak "
    "motors, slippery floors, with an explanation of every fall, and what to train next."
)
console = Console()


def _require_extra() -> None:
    missing = missing_extra()
    if missing:
        console.print(
            f"[red]Missing {', '.join(missing)}.[/red] Install the robots extra: "
            "[bold]uv sync --inexact --extra robots[/bold]"
        )
        raise typer.Exit(code=2)


def _require_mujoco() -> None:
    """Importing a robot and sizing its motors need MuJoCo, not the policy runtime."""
    import importlib.util

    if importlib.util.find_spec("mujoco") is None:
        console.print(
            "[red]Missing mujoco.[/red] Install the robots extra: "
            "[bold]uv sync --inexact --extra robots[/bold]"
        )
        raise typer.Exit(code=2)


def _ensure_downloaded(robot: str, accept: bool) -> None:
    if is_installed(robot):
        return
    info = robot_info(robot)
    if info.folder is not None:
        console.print(
            f"[red]{info.title}'s files are missing from {info.folder}.[/red] Put the folder "
            f"back, or run: creature-lab robots remove {robot}"
        )
        raise typer.Exit(code=1)
    console.print(Panel(info.license_notice, title=f"{info.title}: before you download"))
    if not accept and not (sys.stdin.isatty() and typer.confirm("Download it now?", default=True)):
        console.print(
            "Not downloaded. Re-run with [bold]--yes[/bold] to accept, or: "
            f"creature-lab robots fetch {robot}"
        )
        raise typer.Exit(code=1)
    try:
        folder = ensure_robot(robot, progress=lambda message: console.print(f"  {message}"))
    except FetchError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    console.print(f"Saved to {folder}")


def _robot_arg(robot: str) -> str:
    key = robot.replace("-", "_")
    known = all_robots()
    if key not in known:
        # The names as `robots list` shows them and the commands take them (unitree-g1).
        names = ", ".join(name.replace("_", "-") for name in known)
        raise typer.BadParameter(f"no robot {robot!r}; choose one of: {names}")
    return key


DisturbOption = Annotated[
    list[str] | None,
    typer.Option(
        "--disturb",
        help="A sandbox disturbance, e.g. moon or gust:weight_fraction=0.3 (repeatable). "
        "See: creature-lab robots plugins list",
    ),
]
TechniqueOption = Annotated[
    list[str] | None,
    typer.Option(
        "--technique",
        help="A sandbox technique wrapped around the policy, e.g. smooth_actions:keep=0.7 "
        "(repeatable, innermost first).",
    ),
]


WorkersOption = Annotated[
    int | None,
    typer.Option(
        "--workers",
        min=1,
        max=61,
        help="Tests run at a time. Without it: half the logical processors, at most 8 (or "
        "CREATURE_LAB_WORKERS). The results are the same for any number.",
    ),
]


def _sandbox(disturb: list[str] | None, technique: list[str] | None) -> tuple[list, list]:
    """Load the plug-ins and read ``--disturb`` / ``--technique`` into settings-complete uses."""
    from creature_lab.robots.plugins import PluginError, load_plugins, parse_spec

    for file, why in load_plugins().items():
        console.print(f"[yellow]Plug-in file skipped:[/yellow] {file}: {why}")
    try:
        return (
            [parse_spec("disturbance", text) for text in disturb or []],
            [parse_spec("technique", text) for text in technique or []],
        )
    except PluginError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=2) from error


@robots_app.command("list")
def list_robots() -> None:
    """Show the robots Creature Lab can check up and whether they are downloaded."""
    table = Table(title=f"Robots (downloads go to {cache_root()})")
    for column in ("Robot", "Maker", "Height", "Policies", "Downloaded"):
        table.add_column(column)
    for info in all_robots().values():
        if info.folder is not None:
            ready = "yours" if is_installed(info.key) else "[red]files missing[/red]"
        else:
            ready = "yes" if is_installed(info.key) else "no"
        table.add_row(
            info.key.replace("_", "-"),
            info.maker,
            f"{info.height_cm} cm",
            ", ".join(p.key for p in info.policies),
            ready,
        )
    console.print(table)
    for key, (folder, info, problem) in registry_status().items():
        if info is None:
            console.print(f"[red]{key}[/red] ({folder}) cannot be read: {problem}")


@robots_app.command("fetch")
def fetch(
    robot: Annotated[str, typer.Argument(help="a built-in robot, e.g. unitree-g1")],
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Download a robot's model files, verified against pinned hashes."""
    key = _robot_arg(robot)
    if robot_info(key).folder is not None:
        console.print(f"{robot_info(key).title} is your own robot; nothing to download.")
        return
    _ensure_downloaded(key, yes)
    console.print(f"{robot_info(key).title} is ready in {robot_dir(key)}")


def _show_report(report) -> None:
    for problem in report.errors:
        console.print(f"[red]error[/red]   {problem}", highlight=False)
    for warning in report.warnings:
        console.print(f"[yellow]warning[/yellow] {warning}", highlight=False)
    for name, value in report.facts.items():
        console.print(f"[dim]{name}[/dim]  {value}", highlight=False)


@robots_app.command("init")
def init(
    folder: Annotated[
        Path | None,
        typer.Argument(
            help="A folder holding your model and policies (with --deploy: the model's folder "
            "when left out)."
        ),
    ] = None,
    model: Annotated[
        Path | None,
        typer.Option(
            "--model",
            help="The MuJoCo file (default: the only .xml, or the robot file a scene includes).",
        ),
    ] = None,
    policy: Annotated[
        list[Path] | None,
        typer.Option(
            "--policy", help="A policy file (repeatable; default: every .onnx, .pt and .npz)."
        ),
    ] = None,
    key: Annotated[
        str | None, typer.Option(help="The robot's key (default: the folder name).")
    ] = None,
    title: Annotated[
        str | None, typer.Option(help="The robot's name (default: the folder name).")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing robot.toml.")] = False,
    run: Annotated[
        Path | None,
        typer.Option(
            "--run",
            help="A training run's folder: its newest policy (an exported .onnx, else the "
            "newest .pt, up to two folders down) is copied into FOLDER and used.",
        ),
    ] = None,
    deploy: Annotated[
        Path | None,
        typer.Option(
            "--deploy",
            help="A unitree_rl_gym deploy config (deploy/deploy_mujoco/configs/g1.yaml): its "
            "model, policy, gains, default pose, scales and observation layout.",
        ),
    ] = None,
    isaaclab: Annotated[
        Path | None,
        typer.Option(
            "--isaaclab",
            help="An Isaac Lab run folder (logs/rsl_rl/<experiment>/<date>): its policy (the "
            "exported ONNX, else the newest checkpoint) is copied into FOLDER, and params/env.yaml "
            "gives the observation terms, scales, gains, default pose and joint order.",
        ),
    ] = None,
) -> None:
    """Draft robot.toml from your model and policies, reading what they already say.

    Joint order, gains, default pose, action scales and the observation layout come from an ONNX
    policy's metadata (mjlab writes it) or a unitree_rl_gym deploy config (--deploy), and from the
    model; what only you know is left as TODO. With --run, the policy is the newest one a
    training run wrote. A PyTorch .pt policy is read without PyTorch.
    """
    import shutil

    from creature_lab.robots.packinit import (
        draft_pack,
        find_exported_policy,
        read_deploy_config,
        robot_model,
        write_draft,
    )

    config = None
    if deploy is not None:
        try:
            config = read_deploy_config(deploy)
        except PackError as error:
            console.print(f"[red]{escape(str(error))}[/red]", highlight=False)
            raise typer.Exit(code=1) from error
        if config.model is None or not config.model.is_file():
            console.print(f"[red]{deploy.name}'s xml_path is not a file: {config.model}[/red]")
            raise typer.Exit(code=1)
        found = robot_model([config.model, *config.model.parent.glob("*.xml")])
        if found is not None and found != config.model:
            console.print(
                f"Model: [bold]{found.name}[/bold] (the robot file {config.model.name} includes; "
                "Creature Lab adds its own floor)"
            )
        model = (found or config.model).resolve()
        if folder is None:
            folder = model.parent
        if policy is None and config.policy is not None and config.policy.is_file():
            target_file = folder.expanduser().resolve() / config.policy.name
            if config.policy.resolve() != target_file:
                if target_file.exists() and not force:
                    console.print(f"[red]{target_file} already exists; use --force.[/red]")
                    raise typer.Exit(code=1)
                shutil.copy2(config.policy, target_file)
                console.print(f"Policy: [bold]{config.policy}[/bold] (copied beside the model)")
            policy = [target_file]
        if key is None:
            key = f"{deploy.stem.lower()}_rl_gym"
        if title is None:
            title = f"{deploy.stem.upper().replace('_', '-')} (unitree_rl_gym)"
    if folder is None:
        console.print("[red]Name the folder holding your model and policies.[/red]")
        raise typer.Exit(code=1)
    folder = folder.expanduser().resolve()
    lab = None
    if isaaclab is not None:
        from creature_lab.robots.isaaclab import read_run

        try:
            lab = read_run(isaaclab)
        except PackError as error:
            console.print(f"[red]{escape(str(error))}[/red]", highlight=False)
            raise typer.Exit(code=1) from error
        if policy is None:
            if lab.policy is None:
                console.print(f"[red]No policy in {lab.folder} (exported/ or model_*.pt).[/red]")
                raise typer.Exit(code=1)
            target_file = folder / f"{lab.folder.name}{lab.policy.suffix}"
            if target_file.exists() and not force:
                console.print(f"[red]{target_file} already exists; use --force.[/red]")
                raise typer.Exit(code=1)
            shutil.copy2(lab.policy, target_file)
            console.print(f"Policy: [bold]{lab.policy}[/bold] (copied as {target_file.name})")
            policy = [target_file]
    if not folder.is_dir():
        console.print(f"[red]{folder} is not a folder.[/red]")
        raise typer.Exit(code=1)
    if run is not None:
        try:
            exported = find_exported_policy(run)
        except ValueError as error:
            console.print(f"[red]{error}[/red]", highlight=False)
            raise typer.Exit(code=1) from error
        target_file = folder / exported.name
        if exported.resolve() != target_file.resolve():
            shutil.copy2(exported, target_file)
        console.print(f"Policy from the run: [bold]{exported}[/bold]")
        policy = [Path(exported.name)]
    models = (
        [model.expanduser()]
        if model
        else [p for p in sorted(folder.glob("*.xml")) if p.name != "checkup_scene.xml"]
    )
    if len(models) > 1 and (included := robot_model(models)) is not None:
        console.print(
            f"Model: [bold]{included.name}[/bold] (another file includes it as its robot; "
            "Creature Lab adds its own floor)"
        )
        models = [included]
    if len(models) != 1:
        console.print(
            "[red]Say which MuJoCo file to use with --model[/red] "
            f"({len(models)} .xml files in {folder})."
        )
        raise typer.Exit(code=1)
    policies = (
        [p.expanduser() for p in policy]
        if policy
        else sorted([*folder.glob("*.onnx"), *folder.glob("*.pt"), *folder.glob("*.npz")])
    )
    if not policies:
        console.print(
            "[red]No policy found.[/red] Put an .onnx, .pt or .npz file in the folder, or use "
            "--policy."
        )
        raise typer.Exit(code=1)
    try:
        model_path = models[0] if models[0].is_absolute() else folder / models[0]
        policy_paths = [p if p.is_absolute() else folder / p for p in policies]
        for path in (model_path, *policy_paths):
            path.resolve().relative_to(folder)
        text = draft_pack(
            model_path.resolve(),
            [p.resolve() for p in policy_paths],
            key=key,
            title=title,
            deploy=config,
            isaaclab=lab,
        )
        target = write_draft(folder, text, force=force)
    except ValueError as error:  # a path outside the folder, or a PackError
        console.print(f"[red]{error}[/red]", highlight=False)
        raise typer.Exit(code=1) from error
    console.print(f"Wrote [bold]{target}[/bold]. Fix the lines that say TODO, then run:")
    console.print(f"  creature-lab robots validate {folder}")


@robots_app.command("validate")
def validate(
    folder: Annotated[Path, typer.Argument(help="A folder holding robot.toml (or the file).")],
    trial: Annotated[
        bool,
        typer.Option(
            "--trial/--no-trial",
            help="Also walk the robot (ten seconds, as long as the check-up's baseline).",
        ),
    ] = True,
    trace: Annotated[
        Path | None,
        typer.Option(
            "--trace",
            help="A reference trace recorded where the policy was trained (.npz, see "
            "docs/ROBOT_PACKS.md): compare what the policy was told and answered, term by term.",
        ),
    ] = None,
    policy: Annotated[
        str | None, typer.Option("--policy", help="With --trace: the policy to check.")
    ] = None,
) -> None:
    """Check your own robot pack: every likely mistake in plain words, then a short trial walk."""
    from creature_lab.robots.packcheck import validate_pack

    report = validate_pack(folder, simulate=trial)
    _show_report(report)
    if not report.ok:
        console.print("[red]Not usable yet.[/red] Fix the errors above and run this again.")
        raise typer.Exit(code=1)
    if trace is not None:
        from creature_lab.robots.pack import load_pack
        from creature_lab.robots.trace import TraceError, check_trace

        pack = load_pack(folder)
        chosen = policy or next(
            (p.key for p in pack.spec.policies if p.file is not None), pack.spec.policies[0].key
        )
        try:
            result = check_trace(pack, chosen, trace)
        except TraceError as error:
            console.print(f"[red]error:[/red] {error}")
            raise typer.Exit(code=2) from error
        console.print(
            Panel(result.summary(), border_style="green" if result.ok else "red", title="trace")
        )
        if not result.ok:
            raise typer.Exit(code=1)
    console.print("[green]Ready to add:[/green] creature-lab robots add " + str(folder))


@robots_app.command("record-trace")
def record_trace_command(
    folder: Annotated[Path, typer.Argument(help="A folder holding robot.toml (or the file).")],
    out: Annotated[Path, typer.Option("--out", help="Where to write the trace (.npz).")] = Path(
        "trace.npz"
    ),
    policy: Annotated[str | None, typer.Option("--policy", help="The policy to walk.")] = None,
    seconds: Annotated[float, typer.Option("--seconds", help="How long to record.")] = 4.0,
) -> None:
    """Record a reference trace from a pack that is known to work: the format `robots validate
    --trace` reads. To check a pack against a training environment, record the same arrays there."""
    from creature_lab.robots.pack import load_pack
    from creature_lab.robots.trace import TraceError, record_trace

    _require_extra()
    pack = load_pack(folder)
    chosen = policy or next(
        (p.key for p in pack.spec.policies if p.file is not None), pack.spec.policies[0].key
    )
    try:
        path = record_trace(pack, chosen, out, seconds)
    except TraceError as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    console.print(f"Trace: [bold]{path}[/bold]")


@robots_app.command("add")
def add(
    folder: Annotated[Path, typer.Argument(help="A folder holding robot.toml.")],
) -> None:
    """Add your own robot and policy, so check-ups, the report and the app can use them.

    The folder stays where it is (nothing is copied), so edits to robot.toml or the policy are
    picked up. Only add folders you trust: Creature Lab opens the model and policy files in it.
    """
    from creature_lab.robots.packcheck import validate_pack

    report = validate_pack(folder)
    _show_report(report)
    if not report.ok:
        console.print("[red]Not added.[/red] Fix the errors above and run this again.")
        raise typer.Exit(code=1)
    try:
        info = register_pack(folder)
    except PackError as error:
        console.print(f"[red]Not added.[/red] {error}")
        raise typer.Exit(code=1) from error
    key = info.key.replace("_", "-")
    console.print(
        f"[green]Added {info.title}.[/green] Check it up with: creature-lab robots checkup {key}"
    )


@robots_app.command("import")
def import_command(
    model: Annotated[
        Path,
        typer.Argument(help="A URDF, xacro or MuJoCo model (.xml), or a folder holding one."),
    ],
    key: Annotated[str | None, typer.Option("--key", help="Short name to use for it.")] = None,
    title: Annotated[str | None, typer.Option("--title", help="Name shown for it.")] = None,
    maker: Annotated[str | None, typer.Option("--maker", help="Who made the robot.")] = None,
    base: Annotated[
        str,
        typer.Option(
            "--base",
            help="free (stands on the floor), fixed (bolted down, like an arm), or auto.",
        ),
    ] = "auto",
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Folder to write the robot to (default: beside downloads)."),
    ] = None,
    replace: Annotated[
        bool, typer.Option("--replace", help="Import over an earlier import in --out.")
    ] = False,
    check: Annotated[
        bool, typer.Option("--check/--no-check", help="Also hold it still for five seconds.")
    ] = True,
) -> None:
    """Bring in any robot from its URDF or MuJoCo model, with no trained policy needed.

    Writes a robot pack whose built-in policy holds every joint at its default angle, adds it, and
    says what it had to assume (torque limits, servo gains, the default pose). Then: a robot on
    legs gets `robots checkup` (shoves while standing, a weak motor, loads); an arm gets the
    holding check (`robots checkup`) and motor sizing (`robots torques`).
    """
    _require_mujoco()
    from creature_lab.robots.importer import ImportFailed, import_robot
    from creature_lab.robots.packcheck import validate_pack

    if base not in ("auto", "free", "fixed"):
        console.print("[red]--base is free, fixed or auto.[/red]")
        raise typer.Exit(code=2)
    try:
        result = import_robot(
            model,
            out,
            key=key,
            title=title,
            maker=maker,
            base=base,
            replace=replace,
            register=False,
        )
    except (ImportFailed, PackError) as error:
        console.print(f"[red]Not imported.[/red] {error}")
        raise typer.Exit(code=1) from error
    arm = result.base == "fixed"
    based = "bolted down" if arm else "free"
    where = f", loads at its {result.tip}" if arm else ""
    console.print(
        f"[green]Imported {result.title}[/green] ({result.key}): {len(result.joints)} joints, "
        f"{result.mass_kg:.3g} kg, {result.height_cm} cm, {based} ({result.base_reason}){where}"
    )
    table = Table(title="Joints")
    for column in ("Joint", "Range", "Default", "Torque limit", "From"):
        table.add_column(column)
    for joint in result.joints:
        span = f"{joint.range[0]:.2f} to {joint.range[1]:.2f}" if joint.range else "free"
        table.add_row(
            joint.name,
            span,
            f"{joint.default:+.2f}",
            f"{joint.torque_limit:.3g}",
            joint.limit_source,
        )
    console.print(table)
    for line in result.assumed:
        console.print(f"[yellow]Assumed:[/yellow] {line}")
    for line in result.notes:
        console.print(f"Note: {line}")
    report = validate_pack(result.folder, simulate=check)
    for name, value in report.facts.items():
        if name.startswith("trial"):
            console.print(f"Trial: {value}")
    for line in report.errors:
        console.print(f"[red]Error:[/red] {line}")
    for line in report.warnings:
        console.print(f"[yellow]Warning:[/yellow] {line}")
    if not report.ok:
        console.print(f"[red]Not added.[/red] The pack is in {result.folder}; fix it and add it.")
        raise typer.Exit(code=1)
    try:
        register_pack(result.folder)
    except PackError as error:
        console.print(f"[red]Not added.[/red] {error}")
        raise typer.Exit(code=1) from error
    shown = result.key.replace("_", "-")
    console.print(f"Written to {result.folder} (robot.toml lists every assumption; edit freely).")
    if arm:
        console.print(
            f"Next: creature-lab robots checkup {shown}   (the holding check)\n"
            f"      creature-lab robots torques {shown} --load 2   (motor sizing)"
        )
    else:
        console.print(
            f"Next: creature-lab robots try {shown} --push 50   (one shove)\n"
            f"      creature-lab robots checkup {shown}   (shoves, a weak motor, loads)"
        )


@robots_app.command("torques")
def torques_command(
    robot: Annotated[str, typer.Argument(help="A robot you added or imported.")],
    load: Annotated[
        float,
        typer.Option("--load", help="Kilograms at an arm's tip (or on a legged robot's trunk)."),
    ] = 0.0,
    samples: Annotated[
        int, typer.Option("--samples", help="Random poses tried for an arm's worst case.")
    ] = 500,
    json_output: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Motor sizing: the torque each joint needs to hold the robot up, as a share of its limit.

    An arm: in its default pose and the worst of many poses, with and without a load at its tip,
    and the heaviest load each joint can hold. A robot on legs: standing still, with and without a
    load on its trunk.
    """
    import json

    key = _robot_arg(robot)
    _require_mujoco()
    from creature_lab.robots.torques import motor_sizing

    if not 0 <= load <= 2000 or not 0 <= samples <= 100_000:
        console.print("[red]--load is 0 to 2000 kg and --samples 0 to 100000.[/red]")
        raise typer.Exit(code=2)
    report = motor_sizing(key, load_kg=load, samples=samples)
    if json_output:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
        return
    table = Table(title=f"{robot_info(key).title}: motor sizing")
    columns = ["Joint", "Limit", "Holding"]
    if load:
        columns.append(f"With {load:g} kg")
    if report.base == "fixed":
        columns += ["Worst pose", "Most it holds"]
    for column in columns:
        table.add_column(column)

    def cell(value: float | None, limit: float) -> str:
        if value is None:
            return "-"
        value = value if abs(value) > 1e-6 * limit else 0.0  # rounding noise of an unloaded joint
        share = value / limit
        text = f"{value:.3g} ({100 * share:.0f}%)"
        return f"[red]{text}[/red]" if share > 1 else text

    for row in report.rows:
        line = [row.joint, f"{row.limit:.3g}", cell(row.holding, row.limit)]
        if load:
            line.append(cell(row.loaded, row.limit))
        if report.base == "fixed":
            most = row.max_load_kg
            line += [
                cell(row.worst, row.limit),
                "any" if most is None or most == float("inf") or most > 1e5 else f"{most:.3g} kg",
            ]
        table.add_row(*line)
    console.print(table)
    console.print(report.summary())
    for note in report.notes:
        console.print(f"[dim]{note}[/dim]")


@robots_app.command("draft")
def draft_command(
    spec: Annotated[Path, typer.Argument(help="A robot draft (JSON): see docs/DRAFT_A_ROBOT.md.")],
) -> None:
    """Build a robot from what its documents say: parts as shapes with masses, joints with their
    ranges, torques and speeds, each number with its source. Writes a URDF, imports it with no
    trained policy, checks it, and lists what has no source or was assumed."""
    import json

    _require_mujoco()
    from pydantic import ValidationError

    from creature_lab.robots.draft import RobotDraft, draft_robot
    from creature_lab.robots.importer import ImportFailed

    try:
        draft = RobotDraft.model_validate(json.loads(spec.read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError) as error:
        console.print(f"[red]Not a robot draft.[/red] {error}")
        raise typer.Exit(code=1) from error
    try:
        result = draft_robot(draft)
    except (ImportFailed, PackError) as error:
        console.print(f"[red]Not built.[/red] {error}")
        raise typer.Exit(code=1) from error
    shown = result["robot"].replace("_", "-")
    console.print(
        f"[green]Drafted {result['title']}[/green] ({result['robot']}): "
        f"{len(result['joints'])} joints, {result['mass_kg']:.3g} kg, {result['base']}"
    )
    for line in result["unsourced"]:
        console.print(f"[yellow]No source:[/yellow] {line}")
    for line in result["assumed"]:
        console.print(f"[yellow]Assumed:[/yellow] {line}")
    for line in result["errors"] + result["problems"]:
        console.print(f"[red]Problem:[/red] {line}")
    for line in result["notes"]:
        console.print(f"Note: {line}")
    for name, value in result["facts"].items():
        console.print(f"{name}: {value}")
    console.print(f"URDF: {result['urdf']}")
    console.print(
        f"Next: creature-lab robots picture {shown}   creature-lab app (Play live)   "
        f"creature-lab robots check {shown}"
    )
    if result["errors"] or result["problems"]:
        raise typer.Exit(code=1)


@robots_app.command("check")
def check_command(
    robot: Annotated[str, typer.Argument(help="A robot you added, imported or drafted.")],
    mass: Annotated[
        float | None, typer.Option("--mass", help="The total mass its documents state (kg).")
    ] = None,
) -> None:
    """What does not add up: parts overlapping at rest, motors that cannot hold its default pose,
    a total mass far from --mass, and whether it stands (or holds) by itself."""
    key = _robot_arg(robot)
    _require_mujoco()
    from creature_lab.robots.robotcheck import check_robot

    result = check_robot(key, mass)
    for line in result["problems"]:
        console.print(f"[red]Problem:[/red] {line}")
    for line in result["notes"]:
        console.print(f"[yellow]Note:[/yellow] {line}")
    for name, value in result["facts"].items():
        console.print(f"{name}: {value}")
    if result["ok"]:
        console.print("[green]Nothing that does not add up.[/green]")
    else:
        raise typer.Exit(code=1)


@robots_app.command("picture")
def picture_command(
    robot: Annotated[str, typer.Argument(help="A robot you added, imported or drafted.")],
    out: Annotated[Path | None, typer.Option("--out", help="PNG file to write.")] = None,
) -> None:
    """Draw the robot in its default pose, to compare with its drawings."""
    key = _robot_arg(robot)
    _require_mujoco()
    from creature_lab.robots.robotcheck import picture

    try:
        path = picture(key, out or Path(f"{key}.png"))
    except RuntimeError as error:
        console.print(f"[red]No picture.[/red] {error}")
        raise typer.Exit(code=1) from error
    console.print(f"Picture: [bold]{path}[/bold]")


@robots_app.command("remove")
def remove(
    robot: Annotated[str, typer.Argument(help="The key of a robot you added.")],
) -> None:
    """Forget a robot you added. Its folder and files are left exactly as they are."""
    key = robot.replace("-", "_")
    try:
        folder = unregister_pack(key)
    except KeyError:
        console.print(f"[red]{robot} is not one of your added robots.[/red]")
        raise typer.Exit(code=1) from None
    console.print(f"Removed {robot}. Its files are still in {folder}.")


@robots_app.command("checkup")
def checkup(
    robot: Annotated[str, typer.Argument(help="a built-in robot (robots list) or one you added")],
    policy: Annotated[
        list[str] | None, typer.Option("--policy", help="Policy to test (repeatable).")
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output folder.")] = None,
    film: Annotated[bool, typer.Option("--film", help="Also encode the 1080p film.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
    disturb: DisturbOption = None,
    technique: TechniqueOption = None,
    weak_joint: Annotated[
        str | None,
        typer.Option(
            "--weak-joint",
            help="The motor the weak-motor tests weaken (a joint name). Without it the first "
            "policy's hardest-working motor is used for every policy, so they are compared "
            "on the same one.",
        ),
    ] = None,
    phases: Annotated[
        int,
        typer.Option(
            "--phases",
            min=1,
            max=64,
            help="Side shoves per strength, spread across the stride (8). More shoves let a "
            "comparison tell a real change from chance.",
        ),
    ] = 8,
    repeats: Annotated[
        int,
        typer.Option(
            "--repeats",
            min=1,
            max=50,
            help="Run every terrain, motor, grip and load test this many times, each repeat from "
            "a slightly different start (1). With 5 or more, compare says which changes are "
            "beyond chance.",
        ),
    ] = 1,
    workers: WorkersOption = None,
) -> None:
    """Run the full check-up and write an HTML report (and optionally a film).

    With --disturb or --technique every test runs with those sandbox plug-ins, so the result
    compares with a plain check-up: creature-lab robots compare PLAIN_DIR WITH_DIR
    For a release gate, --phases 16 --repeats 5 gives every row a count that compare can test.
    """
    key = _robot_arg(robot)
    info = robot_info(key)
    _require_extra()
    disturbances, techniques = _sandbox(disturb, technique)
    from creature_lab.robots.checkup import add_twins, run_checkup
    from creature_lab.robots.film import film_name, make_film
    from creature_lab.robots.report import PolicyResult, limit_text, write_report

    _ensure_downloaded(key, yes)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if info.base == "fixed":  # an arm is not shoved over: it is asked to hold loads
        _holdcheck(key, out or Path("outputs") / "checkup" / f"{robot}-{stamp}")
        return
    keys = policy or [p.key for p in info.policies]
    for name in keys:
        info.policy(name)
    keys = sorted(keys, key=lambda name: info.policy(name).gets_up)  # "before" first
    out_dir = out or Path("outputs") / "checkup" / f"{robot}-{stamp}"
    results = []
    for name in keys:
        console.print(f"[bold]{info.title} · {info.policy(name).title}[/bold]")
        folder = out_dir / name
        result = run_checkup(
            key,
            name,
            folder,
            progress=lambda m: console.print(f"  {m}"),
            disturbances=disturbances,
            techniques=techniques,
            weak_joint_name=weak_joint,
            phases=phases,
            repeats=repeats,
            workers=workers,
        )
        results.append(PolicyResult(result, folder))
        if weak_joint is None and result.inputs is not None:
            weak_joint = result.inputs.weak_joint  # every later policy weakens the same motor
    if len(results) > 1:  # so every shove can be watched under both policies, side by side
        add_twins(
            {item.checkup.policy: item.folder for item in results},
            progress=lambda m: console.print(f"  {m}"),
            workers=workers,
        )
    table = Table(title=f"{info.title} check-up")
    for column in ("Policy", "Baseline", "Never falls up to", "Never stays down up to"):
        table.add_column(column)
    for item in results:
        c = item.checkup
        table.add_row(
            info.policy(c.policy).title,
            c.baseline.verdict,
            limit_text(c.never_falls_up_to_n, c),
            limit_text(c.never_stays_down_up_to_n, c),
        )
    console.print(table)
    film_file = None
    if film:
        console.print("Encoding the film (about 5 minutes)...")
        film_file = make_film(out_dir, progress=lambda m: console.print(f"  {m}")).name
    elif (out_dir / film_name(key)).exists():
        film_file = film_name(key)
    report = write_report(out_dir, results, film=film_file)
    _print_train_next(results)
    console.print(f"Report: [bold]{report}[/bold]")
    console.print(
        "[dim]See it in the app: start `creature-lab app` in this folder (it shows the "
        "check-ups under outputs/checkup).[/dim]"
        if out is None
        else f"[dim]Settings for mjlab, Isaac Lab and legged_gym: creature-lab robots train-next "
        f"{out_dir}[/dim]"
    )


def _print_train_next(results) -> None:
    """The first changes to try in training, one line each, per policy."""
    from creature_lab.robots.advice import mass_from_runs, train_next

    for item in results:
        checkup = item.checkup
        if checkup.mass_kg is None:
            checkup = checkup.model_copy(update={"mass_kg": mass_from_runs(item.folder)})
        advice = train_next(checkup)
        if not advice:
            continue
        title = robot_info(checkup.robot).policy(checkup.policy).title
        console.print(f"[bold]Train next[/bold] ({title}):")
        for entry in advice[:4]:
            console.print(f"  - {escape(entry.title)}: {escape(entry.evidence)}")


@robots_app.command("train-next")
def train_next_command(
    results: Annotated[
        Path, typer.Argument(help="A check-up folder (checkup.json), or one holding policies.")
    ],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy, when the folder holds several.")
    ] = None,
    framework: Annotated[
        str | None,
        typer.Option(
            "--framework", help="Only this framework's settings: mjlab, isaaclab or legged_gym."
        ),
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the advice as JSON.")
    ] = None,
) -> None:
    """What a check-up's failures suggest changing in training: pushes, foot friction, motor
    strength, command delay, carried mass or terrain, with a starting value and the setting to
    change in mjlab, Isaac Lab and legged_gym (unitree_rl_gym). Reads saved results only."""
    from creature_lab.robots.advice import FRAMEWORKS, mass_from_runs, train_next
    from creature_lab.robots.checkup import read_checkup
    from creature_lab.robots.compare import CompareError, find_checkup

    try:
        folder = find_checkup(results, policy)
    except (CompareError, FileNotFoundError) as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    checkup = read_checkup(folder)
    if checkup.mass_kg is None:
        checkup = checkup.model_copy(update={"mass_kg": mass_from_runs(folder)})
    advice = train_next(checkup)
    names = {
        "mjlab": "mjlab",
        "isaaclab": "Isaac Lab",
        "isaac": "Isaac Lab",
        "legged_gym": "legged_gym",
        "unitree_rl_gym": "legged_gym",
    }
    wanted = FRAMEWORKS
    if framework is not None:
        if framework.lower() not in names:
            console.print("[red]error:[/red] --framework is mjlab, isaaclab or legged_gym")
            raise typer.Exit(code=2)
        wanted = (names[framework.lower()],)
    if not advice:
        console.print("Nothing failed in this check-up: no change to suggest.")
    for number, item in enumerate(advice, 1):
        console.print(f"[bold]{number}. {escape(item.title)}[/bold]")
        console.print(f"   {escape(item.evidence)}")
        console.print(f"   {escape(item.change)}")
        for name in wanted:
            if name in item.settings:
                console.print(f"   [dim]{name}:[/dim] {escape(item.settings[name])}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps([item.to_dict() for item in advice], indent=2) + "\n", encoding="utf-8"
        )
        console.print(f"JSON: {json_out}")


@robots_app.command("weakest")
def weakest_command(
    robot: Annotated[str, typer.Argument(help="a built-in robot (robots list) or one you added")],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy (default: the robot's own).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Output folder (default: outputs/weakest/...).")
    ] = None,
    max_n: Annotated[
        float | None,
        typer.Option(
            "--max", help="The strongest shove tried, in N (default: twice the ladder's)."
        ),
    ] = None,
    motors: Annotated[
        bool,
        typer.Option(
            "--motors/--no-motors",
            help="Also find how weak each motor can get before it cannot walk (slower).",
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
    workers: WorkersOption = None,
) -> None:
    """Find the weakest point: the smallest shove that topples the policy, from eight directions
    at four moments of the stride (eight from each side), as a push map and two tests. With
    --motors, the least share of each motor's torque it can walk with."""
    from creature_lab.robots.analysis import joint_text
    from creature_lab.robots.weakest import (
        direction_words,
        motor_margins,
        push_map,
        push_map_svg,
        save_weakest_tests,
    )

    key = _robot_arg(robot)
    info = robot_info(key)
    _require_extra()
    _ensure_downloaded(key, yes)
    if info.base == "fixed":
        console.print(f"[red]{info.title} is bolted down: it is not shoved over.[/red]")
        raise typer.Exit(code=2)
    chosen = policy or info.default_policy
    try:
        info.policy(chosen)
    except KeyError as error:
        console.print(f"[red]{escape(str(error.args[0]))}[/red]")
        raise typer.Exit(code=2) from error
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = out or Path("outputs") / "weakest" / f"{robot}-{chosen}-{stamp}"

    def show(message: str) -> None:
        console.print(f"  {message}")

    found = push_map(key, chosen, max_n=max_n, progress=show, workers=workers)
    folder.mkdir(parents=True, exist_ok=True)
    table = Table(
        title=f"{info.title} · {info.policy(chosen).title}: smallest shove that topples it"
    )
    table.add_column("Shoved")
    moments = sorted({cell.push_at_s for cell in found.cells})
    for phase_at in moments:
        table.add_column(f"{phase_at:.1f} s", justify="right")
    for angle in sorted({cell.angle_deg for cell in found.cells}):
        at = {c.push_at_s: c for c in found.cells if c.angle_deg == angle}
        row = [direction_words(angle)]
        for moment in moments:
            cell = at.get(moment)
            row.append(
                "" if cell is None else "none" if cell.fell_n is None else f"{cell.fell_n:.0f} N"
            )
        table.add_row(*row)
    console.print(table)
    console.print(escape(found.summary()))
    data = found.to_dict()
    tests = save_weakest_tests(found, folder)
    if motors:
        margins = motor_margins(key, chosen, progress=show, workers=workers)
        data["motors"] = [{"joint": m.joint, "needs": m.needs} for m in margins]
        motor_table = Table(title="How weak each motor can get before it cannot walk 10 s")
        motor_table.add_column("Motor")
        motor_table.add_column("Needs at least", justify="right")
        for margin in margins:
            motor_table.add_row(joint_text(margin.joint), f"{margin.needs:.0%} of its torque")
        console.print(motor_table)
    (folder / "push_map.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (folder / "push_map.svg").write_text(push_map_svg(found), encoding="utf-8")
    console.print(f"Map: [bold]{folder / 'push_map.svg'}[/bold]")
    for test in tests:
        console.print(f"Test: [bold]{test}[/bold]")


@robots_app.command("scoreboard")
def scoreboard_command(
    results: Annotated[
        list[Path], typer.Argument(help="Folders holding check-ups (such as outputs/checkup).")
    ],
    out: Annotated[Path, typer.Option("--out", help="The page to write.")] = Path(
        "scoreboard.html"
    ),
    maps: Annotated[
        Path | None,
        typer.Option("--maps", help="Where `robots weakest` wrote its maps (outputs/weakest)."),
    ] = Path("outputs") / "weakest",
) -> None:
    """Write a public page of checked policies: one row per robot and policy, from the newest
    check-up of each, with push maps where `robots weakest` made them. Reads saved results only."""
    from creature_lab.robots.scoreboard import write_scoreboard

    try:
        count = write_scoreboard(results, out, maps)
    except FileNotFoundError as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    console.print(f"Page: [bold]{out}[/bold] ({count} policies)")


@robots_app.command("export-log")
def export_log_command(
    run_folder: Annotated[Path, typer.Argument(help="A saved run (robot_run.json).")],
    out: Annotated[Path, typer.Option("--out", help="Where to write the CSV.")] = Path("log.csv"),
) -> None:
    """Write a saved simulation run as a robot log (CSV): the format `real-log` reads, as a
    template for your robot's logger."""
    from creature_lab.robots.reallog import LogError, log_from_run, write_csv
    from creature_lab.robots.types import RobotRun

    try:
        path = write_csv(log_from_run(RobotRun.read(run_folder)), out)
    except (LogError, FileNotFoundError) as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    console.print(f"Log: [bold]{path}[/bold]")


@robots_app.command("real-log")
def real_log_command(
    log: Annotated[Path, typer.Argument(help="Your robot's log: .csv, .npz or .mcap (ROS 2).")],
    robot: Annotated[str, typer.Option("--robot", help="The robot it was recorded on.")],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy it ran (default: the robot's own).")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the comparison as JSON.")
    ] = None,
    joint_topic: Annotated[
        str, typer.Option("--joint-topic", help="MCAP: the JointState topic.")
    ] = "/joint_states",
    target_topic: Annotated[
        str | None,
        typer.Option("--target-topic", help="MCAP: the JointState topic of the asked angles."),
    ] = None,
    imu_topic: Annotated[str, typer.Option("--imu-topic", help="MCAP: the Imu topic.")] = "/imu",
    command_topic: Annotated[
        str, typer.Option("--command-topic", help="MCAP: the Twist command topic.")
    ] = "/cmd_vel",
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Sim versus real: compare your robot's recorded log with the same policy in simulation,
    given the log's commands. Says where they differ: how far behind their targets the motors run,
    how much each joint moves, where it sits, how often it steps."""
    from creature_lab.robots.analysis import joint_text
    from creature_lab.robots.reallog import (
        LogError,
        compare_logs,
        log_from_run,
        read_log,
        simulate_like,
    )

    key = _robot_arg(robot)
    info = robot_info(key)
    _require_extra()
    _ensure_downloaded(key, yes)
    chosen = policy or info.default_policy
    try:
        info.policy(chosen)
        real = read_log(
            log,
            joint_topic=joint_topic,
            target_topic=target_topic,
            imu_topic=imu_topic,
            command_topic=command_topic,
        )
        sim = log_from_run(simulate_like(real, key, chosen)).resampled()
        gap = compare_logs(real, sim, key, chosen)
    except KeyError as error:
        console.print(f"[red]{escape(str(error.args[0]))}[/red]")
        raise typer.Exit(code=2) from error
    except LogError as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    table = Table(title=f"{info.title}: your log and the simulation ({gap.seconds:g} s)")
    for column in ("Joint", "Moves (real, sim)", "Sits off by", "Lag ms (real, sim)"):
        table.add_column(column)

    def lag(value: float | None) -> str:
        return "-" if value is None else f"{value:.0f}"

    for joint in gap.joints:
        table.add_row(
            joint_text(joint.joint),
            f"{joint.real_range:.2f}, {joint.sim_range:.2f} rad",
            f"{joint.offset:+.3f} rad",
            f"{lag(joint.real_lag_ms)}, {lag(joint.sim_lag_ms)}",
        )
    console.print(table)
    for finding in gap.findings or [gap.summary]:
        console.print(f"- {escape(finding)}")
    for missing in gap.missing:
        console.print(f"[dim]The log has no {escape(missing)}.[/dim]")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(gap.to_dict(), indent=2) + chr(10), encoding="utf-8")
        console.print(f"JSON: {json_out}")


@robots_app.command("gait")
def gait_command(
    results: Annotated[
        Path, typer.Argument(help="A check-up folder (or one holding policies), or a run folder.")
    ],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy, when the folder holds several.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the result as JSON.")
    ] = None,
) -> None:
    """Gait quality: how each foot walks (time on the ground, steps a second, swing clearance,
    slip, left-right symmetry, the footfall pattern). Reads saved results only."""
    from creature_lab.robots.compare import CompareError, find_checkup
    from creature_lab.robots.gait import gait_of

    try:
        folder = (
            results if (results / "robot_run.json").is_file() else find_checkup(results, policy)
        )
        gait = gait_of(folder)
    except (CompareError, FileNotFoundError) as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    if not gait.missing:
        table = Table(title=f"{gait.robot.replace('_', ' ')} · {gait.policy}: gait")
        for column in ("Foot", "On ground", "Steps/s", "Clears", "Slips", "Peak force", "Phase"):
            table.add_column(column)
        for foot in gait.feet:
            table.add_row(
                foot.name,
                f"{foot.duty:.0%}",
                f"{foot.steps_per_s:.2f}",
                "never lifts" if foot.clearance_cm is None else f"{foot.clearance_cm:g} cm",
                f"{foot.slip_mps:.2f} m/s",
                f"{foot.peak_force_weights:.1f} x weight",
                "-" if foot.phase is None else f"{foot.phase:.2f}",
            )
        console.print(table)
    console.print(escape(gait.summary))
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(gait.to_dict(), indent=2) + chr(10), encoding="utf-8")
        console.print(f"JSON: {json_out}")


@robots_app.command("hardware")
def hardware_command(
    results: Annotated[
        Path, typer.Argument(help="A check-up folder (checkup.json), or one holding policies.")
    ],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy, when the folder holds several.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the result as JSON.")
    ] = None,
    fail_on_risk: Annotated[
        bool, typer.Option("--fail-on-risk", help="For CI: exit 1 when any item is a risk.")
    ] = False,
) -> None:
    """Ready for hardware? From a check-up's runs of normal walking: joints at their end stops,
    motors at their torque limit, motor heat, chatter, joint speed, landing force, and the cost of
    transport. Reads saved results only."""
    from creature_lab.robots.compare import CompareError, find_checkup
    from creature_lab.robots.hardware import hardware_check

    try:
        check = hardware_check(find_checkup(results, policy))
    except (CompareError, FileNotFoundError) as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    colour = {"ok": "green", "check": "yellow", "risk": "red", "info": "dim"}
    table = Table(title=f"{check.robot.replace('_', ' ')} · {check.policy}: ready for hardware?")
    for column in ("", "Item", "Worst", "Where"):
        table.add_column(column)
    for item in check.items:
        table.add_row(
            f"[{colour[item.status]}]{item.status}[/{colour[item.status]}]",
            item.title,
            item.value,
            escape(item.where),
        )
    console.print(table)
    console.print(f"[bold]{escape(check.verdict)}[/bold]")
    for item in check.items:
        if item.status in ("check", "risk"):
            console.print(f"  {item.title}: {escape(item.rule)}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(check.to_dict(), indent=2) + "\n", encoding="utf-8")
        console.print(f"JSON: {json_out}")
    if fail_on_risk and any(item.status == "risk" for item in check.items):
        raise typer.Exit(code=1)


@robots_app.command("physics-check")
def physics_check_command(
    results: Annotated[
        Path, typer.Argument(help="A check-up folder (checkup.json), or one holding policies.")
    ],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy, when the folder holds several.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the result as JSON.")
    ] = None,
    fail_on_fragile: Annotated[
        bool,
        typer.Option(
            "--fail-on-fragile", help="For CI: exit 1 when any verdict changes with the physics."
        ),
    ] = False,
    workers: WorkersOption = None,
) -> None:
    """Is it the simulator? Rerun every saved run of a check-up with the physics step halved,
    softer and stiffer contacts, and elliptic friction cones, and say which verdicts change
    (fragile). About four times as long as the check-up's saved runs."""
    from creature_lab.robots.compare import CompareError, find_checkup
    from creature_lab.robots.physics import VARIANTS, physics_check

    _require_extra()
    try:
        folder = find_checkup(results, policy)
        check = physics_check(
            folder, progress=lambda m: console.print(f"  {escape(m)}"), workers=workers
        )
    except (CompareError, FileNotFoundError) as error:
        console.print(f"[red]error:[/red] {escape(str(error))}")
        raise typer.Exit(code=2) from error
    table = Table(title=f"{check.robot.replace('_', ' ')} · {check.policy}: other physics")
    table.add_column("Run")
    table.add_column("As recorded")
    for name in VARIANTS:
        table.add_column(name.replace("_", " "))
    for case in check.cases:
        cells = [
            ending if ending == case.recorded else f"[yellow]{ending}[/yellow]"
            for ending in case.others.values()
        ]
        table.add_row(escape(case.title), case.recorded, *cells)
    console.print(table)
    console.print(check.summary())
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(check.to_dict(), indent=2) + "\n", encoding="utf-8")
        console.print(f"JSON: {json_out}")
    if fail_on_fragile and check.fragile:
        raise typer.Exit(code=1)


def _holdcheck(key: str, out_dir: Path) -> None:
    """The holding check of an arm, printed and saved as holdcheck.json."""
    from creature_lab.robots.holdcheck import run_holdcheck

    info = robot_info(key)
    console.print(f"[bold]{info.title} · holding check[/bold]")
    result = run_holdcheck(key, out_dir, progress=lambda m: console.print(f"  {m}"))
    table = Table(title=f"{info.title}: holding loads at its {result.tip.replace('_', ' ')}")
    for column in ("Test", "Held", "Tip moved", "Hardest motor"):
        table.add_column(column)
    for row in [result.baseline, *result.loads, *result.weak_motor]:
        table.add_row(
            row.label,
            "[green]yes[/green]" if row.held else "[red]no[/red]",
            f"{row.sag_cm:.1f} cm",
            f"{row.hardest_joint} at {100 * row.hardest_share:.0f}%"
            + (" (at its limit)" if row.at_limit_s else ""),
        )
    console.print(table)
    console.print(result.summary())
    console.print(result.sizing.get("summary", ""))
    console.print(f"Saved: [bold]{out_dir / 'holdcheck.json'}[/bold]")


@robots_app.command("film")
def film_command(
    results: Annotated[Path, typer.Argument(help="A folder written by `robots checkup`.")],
) -> None:
    """Encode the 1080p film for existing check-up results."""
    _require_extra()
    from creature_lab.robots.checkup import read_checkup
    from creature_lab.robots.film import make_film, output_robot
    from creature_lab.robots.report import PolicyResult, write_report

    robot, folders = output_robot(results)
    _ensure_downloaded(robot, accept=False)
    path = make_film(results, progress=lambda m: console.print(f"  {m}"))
    items = [PolicyResult(read_checkup(folder), folder) for folder in folders.values()]
    write_report(results, items, film=path.name)
    console.print(f"Film: [bold]{path}[/bold]")


@robots_app.command("loop")
def loop_command(
    results: Annotated[Path, typer.Argument(help="A folder written by `robots checkup`.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Animated .webp or .gif to write."),
    ] = None,
) -> None:
    """Write the short README loop (animated WebP or GIF)."""
    _require_extra()
    from creature_lab.robots.film import make_loop, output_robot

    if output is None:
        robot, _ = output_robot(results)
        output = Path("docs/assets") / f"checkup-{robot.replace('_', '-')}.webp"
    console.print(f"Loop: [bold]{make_loop(results, output)}[/bold]")


@robots_app.command("compare")
def compare_command(
    before: Annotated[Path, typer.Argument(help="Results of the earlier policy or release.")],
    after: Annotated[Path, typer.Argument(help="Results of the new policy or release.")],
    policy: Annotated[
        str | None,
        typer.Option("--policy", help="Policy to read when a folder holds several."),
    ] = None,
    fail_on_regression: Annotated[
        bool,
        typer.Option(
            "--fail-on-regression",
            help="For CI: exit 1 if a fair comparison found a test that got worse, and 3 if the "
            "comparison is inconclusive (different inputs, or cases that could not be compared). "
            "0 is a pass; 2 is an error.",
        ),
    ] = False,
    allow_legacy: Annotated[
        bool,
        typer.Option(
            "--allow-legacy",
            help="Compare a check-up saved before the inputs were recorded as it is.",
        ),
    ] = False,
    tolerance: Annotated[
        int,
        typer.Option(
            help="How much a shove strength may get worse before it counts: a shove that leaves "
            "the robot on the floor costs 2, one it recovers from costs 1."
        ),
    ] = 0,
    alpha: Annotated[
        float | None,
        typer.Option(
            "--alpha",
            min=0.0001,
            max=0.5,
            help="Only call a change better or worse when it is beyond chance: Fisher's exact "
            "test below this p (0.05 is usual). A change within the noise counts as the same; "
            "one that rests on a single run each is inconclusive (check up with --repeats).",
        ),
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the comparison as JSON.")
    ] = None,
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown", help="Also write a table for a pull-request comment."),
    ] = None,
) -> None:
    """Did a change make the robot more or less robust? Compare two check-ups.

    Reads saved results only, so it needs no simulator. Each argument is a folder holding
    checkup.json, or a results folder with one policy folder inside (or pick with --policy).
    """
    from creature_lab.robots.compare import CompareError, compare_folders, write_json

    try:
        comparison = compare_folders(
            before,
            after,
            policy=policy,
            tolerance=tolerance,
            allow_legacy=allow_legacy,
            alpha=alpha,
        )
    except (CompareError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    # Plain "->": a Windows console or pipe in cp1252 cannot print an arrow, and crashed on it.
    table = Table(
        title=f"{comparison.robot.replace('_', ' ')}: "
        f"{comparison.before_policy} -> {comparison.after_policy}"
    )
    for column in ("Test", "Before", "After", ""):
        table.add_column(column)
    style = {
        "better": "[green]better[/green]",
        "worse": "[red]worse[/red]",
        "same": "",
        "inconclusive": "[yellow]inconclusive[/yellow]",
    }
    for change in comparison.changes:
        verdict = f"{style[change.verdict]} {change.note}".strip()
        table.add_row(change.label, change.before, change.after, verdict)
    console.print(table)
    if comparison.skipped:
        console.print(f"Not compared (only one side ran them): {', '.join(comparison.skipped)}")
    for note in comparison.notes:
        console.print(f"[dim]{note}[/dim]")
    console.print(comparison.summary())
    if json_out is not None:
        console.print(f"JSON: {write_json(comparison, json_out)}")
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(comparison.to_markdown(), encoding="utf-8")
        console.print(f"Markdown: {markdown_out}")
    if fail_on_regression and comparison.status == "regression":
        raise typer.Exit(code=1)
    if fail_on_regression and comparison.status == "inconclusive":
        raise typer.Exit(code=3)


@robots_app.command("card")
def card_command(
    results: Annotated[
        Path, typer.Argument(help="A folder holding checkup.json, or one holding policy folders.")
    ],
    policy: Annotated[
        str | None, typer.Option("--policy", help="Policy to use when the folder holds several.")
    ] = None,
    out: Annotated[Path, typer.Option("--out", help="Where to write the SVG card.")] = Path(
        "robustness-card.svg"
    ),
) -> None:
    """Write a robustness card (SVG) and a one-line claim for a README or model card."""
    from creature_lab.robots.card import markdown, write_card
    from creature_lab.robots.checkup import read_checkup
    from creature_lab.robots.compare import CompareError, find_checkup

    try:
        checkup = read_checkup(find_checkup(results, policy))
    except (CompareError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    path = write_card(checkup, out)
    console.print(f"Card: [bold]{path}[/bold]\n")
    console.print("Paste this into your README or model card:\n")
    console.print(markdown(checkup, path.name), markup=False, highlight=False)


@robots_app.command("try")
def try_command(
    robot: Annotated[str, typer.Argument(help="a robot from `creature-lab robots list`")],
    policy: Annotated[
        str | None, typer.Option("--policy", help="Policy to run (default: the robot's own).")
    ] = None,
    push: Annotated[float, typer.Option("--push", help="Sideways shove in newtons.")] = 0.0,
    side: Annotated[
        str, typer.Option("--side", help="Which way the shove pushes it: to its left or right.")
    ] = "left",
    angle: Annotated[
        float | None,
        typer.Option(
            "--angle",
            help="Shove direction in degrees instead of --side: 0 pushes it the way it walks, "
            "90 to its left, 180 backwards, 270 to its right.",
        ),
    ] = None,
    at: Annotated[float, typer.Option("--at", help="When the shove starts, in seconds.")] = 4.0,
    seconds: Annotated[float, typer.Option("--seconds", help="How long it walks.")] = 10.0,
    grip: Annotated[float, typer.Option("--grip", help="Floor grip; 1 is normal.")] = 1.0,
    payload: Annotated[float, typer.Option("--payload", help="Kilograms on the trunk.")] = 0.0,
    delay: Annotated[
        float, typer.Option("--delay", help="Milliseconds every command is late.")
    ] = 0.0,
    terrain: Annotated[
        str | None,
        typer.Option("--terrain", help="A course, e.g. terrain_stairs_4cm (wrong names list all)."),
    ] = None,
    disturb: DisturbOption = None,
    technique: TechniqueOption = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Save the run (robot_run.json + states.npz).")
    ] = None,
    maneuver: Annotated[
        str | None,
        typer.Option(
            "--maneuver",
            help="Change the command two seconds in: turn_left, turn_right, sidestep_left, "
            "sidestep_right, stop_and_go or speed_up; says how much of it the robot did.",
        ),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option(
            "--json",
            help="Also write the result as JSON (the scenario, outcome, cause and evidence), for "
            "a script or a notebook. '-' prints it instead of the table.",
        ),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Run one test and explain it: a shove, a slippery floor, your plug-ins. About a second."""
    from pydantic import ValidationError

    from creature_lab.robots.plugins import PluginError
    from creature_lab.sandbox import run_test

    key = _robot_arg(robot)
    _require_extra()
    _ensure_downloaded(key, yes)
    disturbances, techniques = _sandbox(disturb, technique)
    try:
        run, why = run_test(
            key,
            policy,
            disturbances=disturbances,
            techniques=techniques,
            save_to=out,
            push_n=push,
            push_side=side,
            push_angle_deg=angle,
            push_at_s=at,
            seconds=seconds,
            grip=grip,
            payload_kg=payload,
            delay_ms=delay,
            terrain=terrain,
            **({"maneuver": maneuver} if maneuver else {}),
        )
    except (KeyError, PluginError, ValidationError) as error:
        text = error.args[0] if isinstance(error, KeyError) and error.args else error
        console.print(f"[red]{escape(str(text))}[/red]")
        raise typer.Exit(code=2) from error
    from creature_lab.robots.tracking import measure_tracking

    if json_out is not None:
        from creature_lab import VERSION
        from creature_lab.mcp_server import _analysis

        payload = {
            "schema_id": "creature-lab.try/1",
            "creature_lab": VERSION,
            "robot": run.scenario.robot,
            "policy": run.scenario.policy,
            "scenario": run.scenario.model_dump(mode="json"),
            **_analysis(why),
            "tracking": (
                None
                if (found := measure_tracking(run, why.fall_time_s if why.fell else None)) is None
                else found.model_dump()
            ),
            "run_folder": str(out) if out is not None else None,
        }
        text = json.dumps(payload, indent=2) + "\n"
        if str(json_out) == "-":
            sys.stdout.write(text)
            return
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(text, encoding="utf-8")
    tracking = measure_tracking(run, why.fall_time_s if why.fell else None)
    color = "green" if not why.fell and (tracking is None or tracking.passed) else "red"
    lines = [f"[bold {color}]{why.verdict}[/bold {color}]"]
    if tracking is not None:
        lines.append(escape(tracking.text))
    if why.cause_text:
        lines.append(why.cause_text)
    console.print(Panel("\n".join(lines), title=f"{robot_info(key).title} · {run.scenario.policy}"))
    table = Table(show_header=False, box=None)
    for item in why.evidence:
        table.add_row(f"[bold]{item.label}[/bold]", item.value, f"[dim]{item.detail}[/dim]")
    console.print(table)
    if out is not None:
        console.print(f"Saved to [bold]{out}[/bold]")


@robots_app.command("save-test")
def save_test_command(
    run_folder: Annotated[
        Path, typer.Argument(help="A saved run: a folder holding robot_run.json.")
    ],
    rule: Annotated[
        str,
        typer.Option(
            "--rule",
            help="What counts as passing: stays_up, walks, or recovers_speed (the forward speed "
            "is back within --within seconds of the shove ending).",
        ),
    ] = "stays_up",
    within: Annotated[
        float, typer.Option("--within", help="recovers_speed: seconds allowed.")
    ] = 2.0,
    name: Annotated[str | None, typer.Option("--name", help="A name for the test.")] = None,
    note: Annotated[str, typer.Option("--note", help="A line for whoever reruns it.")] = "",
    view: Annotated[
        str | None,
        typer.Option(
            "--view",
            help="A link where anyone can watch the case (https://...), such as the case in a "
            "public demo: #/robots/ROBOT/case/POLICY/NEWTONS/compare.",
        ),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Where to write it (default: NAME.test.json).")
    ] = None,
) -> None:
    """Save a run as a regression test: the exact case, a pass rule, and what the run did.

    Rerun it on any other policy or checkpoint with `robots test`, locally or in CI.
    """
    from creature_lab.robots.recipe import RecipeError, save_test

    target = out or Path(f"{run_folder.name or 'case'}.test.json")
    try:
        test, path = save_test(
            run_folder, target, rule=rule, within_s=within, name=name, note=note, view=view
        )
    except (RecipeError, FileNotFoundError, KeyError, ValueError) as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    reference = test.reference
    console.print(f"Saved [bold]{path}[/bold]")
    console.print(f"  {test.name}")
    console.print(f"  Rule: the robot {test.rule.text()}.")
    if reference is not None:
        verdict = "passes" if reference.passed else "fails"
        console.print(f"  Made from [bold]{reference.policy}[/bold], which {verdict} it.")
    console.print(
        f"Rerun it on another policy: creature-lab robots test {path} --policy NAME "
        "(add your own file with `robots checkpoint add`)"
    )


@robots_app.command("test")
def run_test_command(
    recipe: Annotated[Path, typer.Argument(help="A test saved with `robots save-test`.")],
    policy: Annotated[
        str | None,
        typer.Option(
            "--policy", help="The policy or checkpoint to test (default: the one it was made from)."
        ),
    ] = None,
    against: Annotated[
        str | None,
        typer.Option(
            "--against",
            help="A policy to compare with: it is run too, and a regression is it passing "
            "where --policy does not.",
        ),
    ] = None,
    rerun_reference: Annotated[
        bool,
        typer.Option(
            "--rerun-reference",
            help="Run the policy the test was made from again to check it still does the same.",
        ),
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Save the runs, result.json and summary.md here.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the result as JSON.")
    ] = None,
    markdown_out: Annotated[
        Path | None, typer.Option("--markdown", help="Also write a block for a pull request.")
    ] = None,
    badge: Annotated[
        Path | None, typer.Option("--badge", help="Also write a README badge (SVG).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Rerun a saved regression test on a policy. Exit: 0 pass, 1 fail or regression, 3
    inconclusive (the robot or the inputs differ), 2 could not run."""
    from creature_lab.robots.plugins import PluginError
    from creature_lab.robots.recipe import RecipeError, read_test, run_test, write_result

    try:
        test = read_test(recipe)
        _require_extra()
        _ensure_downloaded(test.robot, yes)
        chosen = policy or (test.reference.policy if test.reference else None)
        chosen = chosen or robot_info(test.robot).default_policy
        result = run_test(
            test, chosen, against=against, rerun_reference=rerun_reference, out_dir=out
        )
    except (RecipeError, KeyError, FileNotFoundError, PluginError) as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    colour = {0: "green", 1: "red", 3: "yellow"}[result.exit_code]
    console.print(Panel(result.summary(), border_style=colour, title="regression test"))
    if out is not None:
        console.print(f"Result: {write_result(result, out)}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(result.to_markdown(), encoding="utf-8")
    if badge is not None:
        from creature_lab.robots.recipe import badge_svg

        badge.parent.mkdir(parents=True, exist_ok=True)
        badge.write_text(badge_svg(result), encoding="utf-8")
    raise typer.Exit(code=result.exit_code)


@robots_app.command("sample")
def sample_command(
    out: Annotated[
        Path, typer.Option("--out", help="Where to write the test and the runs.")
    ] = Path("outputs") / "sample",
    forget: Annotated[
        bool,
        typer.Option(
            "--forget", help="Undo the sample: remove the Sample biped and its checkpoint."
        ),
    ] = False,
) -> None:
    """The whole workflow on a sample robot that ships with Creature Lab: shove it, save the run
    as a test, rerun the test on a second checkpoint. No download, about ten seconds."""
    from creature_lab.robots.sample import forget_sample, run_sample

    if forget:
        gone = forget_sample()
        console.print("Removed " + ", ".join(gone) + "." if gone else "Nothing to remove.")
        return
    _require_extra()
    result = run_sample(out, progress=lambda m: console.print(f"  {m}"))
    colour = "red" if result.status in ("regression", "fail", "still_failing") else "green"
    console.print(Panel(result.summary, border_style=colour, title="the sample test"))
    nl = chr(10)
    console.print(
        nl.join(
            [
                f"Done in {result.seconds:.1f} s. Everything is in [bold]{result.folder}[/bold]:",
                f"  {result.test_file.name}: the saved test (rerun it: creature-lab robots test "
                f"{result.test_file} --policy leaning)",
                "  Do the same in the app (Sample biped is in your robot list): creature-lab app",
                "Simulation of a stand-still sample robot, not walking and not hardware.",
            ]
        )
    )


@robots_app.command("doctor")
def doctor_command(
    robot: Annotated[str, typer.Argument(help="a robot pack (robots list) with a walking policy")],
    policy: Annotated[
        str | None, typer.Option("--policy", help="The policy to examine (default: the robot's).")
    ] = None,
    seconds: Annotated[float, typer.Option("--seconds", help="How long each trial walks.")] = 5.0,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the diagnosis as JSON.")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Why does my policy not walk? Walk it, and if it falls or stalls, walk it again with one
    suspected mistake corrected at a time (joint order, gravity, action scale, gains...). Suggests
    the one change that makes it walk; never edits your files. Exit 0 if it walks or a single fix
    was found, 1 if not."""
    from creature_lab.robots.doctor import diagnose
    from creature_lab.robots.pack import pack_for

    key = _robot_arg(robot)
    info = robot_info(key)
    chosen = policy or info.default_policy
    _require_extra()
    if not info.pack:
        console.print(
            f"[red]error:[/red] {info.title} is not a robot pack: the doctor checks packs"
        )
        raise typer.Exit(code=2)
    if chosen not in {p.key for p in info.policies}:
        names = ", ".join(p.key for p in info.policies)
        console.print(
            f"[red]error:[/red] {info.title} has no policy {chosen!r}: choose from {names}"
        )
        raise typer.Exit(code=2)
    if not info.policy(chosen).walks:
        console.print(
            f"[red]error:[/red] {chosen} only holds a pose; the doctor checks walking policies"
        )
        raise typer.Exit(code=2)
    _ensure_downloaded(key, yes)
    diagnosis = diagnose(
        pack_for(key), chosen, seconds=seconds, progress=lambda m: console.print(f"  {m}")
    )
    colour = {"walks": "green", "fix_found": "yellow", "no_single_fix": "red"}[diagnosis.status]
    console.print(Panel(diagnosis.summary(), border_style=colour, title="policy doctor"))
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(diagnosis.to_dict(), indent=2) + "\n", encoding="utf-8")
    raise typer.Exit(code=0 if diagnosis.status != "no_single_fix" else 1)


@robots_app.command("watch")
def watch_command(
    run_folder: Annotated[
        Path,
        typer.Argument(
            help="A training run's folder: exported policies (.onnx) or rsl_rl checkpoints "
            "(model_1500.pt) appear in it."
        ),
    ],
    robot: Annotated[str, typer.Option("--robot", help="The robot pack the policy is for.")],
    against: Annotated[
        str,
        typer.Option(
            "--against", help="The baseline: a policy of the robot the checkpoints must match."
        ),
    ],
    tests: Annotated[
        Path | None,
        typer.Option("--tests", help="A folder of saved regression tests (*.test.json) to add."),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Where the history and report go.")
    ] = None,
    once: Annotated[
        bool,
        typer.Option(
            "--once/--follow",
            help="Test the checkpoints that exist and stop, or keep watching until Ctrl+C.",
        ),
    ] = False,
    interval: Annotated[
        float, typer.Option("--interval", help="Seconds between looks at the folder.")
    ] = 30.0,
    tensorboard: Annotated[
        Path | None,
        typer.Option(
            "--tensorboard",
            help="Also write each checkpoint's pass rate and cases as TensorBoard scalars to this "
            "folder (point TensorBoard at it beside the training run's logs).",
        ),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Accept the license notice.")] = False,
) -> None:
    """Test every checkpoint a training run exports, and say which to keep.

    Each new export (.onnx, or model_N.pt where none is exported) is added to the robot and run
    through a short suite on the CPU (a nominal walk, side shoves across the stride, a weakened
    motor, a slippery floor, and your saved tests).
    history.json, report.md and history.svg show each case across checkpoints and where one first
    got worse. It only reads the run folder. Exit 0, or 1 if no checkpoint passes everything the
    baseline passes."""
    from creature_lab.robots.recipe import RecipeError
    from creature_lab.robots.watch import analyse, recommendation_text
    from creature_lab.robots.watch import watch as follow_run

    key = _robot_arg(robot)
    _require_extra()
    _ensure_downloaded(key, yes)
    if not run_folder.is_dir():
        console.print(f"[red]error:[/red] {run_folder} is not a folder")
        raise typer.Exit(code=2)
    target = out or Path("outputs") / "watch" / (run_folder.resolve().name or "run")
    try:
        history = follow_run(
            run_folder,
            key,
            target,
            against=against,
            tests=tests,
            once=once,
            interval_s=interval,
            progress=lambda m: console.print(f"  {m}"),
            tensorboard=tensorboard,
        )
    except KeyboardInterrupt:
        from creature_lab.robots.watch import read_history

        history = read_history(target)
        console.print("Stopped.")
    except (RecipeError, KeyError) as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    console.print(Panel(recommendation_text(history), title="which checkpoint to keep"))
    console.print(f"Report: [bold]{target / 'report.md'}[/bold]  Chart: {target / 'history.svg'}")
    raise typer.Exit(code=0 if analyse(history)["recommended"] else 1)


checkpoint_app = typer.Typer(
    help="Checkpoints: policy files of your own, added to a robot so tests can run them."
)
robots_app.add_typer(checkpoint_app, name="checkpoint")


@checkpoint_app.command("add")
def checkpoint_add(
    robot: Annotated[str, typer.Argument(help="a robot (robots list) whose policy is a file")],
    file: Annotated[
        Path,
        typer.Argument(
            help="Your policy: .onnx, .pt (a TorchScript export, or an rsl_rl checkpoint such as "
            "model_1500.pt) or .npz."
        ),
    ],
    key: Annotated[
        str | None, typer.Option("--key", help="Its name (default: the file's).")
    ] = None,
    title: Annotated[str | None, typer.Option("--title", help="A title for lists.")] = None,
    like: Annotated[
        str | None,
        typer.Option(
            "--like", help="A policy of the robot whose own observation list this one uses."
        ),
    ] = None,
    replace: Annotated[bool, typer.Option("--replace", help="Replace one of that name.")] = False,
) -> None:
    """Add a policy file to a robot. Nothing is copied; the file's hash is recorded."""
    from creature_lab.robots.checkpoints import CheckpointError, add_checkpoint

    try:
        entry = add_checkpoint(
            _robot_arg(robot), file, key=key, title=title, like=like, replace=replace
        )
    except (CheckpointError, KeyError) as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    source = f", {entry['source']}" if entry.get("source") else ""
    console.print(f"Added policy [bold]{entry['key']}[/bold] ({entry['sha256'][:12]}...{source})")
    for note in entry.get("notes", []):
        console.print(f"[yellow]note:[/yellow] {escape(note)}")
    console.print(f"Run a test on it: creature-lab robots test TEST.json --policy {entry['key']}")


@checkpoint_app.command("list")
def checkpoint_list(
    robot: Annotated[str | None, typer.Argument(help="Only this robot's.")] = None,
) -> None:
    """The checkpoints you added."""
    from creature_lab.robots.checkpoints import _read

    found = {k: v for k, v in _read().items() if robot is None or k == _robot_arg(robot)}
    if not found:
        console.print(
            "No checkpoints added. Add one: creature-lab robots checkpoint add ROBOT FILE"
        )
        return
    from creature_lab.robots.checkpoints import health

    table = Table("Robot", "Name", "File", "Hash", "State")
    for key, entries in sorted(found.items()):
        for name, entry in sorted(entries.items()):
            state, words = health(entry)
            table.add_row(key, name, entry["file"], entry["sha256"][:12], state if words else "ok")
            if words:
                console.print(f"[yellow]{name}: {words}. Add it again with --replace.[/yellow]")
    console.print(table)


@checkpoint_app.command("remove")
def checkpoint_remove(
    robot: Annotated[str, typer.Argument(help="The robot.")],
    key: Annotated[str, typer.Argument(help="The name it was added under.")],
) -> None:
    """Forget a checkpoint. The file is left where it is."""
    from creature_lab.robots.checkpoints import CheckpointError, remove_checkpoint

    try:
        remove_checkpoint(_robot_arg(robot), key)
    except (CheckpointError, KeyError) as error:
        console.print(f"[red]error:[/red] {error}")
        raise typer.Exit(code=2) from error
    console.print(f"Removed {key}. The file is untouched.")


plugins_app = typer.Typer(
    help="Sandbox plug-ins: your own disturbances, techniques and fall rules (docs/SANDBOX.md)."
)
robots_app.add_typer(plugins_app, name="plugins")


@plugins_app.command("list")
def plugins_list() -> None:
    """Every loaded plug-in, its settings and where it comes from."""
    from creature_lab.robots.plugins import load_plugins, plugin_folders, plugins

    failed = load_plugins(force=True)
    table = Table(title="Sandbox plug-ins")
    for column in ("Kind", "Name", "What it does", "Settings", "From"):
        table.add_column(column)
    for plugin in plugins():
        settings = ", ".join(f"{key}={value}" for key, value in plugin.params.items())
        table.add_row(
            plugin.kind.replace("_", " "),
            plugin.name,
            plugin.summary or plugin.label,
            settings,
            plugin.source,
        )
    console.print(table)
    folders = plugin_folders()
    console.print(
        "Folders: "
        + (", ".join(str(f) for f in folders) if folders else "none added yet")
        + "  (add one: creature-lab robots plugins add FOLDER)"
    )
    for file, why in failed.items():
        console.print(f"[yellow]Skipped {file}:[/yellow] {why}")


@plugins_app.command("add")
def plugins_add(
    folder: Annotated[Path, typer.Argument(help="A folder of plug-in .py files you trust.")],
) -> None:
    """Load a folder's plug-ins now and every time. Plug-ins are code: add folders you trust."""
    from creature_lab.robots.plugins import PluginError, add_folder, plugins

    try:
        added = add_folder(folder)
    except PluginError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=2) from error
    mine = [p for p in plugins() if p.source.startswith(str(added))]
    names = ", ".join(f"{p.name} ({p.kind.replace('_', ' ')})" for p in mine) or "no plug-ins yet"
    console.print(f"Added {added}: {names}")


@plugins_app.command("remove")
def plugins_remove(folder: Annotated[Path, typer.Argument(help="A folder added before.")]) -> None:
    """Stop loading a folder's plug-ins (its files are left alone)."""
    from creature_lab.robots.plugins import remove_folder

    try:
        removed = remove_folder(folder)
    except KeyError as error:
        console.print(f"[red]{folder} was not added[/red]")
        raise typer.Exit(code=1) from error
    console.print(f"Removed {removed}")


@plugins_app.command("new")
def plugins_new(
    file: Annotated[
        Path, typer.Argument(help="Where to write the starter file, e.g. mine/my_plugins.py")
    ],
) -> None:
    """Write a starter plug-in file with one disturbance, one technique and one fall rule."""
    from creature_lab.robots.plugins import template

    if file.suffix != ".py":
        file = file.with_suffix(".py")
    if file.exists():
        console.print(f"[red]{file} already exists[/red]")
        raise typer.Exit(code=1)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(template(), encoding="utf-8")
    console.print(f"Wrote {file}. Next: creature-lab robots plugins add {file.parent}")
