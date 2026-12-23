"""Sandbox plug-ins: your own disturbances, techniques and fall rules, inside every test.

Three kinds, each a decorated function (or class) in an ordinary Python file:

- ``@disturbance`` acts on the simulated world at every 50 Hz control step, before physics: push
  any body, change gravity or friction, shake the floor. A class may also ``setup(world)`` once.
- ``@technique`` wraps the policy: it sees each observation, calls the policy (at most once),
  and returns the action the motors get. Filter it, add sensor noise, clamp it, blend a reflex.
- ``@fall_rule`` reads a recorded run afterwards and adds evidence to the explanation. It may
  explain a fall the built-in rules call unclear.

Plug-ins are code. Creature Lab loads them from its own examples, from folders a person added
(``creature-lab robots plugins add``), from the ``CREATURE_LAB_PLUGINS`` folders, and from
installed packages with a ``creature_lab.plugins`` entry point. The browser app and the MCP
server use what is loaded; they can never add a folder. See ``docs/SANDBOX.md``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.catalog import CONTROL_HZ
from creature_lab.robots.types import PluginUse, PluginValue, Scenario

if TYPE_CHECKING:
    from creature_lab.robots.analysis import RunAnalysis
    from creature_lab.robots.rollout import MujocoRobot
    from creature_lab.robots.types import RobotRun

Kind = Literal["disturbance", "technique", "fall_rule"]
KINDS: tuple[Kind, ...] = ("disturbance", "technique", "fall_rule")
#: Environment variable with extra plug-in folders, separated like PATH.
ENV_FOLDERS = "CREATURE_LAB_PLUGINS"
#: Entry-point group an installed package uses to ship plug-ins.
ENTRY_POINT_GROUP = "creature_lab.plugins"
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
EXAMPLES = "Creature Lab example"
SESSION = "this session"


class PluginError(ValueError):
    """A plug-in is missing, misdeclared, given bad settings, or misbehaved during a run."""


@dataclass(frozen=True)
class Plugin:
    kind: Kind
    name: str
    #: The "what if" button: "On the Moon".
    label: str
    #: The same inside a sentence: "on the Moon".
    short: str
    #: One line from the docstring.
    summary: str
    #: Every setting with its default; the default's type is the setting's type.
    params: dict[str, PluginValue]
    target: Any
    #: Where it came from: ``Creature Lab example``, a file path, ``package:<name>`` or
    #: ``this session`` (defined in a notebook or a script).
    source: str
    source_sha256: str | None = None
    #: Offered as a one-click "what if" in the browser app.
    menu: bool = True

    def card(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "label": self.label,
            "summary": self.summary,
            "params": dict(self.params),
            "source": self.source,
        }


_registry: dict[tuple[Kind, str], Plugin] = {}
_problems: dict[str, str] = {}
_loading_source: list[tuple[str, str | None]] = []


# ---- declaring ---------------------------------------------------------------------------------


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _summary(target: Any) -> str:
    doc = inspect.getdoc(target) or ""
    return doc.strip().splitlines()[0].strip() if doc.strip() else ""


def _register(
    kind: Kind,
    target: Any,
    *,
    name: str | None,
    label: str | None,
    short: str | None,
    params: dict[str, PluginValue] | None,
    menu: bool,
) -> Any:
    key = name or _snake(getattr(target, "__name__", ""))
    if not _NAME.match(key):
        raise PluginError(
            f"plug-in name {key!r}: use lowercase letters, digits and underscores, starting "
            "with a letter (at most 48)"
        )
    for setting, default in (params or {}).items():
        if not _NAME.match(setting):
            raise PluginError(f"{key}: setting {setting!r} needs a lowercase snake_case name")
        if not isinstance(default, bool | int | float | str):
            raise PluginError(f"{key}: setting {setting!r} must default to a number, text or bool")
    if kind == "fall_rule" and inspect.isclass(target):
        raise PluginError(f"{key}: a fall rule is a function (run, analysis) -> Finding | None")
    words = label or key.replace("_", " ").capitalize()
    if short is None:
        short = words[0].lower() + words[1:]
        if kind == "technique":
            short = f"with {short}"
    source, sha = _loading_source[-1] if _loading_source else (SESSION, None)
    plugin = Plugin(
        kind=kind,
        name=key,
        label=words,
        short=short,
        summary=_summary(target),
        params=dict(params or {}),
        target=target,
        source=source,
        source_sha256=sha,
        menu=menu and kind != "fall_rule",
    )
    known = _registry.get((kind, key))
    if known is not None and known.source != source:
        raise PluginError(f"{kind} {key!r} already comes from {known.source}; rename one of them")
    _registry[(kind, key)] = plugin
    return target


def _decorator(kind: Kind):
    def declare(
        target: Any = None,
        *,
        name: str | None = None,
        label: str | None = None,
        short: str | None = None,
        params: dict[str, PluginValue] | None = None,
        menu: bool = True,
    ):
        def wrap(inner: Any) -> Any:
            return _register(
                kind, inner, name=name, label=label, short=short, params=params, menu=menu
            )

        return wrap(target) if target is not None else wrap

    declare.__name__ = kind
    declare.__doc__ = f"Register a {kind.replace('_', ' ')} plug-in (see docs/SANDBOX.md)."
    return declare


disturbance = _decorator("disturbance")
technique = _decorator("technique")
fall_rule = _decorator("fall_rule")


@dataclass
class Finding:
    """What a fall rule found: one plain sentence, the numbers behind it, and whether it explains
    the fall (used only when the built-in rules could not)."""

    sentence: str
    evidence: list[tuple[str, str, str]] = field(default_factory=list)
    explains_fall: bool = False


# ---- loading -----------------------------------------------------------------------------------


def registry_path() -> Path:
    from creature_lab.robots.fetch import cache_root

    return cache_root() / "plugins.json"


def added_folders() -> list[Path]:
    """Folders added with ``creature-lab robots plugins add``, in the order they were added."""
    try:
        data = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [Path(item) for item in data.get("folders", []) if isinstance(item, str)]


def _env_folders() -> list[Path]:
    raw = os.environ.get(ENV_FOLDERS, "")
    return [Path(part) for part in raw.split(os.pathsep) if part.strip()]


def plugin_folders() -> list[Path]:
    seen, folders = set(), []
    for folder in [*added_folders(), *_env_folders()]:
        resolved = folder.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            folders.append(resolved)
    return folders


def add_folder(folder: Path) -> Path:
    """Remember a folder of plug-in files. Loads it first so a broken file is caught now."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise PluginError(f"{folder} is not a folder")
    folders = [path for path in added_folders() if path.resolve() != folder]
    problems = _load_folder(folder)
    if problems:
        raise PluginError("; ".join(f"{file}: {text}" for file, text in problems.items()))
    registry_path().parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        registry_path(),
        json.dumps({"folders": [str(path) for path in [*folders, folder]]}, indent=2) + "\n",
    )
    return folder


def remove_folder(folder: Path) -> Path:
    folder = Path(folder).expanduser().resolve()
    folders = added_folders()
    keep = [path for path in folders if path.resolve() != folder]
    if len(keep) == len(folders):
        raise KeyError(str(folder))
    atomic_write_text(
        registry_path(), json.dumps({"folders": [str(p) for p in keep]}, indent=2) + "\n"
    )
    for key in [key for key, plugin in _registry.items() if _in_folder(plugin.source, folder)]:
        del _registry[key]
    return folder


def _in_folder(source: str, folder: Path) -> bool:
    try:
        return Path(source).resolve().parent == folder
    except (OSError, ValueError):
        return False


@contextmanager
def _from_source(source: str, sha: str | None):
    _loading_source.append((source, sha))
    try:
        yield
    finally:
        _loading_source.pop()


def _load_file(file: Path) -> None:
    data = file.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    module_name = f"creature_lab_plugin_{hashlib.sha256(str(file).encode()).hexdigest()[:12]}"
    for key in [k for k, plugin in _registry.items() if plugin.source == str(file)]:
        del _registry[key]  # a file loaded again replaces what it declared before
    # Compiled from the bytes just hashed, never from __pycache__: an edit that keeps the file's
    # size within the same second ("0.5" -> "0.7") still runs, and the recorded hash is exactly
    # the code that ran. Nothing is written into the person's folder.
    code = compile(data, str(file), "exec", dont_inherit=True)
    module = types.ModuleType(module_name)
    module.__file__ = str(file)
    sys.modules[module_name] = module
    with _from_source(str(file), sha):
        exec(code, module.__dict__)


def _load_folder(folder: Path) -> dict[str, str]:
    problems: dict[str, str] = {}
    for file in sorted(folder.glob("*.py")):
        if file.name.startswith("_"):
            continue
        try:
            _load_file(file)
        except Exception as error:  # a broken plug-in file must not take the others down
            problems[str(file)] = f"{type(error).__name__}: {error}"
    return problems


_signature: tuple | None = None


def _folder_signature() -> tuple:
    stamps = []
    for folder in plugin_folders():
        for file in sorted(folder.glob("*.py")) if folder.is_dir() else []:
            try:
                stamps.append((str(file), file.stat().st_mtime_ns))
            except OSError:
                continue
    return tuple(stamps)


def load_plugins(*, force: bool = False) -> dict[str, str]:
    """Load the examples, every plug-in folder and installed plug-in packages.

    Cheap to call again: files are only re-read when a folder's files changed, so an edited
    plug-in is picked up by the next run. Returns the files that failed, with why.
    """
    global _signature
    _ensure_examples()
    signature = _folder_signature()
    if not force and signature == _signature:
        return dict(_problems)
    folders = plugin_folders()
    for key in [
        key
        for key, plugin in _registry.items()
        if plugin.source not in (EXAMPLES, SESSION) and not plugin.source.startswith("package:")
    ]:
        del _registry[key]
    _problems.clear()
    for folder in folders:
        if folder.is_dir():
            _problems.update(_load_folder(folder))
        else:
            _problems[str(folder)] = "folder not found"
    if _signature is None or force:
        _load_entry_points()
    _signature = signature
    return dict(_problems)


def _ensure_examples() -> None:
    """Register the shipped examples (again, if something cleared the registry)."""
    import importlib

    import creature_lab.robots.plugin_examples as examples

    if not any(plugin.source == EXAMPLES for plugin in _registry.values()):
        importlib.reload(examples)


def snapshot() -> tuple:
    """The registry's state, for ``restore`` (tests use this to keep plug-ins from leaking)."""
    return dict(_registry), dict(_problems), _signature


def restore(state: tuple) -> None:
    global _signature
    registry, failed, signature = state
    _registry.clear()
    _registry.update(registry)
    _problems.clear()
    _problems.update(failed)
    _signature = signature


def _load_entry_points() -> None:
    from importlib.metadata import entry_points

    for entry in entry_points(group=ENTRY_POINT_GROUP):
        package = entry.dist.name if entry.dist is not None else entry.name
        try:
            with _from_source(f"package:{package}", None):
                entry.load()
        except Exception as error:
            _problems[f"package:{package}"] = f"{type(error).__name__}: {error}"


def loaded() -> bool:
    """Have the plug-in folders been read in this process?"""
    return _signature is not None


def has_session_plugins() -> bool:
    """Is any plug-in declared in this session (a notebook, a script), so in no file?"""
    return any(plugin.source == SESSION for plugin in _registry.values())


def problems() -> dict[str, str]:
    return dict(_problems)


def plugins(kind: Kind | None = None) -> list[Plugin]:
    """Every loaded plug-in (examples first, then by name)."""
    found = [p for p in _registry.values() if kind is None or p.kind == kind]
    return sorted(found, key=lambda p: (KINDS.index(p.kind), p.source != EXAMPLES, p.name))


def get(kind: Kind, name: str) -> Plugin:
    try:
        return _registry[(kind, name)]
    except KeyError:
        known = ", ".join(p.name for p in plugins(kind)) or "none loaded"
        raise PluginError(
            f"no {kind.replace('_', ' ')} called {name!r} (loaded: {known}). Add its folder with "
            "`creature-lab robots plugins add`."
        ) from None


# ---- settings ----------------------------------------------------------------------------------


def _coerce(plugin: Plugin, setting: str, value: Any) -> PluginValue:
    default = plugin.params[setting]
    where = f"{plugin.name}: {setting}"
    if isinstance(default, bool):
        if isinstance(value, str) and value.lower() in ("true", "false", "yes", "no", "1", "0"):
            return value.lower() in ("true", "yes", "1")
        if isinstance(value, bool):
            return value
        raise PluginError(f"{where} is true or false, not {value!r}")
    if isinstance(default, int | float):
        try:
            number = float(value) if not isinstance(value, bool) else None
        except (TypeError, ValueError):
            number = None
        if number is None or not np.isfinite(number):
            raise PluginError(f"{where} is a number, not {value!r}")
        if isinstance(default, int) and number.is_integer():
            return int(number)
        return number
    return str(value)


def resolve(kind: Kind, name: str, given: dict[str, Any] | None = None) -> PluginUse:
    """A ``PluginUse`` with every setting filled in (defaults for the ones not given)."""
    plugin = get(kind, name)
    given = dict(given or {})
    unknown = sorted(set(given) - set(plugin.params))
    if unknown:
        choices = ", ".join(plugin.params) or "none"
        raise PluginError(f"{name} has no setting {', '.join(unknown)} (settings: {choices})")
    params = {
        key: _coerce(plugin, key, given.get(key, default)) for key, default in plugin.params.items()
    }
    return PluginUse(name=name, params=params)


def parse_spec(kind: Kind, text: str) -> PluginUse:
    """``gust`` or ``gust:force_n=80,start_s=3`` (the CLI's ``--disturb`` / ``--technique``)."""
    name, _, rest = text.strip().partition(":")
    given: dict[str, str] = {}
    for part in filter(None, (item.strip() for item in rest.split(","))):
        key, sep, value = part.partition("=")
        if not sep:
            raise PluginError(f"{text!r}: write settings as name=value, separated by commas")
        given[key.strip()] = value.strip()
    return resolve(kind, name.strip(), given)


# ---- running -----------------------------------------------------------------------------------


class World:
    """What a disturbance can touch during a run.

    ``model`` and ``data`` are MuJoCo's own (change anything; you own the consequences).
    ``push`` adds a force for this control step only. ``rng`` is seeded from the scenario, so a
    run with random kicks is the same every time.
    """

    def __init__(self, robot: MujocoRobot, rng: np.random.Generator) -> None:
        self.model = robot.model
        self.data = robot.data
        self.robot = robot.scenario.robot
        self.scenario = robot.scenario
        self.trunk = robot.trunk
        self.joint_names = list(robot.joint_names)
        self.rng = rng
        self.mass_kg = float(np.sum(robot.model.body_mass))
        self.time_s = 0.0
        self._pushed: set[int] = set()

    def body(self, name: str) -> int:
        import mujoco

        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if index < 0:
            raise PluginError(f"{self.robot} has no body called {name!r}")
        return int(index)

    def push(
        self,
        force: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        body: str | int | None = None,
        torque: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Add a force (N, world x forward / y left / z up) and torque on a body (default: trunk)
        for this control step."""
        index = self.trunk if body is None else (self.body(body) if isinstance(body, str) else body)
        self.data.xfrc_applied[index, :3] += np.asarray(force, dtype=float)
        self.data.xfrc_applied[index, 3:] += np.asarray(torque, dtype=float)
        self._pushed.add(int(index))

    def _clear(self) -> None:
        for index in self._pushed:
            self.data.xfrc_applied[index] = 0.0
        self._pushed.clear()


@dataclass
class TechniqueContext:
    """What a technique knows besides the observation."""

    robot: str
    joint_names: list[str]
    rng: np.random.Generator
    time_s: float = 0.0


class _CountingPolicy:
    """The policy as a technique sees it: ``act`` may be called once per control step."""

    def __init__(self, inner: Any, plugin: str) -> None:
        self._inner = inner
        self._plugin = plugin
        self.calls = 0
        self.shape: tuple[int, ...] | None = None

    def act(self, observation: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.calls > 1:
            raise PluginError(
                f"technique {self._plugin} called the policy twice in one step; a recurrent "
                "policy would advance twice. Call it once and reuse the action."
            )
        action = self._inner.act(observation)
        self.shape = np.shape(action)
        return action

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class WrappedPolicy:
    """A policy with one technique around it. Anything else is passed through to the policy."""

    def __init__(self, inner: Any, plugin: Plugin, use: PluginUse, ctx: TechniqueContext):
        self._inner = inner
        self._plugin = plugin
        self._params = dict(use.params)
        self._ctx = ctx
        self._step = 0
        self._shape: tuple[int, ...] | None = None
        self._object = plugin.target(**self._params) if inspect.isclass(plugin.target) else None

    def reset(self) -> None:
        self._inner.reset()
        self._step = 0
        if self._object is not None and hasattr(self._object, "reset"):
            self._object.reset()

    def act(self, observation: np.ndarray) -> np.ndarray:
        self._ctx.time_s = self._step / CONTROL_HZ
        self._step += 1
        policy = _CountingPolicy(self._inner, self._plugin.name)
        if self._object is not None:
            action = self._object.act(observation, policy, self._ctx)
        else:
            action = self._plugin.target(observation, policy, self._ctx, **self._params)
        action = np.asarray(action)
        expected = policy.shape or self._shape
        if action.ndim != 1 or (expected is not None and action.shape != expected):
            raise PluginError(
                f"technique {self._plugin.name} returned an action of shape {action.shape}"
                + (f"; the policy's is {expected}" if expected is not None else "")
            )
        self._shape = action.shape
        return action

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _Disturbance:
    def __init__(self, plugin: Plugin, use: PluginUse) -> None:
        self.plugin = plugin
        self.params = dict(use.params)
        self.object = plugin.target(**self.params) if inspect.isclass(plugin.target) else None

    def setup(self, world: World) -> None:
        if self.object is not None and hasattr(self.object, "setup"):
            self.object.setup(world)

    def step(self, world: World, time_s: float) -> None:
        if self.object is None:
            self.plugin.target(world, time_s, **self.params)
        elif hasattr(self.object, "step"):
            self.object.step(world, time_s)


def _seed(scenario: Scenario, index: int) -> np.random.Generator:
    if scenario.seed is not None:  # set from the case, so every policy meets the same disturbance
        return np.random.default_rng([scenario.seed, index])
    digest = scenario.digest().rpartition(":")[2]  # "sha256:6a8f..." -> "6a8f..."
    return np.random.default_rng([int(digest[:15], 16), index])


@dataclass
class Sandbox:
    """The plug-ins of one run, set up on its robot."""

    world: World | None = None
    disturbances: list[_Disturbance] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)

    def before_physics(self, time_s: float) -> None:
        if self.world is None:
            return
        self.world.time_s = time_s
        for item in self.disturbances:
            item.step(self.world, time_s)

    def after_physics(self) -> None:
        if self.world is not None:
            self.world._clear()


def _record(plugin: Plugin, use: PluginUse) -> dict:
    return {
        "kind": plugin.kind,
        "name": plugin.name,
        "params": dict(use.params),
        "source": plugin.source,
        "sha256": plugin.source_sha256,
    }


def start(robot: MujocoRobot) -> Sandbox:
    """Wrap the robot's policy in the scenario's techniques and set up its disturbances."""
    scenario = robot.scenario
    sandbox = Sandbox()
    if not scenario.disturbances and not scenario.techniques:
        return sandbox
    for index, use in enumerate(scenario.techniques):
        plugin = get("technique", use.name)
        use = resolve("technique", use.name, use.params)
        ctx = TechniqueContext(scenario.robot, list(robot.joint_names), _seed(scenario, index))
        robot.policy = WrappedPolicy(robot.policy, plugin, use, ctx)
        sandbox.records.append(_record(plugin, use))
    if scenario.disturbances:
        sandbox.world = World(robot, _seed(scenario, 1000))
        for use in scenario.disturbances:
            plugin = get("disturbance", use.name)
            use = resolve("disturbance", use.name, use.params)
            item = _Disturbance(plugin, use)
            item.setup(sandbox.world)
            sandbox.disturbances.append(item)
            sandbox.records.append(_record(plugin, use))
    return sandbox


def apply_fall_rules(run: RobotRun, analysis: RunAnalysis) -> RunAnalysis:
    """Add every loaded fall rule's findings to an analysis (never changes whether it fell)."""
    rules = plugins("fall_rule")
    if not rules:
        return analysis
    from creature_lab.robots.analysis import Evidence

    evidence = list(analysis.evidence)
    cause, cause_text = analysis.cause, analysis.cause_text
    for rule in rules:
        try:
            found = rule.target(run, analysis)
        except Exception as error:
            evidence.append(
                Evidence(label=f"Fall rule {rule.name}", value="failed", detail=str(error)[:200])
            )
            continue
        if found is None:
            continue
        if not isinstance(found, Finding):
            evidence.append(
                Evidence(
                    label=f"Fall rule {rule.name}",
                    value="failed",
                    detail="returned something other than a Finding or None",
                )
            )
            continue
        for label, value, detail in found.evidence:
            evidence.append(Evidence(label=str(label), value=str(value), detail=str(detail)))
        if found.explains_fall and analysis.fell and cause == "unclear":
            cause, cause_text = "custom", found.sentence
        elif found.sentence and not found.evidence:
            evidence.append(Evidence(label=rule.label, value="", detail=found.sentence))
    return analysis.model_copy(
        update={"evidence": evidence, "cause": cause, "cause_text": cause_text}
    )


def template() -> str:
    """A starter plug-in file with one of each kind, for ``plugins new``."""
    return _TEMPLATE


_TEMPLATE = '''\
"""My Creature Lab plug-ins: edit, save, and the next run uses them (docs/SANDBOX.md)."""

import numpy as np

from creature_lab.sandbox import Finding, disturbance, fall_rule, technique


@disturbance(label="A tailwind", short="in a tailwind", params={"force_n": 40.0, "start_s": 3.0})
def tailwind(world, t, force_n, start_s):
    """A steady push from behind, from start_s on."""
    if t >= start_s:
        world.push((force_n, 0.0, 0.0))


@technique(label="Gentler motors", params={"scale": 0.8})
def gentler_motors(observation, policy, ctx, scale):
    """Scale every action down: smaller, softer steps."""
    return policy.act(observation) * scale


@fall_rule
def fell_backwards(run, analysis):
    """Notes a fall that went backwards, against the walking direction."""
    if not analysis.fell or analysis.fall_time_s is None:
        return None
    at = int(analysis.fall_time_s * 50) - 1
    if run.trunk_pos[at, 0] < run.trunk_pos[max(at - 25, 0), 0] - 0.05:
        return Finding(
            "It went over backwards.",
            evidence=[("Fell", "backwards", "the trunk moved back in the half second before")],
        )
    return None
'''
