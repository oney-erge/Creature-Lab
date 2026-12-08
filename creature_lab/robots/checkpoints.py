"""Checkpoints you bring: a policy file added to a robot, so a saved test can run it.

A robot pack names the policies it ships with. A new training checkpoint is a file somewhere on
your disk; ``add_checkpoint`` remembers it under a name (beside the download cache, nothing is
copied) and every command and the app then list it as one of the robot's policies. A bundled
robot's own files are never edited. The file's hash is recorded, so a run says which checkpoint
it was.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.fetch import cache_root

_KEY = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


class CheckpointError(ValueError):
    """The file or the name cannot be added; the message says what to change."""


def registry_path() -> Path:
    return cache_root() / "checkpoints.json"


def stamp() -> float:
    """When the added checkpoints last changed (0 for none): a cached robot list is stale after."""
    try:
        return registry_path().stat().st_mtime
    except OSError:
        return 0.0


def _read() -> dict[str, dict[str, dict]]:
    try:
        data = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    robots = data.get("checkpoints") if isinstance(data, dict) else None
    return robots if isinstance(robots, dict) else {}


def _write(robots: dict[str, dict[str, dict]]) -> None:
    atomic_write_text(registry_path(), json.dumps({"checkpoints": robots}, indent=2) + "\n")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key_from_name(name: str) -> str:
    """A policy key from a typed name: ``"Motion from rl_gym"`` -> ``motion_from_rl_gym``."""
    key = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    if not key or not key[0].isalpha():
        key = f"checkpoint_{key}".rstrip("_")
    return key[:48]


def default_key(file: Path) -> str:
    """A policy key from a file name: ``model_1500.onnx`` -> ``model_1500``."""
    return key_from_name(Path(file).stem)


def health(entry: dict) -> tuple[str, str]:
    """``("ok", "")``, ``("moved", words)`` or ``("changed", words)`` for an added checkpoint: its
    file may have been moved or deleted, or overwritten by a later export."""
    path = Path(entry["file"])
    if not path.is_file():
        return "moved", f"the file is no longer at {path}"
    if sha256_of(path) != entry.get("sha256"):
        return "changed", f"{path.name} has changed since it was added (it was overwritten?)"
    return "ok", ""


def checkpoints(robot: str) -> dict[str, dict]:
    """The checkpoints added to ``robot``: policy key -> its file, title and hash."""
    return dict(_read().get(robot, {}))


def add_checkpoint(
    robot: str,
    file: Path,
    *,
    key: str | None = None,
    title: str | None = None,
    like: str | None = None,
    replace: bool = False,
) -> dict:
    """Add ``file`` as a policy of ``robot``. ``like`` names a policy of the robot whose own
    observation list this checkpoint also uses (when it differs from the pack's)."""
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.policies import POLICY_SUFFIXES, load_policy, memory_warning

    path = Path(file).expanduser()
    if not path.is_file():
        raise CheckpointError(f"{path} is not a file")
    if path.suffix.lower() not in POLICY_SUFFIXES:
        raise CheckpointError(
            f"{path.name}: a checkpoint is a policy file: .onnx, .pt (a TorchScript export or an "
            "rsl_rl training checkpoint such as model_1500.pt) or .npz"
        )
    info = robot_info(robot)
    if not info.accepts_checkpoints:
        raise CheckpointError(
            f"{info.title} runs a policy built into Creature Lab that cannot be swapped for a "
            "file. Checkpoints can be added to the Unitree G1, H1 and H1-2, the G1 (29 joints) "
            "and the robots you add."
        )
    try:
        loaded = load_policy(path)
    except RuntimeError:
        # The runtime for this kind of file is not installed here (onnxruntime): it cannot be
        # checked now, and the run that uses it will say what to install.
        loaded = None
    except (ValueError, OSError) as error:
        raise CheckpointError(f"{path.name} cannot be run: {error}") from error
    want = _fixed_sizes(info)
    if want is not None and loaded is not None:
        sizes = (getattr(loaded, "obs_len", None), getattr(loaded, "action_len", None))
        if any(have is not None and have != need for have, need in zip(sizes, want, strict=True)):
            raise CheckpointError(
                f"{path.name} reads {sizes[0]} numbers and outputs {sizes[1]}; {info.title}'s "
                f"policy reads {want[0]} and outputs {want[1]} (its inputs are fixed: see "
                "docs/ROBOT_PACKS.md to make a pack with your own)"
            )
    name = key or default_key(path)
    if not _KEY.match(name):
        raise CheckpointError(
            f"{name!r} is not a usable name: lowercase letters, digits and underscores"
        )
    registry = _read()
    own = {p.key for p in info.policies} - set(registry.get(robot, {}))
    if key is None and name in own:
        # Named after its file, it may share a name with the robot's own policy (Unitree's G1
        # walks with motion.pt, and so does a copy of it): number it instead of refusing.
        base, number = name[:45], 2
        while f"{base}_{number}" in own or f"{base}_{number}" in registry.get(robot, {}):
            number += 1
        name = f"{base}_{number}"
    if name in own:
        raise CheckpointError(f"{info.title} already has a policy named {name}: pick another name")
    if name in registry.get(robot, {}) and not replace:
        raise CheckpointError(f"checkpoint {name} is already added: use --replace to change it")
    if like is not None and like not in {p.key for p in info.policies}:
        raise CheckpointError(f"no policy named {like} to copy the observation list from")
    entry = {
        "file": str(path.resolve()),
        "title": title or f"Checkpoint {name}",
        "sha256": sha256_of(path),
        "like": like,
    }
    registry.setdefault(robot, {})[name] = entry
    _write(registry)
    notes = [memory_warning(path), *(f"assumed: {a}" for a in getattr(loaded, "assumed", []))]
    source = getattr(loaded, "source", "")
    return {"key": name, **entry, "source": source, "notes": [n for n in notes if n]}


def _fixed_sizes(info) -> tuple[int, int] | None:
    """The observation and action sizes a hand-written adapter's policy must have."""
    return (47, 12) if info.key == "unitree_g1" else None


def remove_checkpoint(robot: str, key: str) -> None:
    registry = _read()
    if key not in registry.get(robot, {}):
        raise CheckpointError(f"{robot} has no added checkpoint named {key}")
    del registry[robot][key]
    if not registry[robot]:
        del registry[robot]
    _write(registry)


def with_checkpoints(spec):
    """``spec`` (a PackSpec) with the robot's added checkpoints as extra policies. A name the pack
    already uses stays the pack's."""
    from creature_lab.robots.pack import PolicySpec

    added = checkpoints(spec.key)
    if not added:
        return spec
    taken = {policy.key for policy in spec.policies}
    extra = []
    for key, entry in added.items():
        if key in taken:
            continue
        like = next((p for p in spec.policies if p.key == entry.get("like")), None)
        extra.append(
            PolicySpec(
                key=key,
                title=entry["title"],
                summary="A checkpoint you added.",
                file=entry["file"],
                observation=like.observation if like is not None else None,
                gets_up=like.gets_up if like is not None else False,
                # A checkpoint of a robot that only stands is judged as one that only stands.
                walks=(like or spec.policies[0]).walks if spec.policies else True,
            )
        )
    return spec.model_copy(update={"policies": [*spec.policies, *extra]})


def info_with_checkpoints(info):
    """A hand-written adapter's catalog entry (``RobotInfo``) with its added checkpoints listed as
    policies, as packs get them from ``with_checkpoints``."""
    from dataclasses import replace

    from creature_lab.robots.catalog import PolicyInfo

    added = checkpoints(info.key)
    taken = {policy.key for policy in info.policies}
    extra = tuple(
        PolicyInfo(key, entry["title"], "A checkpoint you added.", entry["file"])
        for key, entry in added.items()
        if key not in taken
    )
    return replace(info, policies=info.policies + extra) if extra else info
