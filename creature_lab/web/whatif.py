"""One-click "what if" runs: the same test with one thing changed.

A person looking at a run can ask what would have happened with the shove from the other side, a
harder shove, a slippery floor, a heavier load or a weak battery. The change is applied to the run's
own scenario, the robot is run again (about a second or two on a laptop), and the result is saved
next to the check-up as a run of its own. Runs are deterministic, so asking twice reuses the saved
one. The browser names a change from the menu; for "your own shove" and a plug-in's settings it
also sends numbers, which are checked against the limits here (never paths or code).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The what-if runs' folder-name prefix; the library lists them under "What if".
PREFIX = "whatif_"
_ICE_GRIP = 0.15
_FULL_BATTERY_V = 7.4


@dataclass(frozen=True)
class WhatIf:
    key: str
    #: The button: what you would be asking.
    label: str
    #: The same thing inside a sentence about the result ("on a very slippery floor").
    short: str
    #: ``Scenario`` fields to change.
    change: dict[str, Any]
    #: For a sandbox plug-in: "disturbance" or "technique", its settings, and what it does.
    kind: str | None = None
    params: dict[str, Any] | None = None
    summary: str = ""


#: The key of "your own shove": strength, side and moment chosen in the app.
OWN_SHOVE = "own_shove"
#: Your own shove may be up to this many times the check-up's hardest shove.
_OWN_SHOVE_FACTOR = 2.0


def shove_limits(scenario: dict, robot: str) -> dict:
    """What "your own shove" allows on this run, and where its controls start."""
    from creature_lab.robots.checkup import tested_levels

    levels = tested_levels(robot)
    hardest = float(max(levels.shoves_n)) if levels.shoves_n else 100.0
    seconds = float(scenario.get("seconds", 10.0))
    pushed = float(scenario.get("push_n") or 0.0)
    return {
        "maxN": round(min(2000.0, _OWN_SHOVE_FACTOR * hardest), 1),
        "defaultN": round(pushed or hardest, 1),
        "maxAtS": round(max(seconds - 0.5, 0.0), 2),
        "defaultAtS": round(min(float(scenario.get("push_at_s", 4.0)), seconds - 0.5), 2),
        "side": scenario.get("push_side", "left"),
    }


def own_shove(
    scenario: dict, robot: str, push_n: float, push_side: str, push_at_s: float
) -> WhatIf:
    """ "Your own shove": the run again with a shove of this strength, side and moment."""
    limits = shove_limits(scenario, robot)
    if not 0.0 < push_n <= limits["maxN"]:
        raise WhatIfError(f"a shove is more than 0 and at most {limits['maxN']:g} N here")
    if push_side not in ("left", "right"):
        raise WhatIfError("a shove pushes the robot to its left or to its right")
    if not 0.0 <= push_at_s <= limits["maxAtS"]:
        raise WhatIfError(f"a shove starts between 0 and {limits['maxAtS']:g} s here")
    force, at = round(float(push_n), 1), round(float(push_at_s), 2)
    way = "to its left" if push_side == "left" else "to its right"
    key = f"shove_{force:g}N_{push_side}_{at:.2f}s".replace(".", "p")
    return WhatIf(
        key,
        f"Your shove: {force:g} N {way} at {at:.1f} s",
        f"your {force:g} N shove {way} at {at:.1f} s",
        {"push_n": force, "push_side": push_side, "push_at_s": at},
    )


def with_settings(scenario: dict, robot: str, key: str, params: dict[str, Any]) -> WhatIf:
    """A plug-in option from the menu, run with other settings (checked by the plug-in)."""
    from creature_lab.robots.plugins import PluginError, resolve

    base = next((o for o in options(scenario, robot) if o.key == key), None)
    if base is None or base.kind is None:
        raise WhatIfError(f"{key!r} has no settings to change")
    name = key[len(base.kind) + 1 :]
    try:
        use = resolve(base.kind, name, params)  # type: ignore[arg-type]
    except PluginError as error:
        raise WhatIfError(str(error)) from error
    if use.params == base.params:
        return base
    field = "disturbances" if base.kind == "disturbance" else "techniques"
    already = list(scenario.get(field) or [])
    settings = ", ".join(
        f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in sorted(use.params.items())
    )
    digest = hashlib.sha256(json.dumps(use.params, sort_keys=True).encode()).hexdigest()[:8]
    return WhatIf(
        f"{key}_{digest}",
        f"{base.label} ({settings})",
        f"{base.short} ({settings})",
        {field: [*already, use.model_dump()]},
        kind=base.kind,
        params=dict(use.params),
        summary=base.summary,
    )


def options(scenario: dict, robot: str) -> list[WhatIf]:
    """The changes that make sense for a run with this ``scenario`` (a saved ``scenario`` dict)."""
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.checkup import tested_levels

    levels = tested_levels(robot)
    found: list[WhatIf] = []
    if scenario["push_n"] > 0:
        other = "right" if scenario["push_side"] == "left" else "left"
        found.append(
            WhatIf(
                "other_side",
                "Shoved from the other side",
                "shoved from the other side",
                {"push_side": other},
            )
        )
        harder = min(round(scenario["push_n"] * 1.5, 1), 2000.0)
        gentler = round(scenario["push_n"] * 2 / 3, 1)
        found.append(
            WhatIf(
                "harder",
                "A harder shove",
                f"harder than the {scenario['push_n']:g} N original",
                {"push_n": harder},
            )
        )
        if gentler >= 0.5:
            found.append(
                WhatIf(
                    "gentler",
                    "A gentler shove",
                    f"gentler than the {scenario['push_n']:g} N original",
                    {"push_n": gentler},
                )
            )
    if scenario["grip"] > _ICE_GRIP:
        found.append(
            WhatIf(
                "ice", "On a very slippery floor", "on a very slippery floor", {"grip": _ICE_GRIP}
            )
        )
    command = scenario["command"]
    # Speed changes are for a policy that walks; one that holds still (built in) has no speed.
    policy = scenario.get("policy")
    walks = policy is None or robot_info(robot).policy(policy).walks
    if walks and command > 0.1:
        slower = max(0.1, round(command * 0.5, 2))
        found.append(
            WhatIf("slower", "Walking at half speed", "walking at half speed", {"command": slower})
        )
    if walks and command < 1.0:
        faster = min(1.0, round(command * 1.6, 2))
        found.append(WhatIf("faster", "Walking faster", "walking faster", {"command": faster}))
    if levels.payloads_kg and scenario["payload_kg"] == 0:
        kilos = levels.payloads_kg[len(levels.payloads_kg) // 2]
        found.append(
            WhatIf(
                "load", f"Carrying {kilos:g} kg", f"carrying {kilos:g} kg", {"payload_kg": kilos}
            )
        )
    if levels.batteries_v and scenario["battery_v"] >= _FULL_BATTERY_V:
        volts = min(levels.batteries_v)
        found.append(
            WhatIf(
                "weak_battery",
                f"On a weak {volts:g} V battery",
                f"on a weak {volts:g} V battery",
                {"battery_v": volts},
            )
        )
    found.extend(_plugin_options(scenario))
    return found


def _plugin_options(scenario: dict) -> list[WhatIf]:
    """Sandbox plug-ins offered in the menu, each added on top of the ones the run already has."""
    from creature_lab.robots.plugins import PluginError, load_plugins, plugins, resolve

    load_plugins()  # cheap; picks up an edited or newly added plug-in file
    found = []
    for plugin in plugins():
        if not plugin.menu or plugin.kind == "fall_rule":
            continue
        field = "disturbances" if plugin.kind == "disturbance" else "techniques"
        already = list(scenario.get(field) or [])
        if any(item.get("name") == plugin.name for item in already):
            continue
        try:
            use = resolve(plugin.kind, plugin.name)
        except PluginError:
            continue
        found.append(
            WhatIf(
                f"{plugin.kind}_{plugin.name}",
                plugin.label,
                plugin.short,
                {field: [*already, use.model_dump()]},
                kind=plugin.kind,
                params=dict(use.params),
                summary=plugin.summary,
            )
        )
    return found


def is_what_if(name: str) -> bool:
    return name.startswith(PREFIX)


class WhatIfError(ValueError):
    """The named change does not apply to this run."""


_lock = threading.Lock()


def run_what_if(
    source_folder: Path,
    scenario: dict,
    robot: str,
    title: str,
    key: str,
    *,
    shove: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> Path:
    """Run ``key`` on a saved run and save it beside the source; returns the new run's folder.

    ``key`` is a menu option, or ``OWN_SHOVE`` with ``shove`` (push_n, push_side, push_at_s);
    ``params`` changes a plug-in option's settings. One what-if runs at a time (they are
    CPU-bound and short), and a repeat reuses the saved run.
    """
    from creature_lab.robots.types import Scenario

    if key == OWN_SHOVE:
        if not shove:
            raise WhatIfError("say how hard, which way and when to shove")
        option = own_shove(scenario, robot, **shove)
    elif params:
        option = with_settings(scenario, robot, key, params)
    else:
        option = next((o for o in options(scenario, robot) if o.key == key), None)
    if option is None:
        raise WhatIfError(f"{key!r} does not apply to this run")
    # Named by the option's own key, which includes your shove's numbers or the settings, so a
    # different shove or setting is a new run and the same one is reused.
    out = source_folder.parent / f"{PREFIX}{option.key}_{source_folder.name}"
    with _lock:
        if (out / "robot_run.json").is_file():
            return out
        from creature_lab.robots.api import run_scenario

        # A run titled "150 N shove" that is now a 100 N shove must say so; your own shove is
        # the whole story ("Your 300 N shove to its right at 1.5 s").
        if key == OWN_SHOVE:
            title = option.short[0].upper() + option.short[1:]
        elif "push_n" in option.change:
            title = re.sub(r"^\d+(?:\.\d+)? N shove", f"{option.change['push_n']:g} N shove", title)
        # Validated as a whole, so a plug-in added by the change is a real ``PluginUse``.
        changed = Scenario.model_validate(
            {
                **Scenario.model_validate(scenario).model_dump(),
                **option.change,
                "title": title if key == OWN_SHOVE else f"{title}, {option.short}",
            }
        )
        run = run_scenario(changed)
        run.provenance = {
            **run.provenance,
            "what_if": {
                "from": source_folder.name,
                "change": option.key,
                "label": option.label,
                "short": option.short,
            },
        }
        run.save(out)
    return out
