# The sandbox: your own disturbances, techniques and fall rules

Creature Lab's tests are a fixed menu: shoves, stairs, slippery floors, weak motors. The sandbox
lets you add to it with a few lines of Python, and every way of running Creature Lab picks it up:
the command line, the full check-up, the browser app's **What if** menu, notebooks and AI
assistants ([MCP](MCP.md)).

There are three kinds of plug-in:

| Kind | What it does | Shape |
| --- | --- | --- |
| **Disturbance** | Acts on the simulated world every 50 Hz control step, before physics: pushes any body, changes gravity or friction, shakes things. | `fn(world, t, **settings)`, or a class with `setup(world)` and `step(world, t)` |
| **Technique** | Wraps the policy: sees each observation, calls the policy, returns the action the motors get. Filters, sensor noise, safety layers, a blended balance reflex. | `fn(observation, policy, ctx, **settings)`, or a class with `act(observation, policy, ctx)` and `reset()` |
| **Fall rule** | Reads a recorded run afterwards and adds evidence to the explanation; may explain a fall the built-in rules call unclear. | `fn(run, analysis) -> Finding or None` |

## Try the ones that ship

```bash
uv run creature-lab robots plugins list
uv run creature-lab robots try unitree-g1-29dof --push 400 --disturb moon
uv run creature-lab robots try unitree-g1-29dof --push 400 --technique smooth_actions:keep=0.7
uv run creature-lab robots try microduck --disturb gust:from_side=left,weight_fraction=0.3
```

| Name | Kind | Settings (defaults) |
| --- | --- | --- |
| `moon` | disturbance | `gravity_scale=0.165`: gravity as a share of Earth's |
| `gust` | disturbance | `weight_fraction=0.15`, `start_s=3`, `for_s=2`, `from_side=front` (front, back, left, right) |
| `random_kicks` | disturbance | `weight_fraction=0.3`, `every_s=1`, `kick_s=0.1`, `start_s=2` |
| `sensor_noise` | technique | `sigma=0.05`, in the policy's own observation units |
| `smooth_actions` | technique | `keep=0.5`: a low-pass filter on the actions |
| `fall_direction` | fall rule | adds "Fell: to its left" (or forwards, backwards, to its right) |

Forces are a share of the robot's weight, so `gust` means the same for an 800 g Microduck and a
35 kg G1. Robots walk along +x, and +y is their left.

## Write your own

```bash
uv run creature-lab robots plugins new mine/my_plugins.py   # one of each kind, to edit
uv run creature-lab robots plugins add mine                  # load the folder from now on
uv run creature-lab robots try microduck --disturb tailwind:force_n=2
```

A plug-in file is ordinary Python. Declare settings with `params={name: default}`; the default's
type is the setting's type, and `name=value` on the command line fills them in.

```python
import numpy as np

from creature_lab.sandbox import Finding, disturbance, fall_rule, technique


@disturbance(label="A tailwind", short="in a tailwind", params={"force_n": 40.0, "start_s": 3.0})
def tailwind(world, t, force_n, start_s):
    """A steady push from behind, from start_s on."""
    if t >= start_s:
        world.push((force_n, 0.0, 0.0))  # newtons, on the trunk, for this step only


@technique(label="Smaller steps", params={"scale": 0.8})
def smaller_steps(observation, policy, ctx, scale):
    """Scale every action down."""
    return policy.act(observation) * scale


@fall_rule
def fell_backwards(run, analysis):
    """Notes a fall that went backwards."""
    if not analysis.fell:
        return None
    at = int(analysis.fall_time_s * 50) - 1
    if run.trunk_pos[at, 0] < run.trunk_pos[max(at - 25, 0), 0] - 0.05:
        return Finding("It went over backwards.", evidence=[("Fell", "backwards", "...")])
    return None
```

Save the file and the next run uses the change (the app's What if menu too): files are re-read
when they change.

### What a disturbance gets: `world`

| | |
| --- | --- |
| `world.push(force, body=None, torque=(0, 0, 0))` | Adds a force (N, world axes) and torque on a body (default: the trunk) for this control step. |
| `world.model`, `world.data` | MuJoCo's own `MjModel` and `MjData`: change friction, masses, gravity, anything. |
| `world.body(name)` | A body's index. |
| `world.trunk`, `world.joint_names`, `world.mass_kg`, `world.robot`, `world.scenario` | The robot. |
| `world.rng` | A random generator seeded from the scenario, so a random disturbance gives the same run every time and a different one when a setting changes. |
| `world.time_s` | The current time (also passed as `t`). |

A class disturbance is built once per run with its settings (`__init__(**settings)`), then gets
`setup(world)` once and `step(world, t)` every 50 Hz step.

### What a technique gets: `policy` and `ctx`

`policy.act(observation)` runs the policy (and anything wrapped inside it). Call it **at most once
per step**: a recurrent policy such as the G1's LSTM would otherwise advance twice; Creature Lab
stops the run if it happens. Return an action of the same shape. `ctx` has `robot`, `joint_names`,
`time_s` and a seeded `rng`. Several techniques stack: the first named is innermost.

### What a fall rule gets

`run` is the recorded `RobotRun` (50 Hz arrays: `time`, `qpos`, `qvel`, `load`, `upright`,
`trunk_pos`, `com`, `com_vel`, `support`, `slide_speed`, `push_force`, ...) and `analysis` is the
built-in verdict (`fell`, `fall_time_s`, `tilt_start_s`, `cause`, `evidence`, ...). Return
`Finding(sentence, evidence=[(label, value, detail)], explains_fall=False)`. With
`explains_fall=True` the sentence becomes the cause, but only when the built-in rules found the
fall unclear. A rule that raises shows up as a "failed" line in the evidence instead of breaking
the analysis. Fall rules never change whether a run fell.

## Use them everywhere

- **One test**: `creature-lab robots try ROBOT --disturb ... --technique ...` (also `--push`,
  `--side`, `--at`, `--grip`, `--payload`, `--delay`, `--terrain`, `--out`).
- **The full check-up**, with the plug-ins on every test, then compared with a plain one:

  ```bash
  uv run creature-lab robots checkup unitree-g1-29dof --policy standard --out plain
  uv run creature-lab robots checkup unitree-g1-29dof --policy standard \
      --technique smooth_actions:keep=0.6 --out smoothed
  uv run creature-lab robots compare plain smoothed
  ```

- **The browser app**: plug-ins declared with `menu=True` (the default for disturbances and
  techniques) appear under **What if**, each added on top of what the run already had; the ⚙
  button beside one changes its settings. **Prove a fix**, at the end of the panel, runs the whole
  check-up with a technique and says which tests got better or worse than the plain one, and
  *Reload plug-ins* picks up a file you have just saved. See [the browser app](WEB_APP.md).
- **Python and notebooks**: `from creature_lab.sandbox import run_test, run_checkup, compare`;
  a plug-in defined in a notebook cell is usable straight away. See the
  [Colab notebook](../examples/sandbox.ipynb).
- **AI assistants**: [MCP](MCP.md) tools list, run and compare with plug-ins.

Every run records the plug-ins it used, with their settings, where they came from and the SHA-256
of the file, and a scenario's hash includes them; a scenario with no plug-ins hashes exactly as it
did before plug-ins existed.

## Where plug-ins come from, and trust

Plug-ins are code, so Creature Lab loads them only from:

1. its own examples (`creature_lab/robots/plugin_examples.py`);
2. folders you added with `creature-lab robots plugins add` (remembered in `plugins.json` in the
   robot cache; `plugins remove` forgets one);
3. folders in the `CREATURE_LAB_PLUGINS` environment variable (separated like `PATH`);
4. installed packages that declare the `creature_lab.plugins` entry point, so a plug-in can be
   shared with `pip install`:

   ```toml
   [project.entry-points."creature_lab.plugins"]
   my_plugins = "my_package.plugins"
   ```

Add only folders and packages you trust. The browser app and the MCP server use what is loaded but
can never add a folder; files whose names start with `_` are skipped. A file that fails to load is
listed by `plugins list` and does not stop the others.

## Limits

- The built-in fall analysis assumes Earth gravity for the balance point; on the Moon its
  "balance point" numbers are approximate.
- Disturbances act at the 50 Hz control rate (a force is held through that step's physics steps).
- Plug-ins run in the same Python process as Creature Lab: they are not sandboxed from your
  computer, only from the robot's simulation contracts.
