# Creature Lab for AI assistants (MCP)

`creature-lab mcp` serves Creature Lab over the [Model Context Protocol](https://modelcontextprotocol.io),
so an assistant such as Claude, Cursor or VS Code can shove a real robot, read why it fell, try a
[sandbox plug-in](SANDBOX.md), run a full check-up and compare two policies, in plain conversation:

> *"Shove the 29-joint G1 at 400 N with both of its policies and tell me which one stays up, and
> why the other one falls."*
>
> *"Write a technique that blends in a crouch when the trunk tilts past 20 degrees, then run the
> check-up with and without it and tell me what changed."*
>
> *"Import our arm from ~/ws/src/arm_description/urdf/arm.urdf and tell me which motor runs out
> first with 3 kg in the gripper."*
>
> *"Here are the DA-4 datasheet and drawing. Draft the arm, tell me which numbers you could not
> find, and show me a picture."*

Everything runs on your computer (MuJoCo on the CPU); nothing is uploaded.

## Set it up

It needs the `robots` and `mcp` extras. With [uv](https://docs.astral.sh/uv/) nothing has to be
installed first:

**Claude Code**

```bash
claude mcp add creature-lab -- uvx --python 3.12 --from "creature-lab[robots,mcp]" creature-lab mcp
```

**Claude Desktop, Cursor, VS Code and others** (their MCP settings file; the key is `mcpServers` in
most clients, `servers` in VS Code):

```json
{
  "mcpServers": {
    "creature-lab": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "creature-lab[robots,mcp]", "creature-lab", "mcp"]
    }
  }
}
```

From a clone instead: `uv sync --inexact --extra robots --extra mcp`, then use
`uv run --directory /path/to/Creature-Lab creature-lab mcp` as the command.

Runs and check-ups are saved beside the robot cache (`runs/`); `creature-lab mcp --runs FOLDER`
puts them elsewhere.

## The tools

| Tool | What it does |
| --- | --- |
| `list_robots` | Robots, their policies, height, whether downloaded, license notice, and the terrain courses. |
| `download_robot` | Without `accept_license` it only returns the license notice; with it, downloads the robot. |
| `run_test` | One walk with an optional shove, grip, load, command delay, terrain, weak motor and plug-ins; returns the verdict, cause and evidence, and saves the run. About a second. |
| `explain_run` | Explains a saved run again, with the plug-ins and fall rules loaded now. |
| `run_checkup` | The full check-up (shoves, terrain, damage, grip, loads) with plug-ins on every test; writes an HTML report and returns `train_next`, what the failures suggest changing in training. A minute or two. |
| `compare_checkups` | What got better or worse between two check-ups. Says `inconclusive` (with why) when the speed or the model differs. |
| `diagnose_policy` | Why a walking policy does not walk: walks the pack, then again with one suspected mistake corrected at a time, and names the one change that works ([guide](ROBOT_PACKS.md)). |
| `save_regression_test` | A run saved as a regression test: the case, a pass rule and what the run did ([guide](REGRESSION_TESTS.md)). |
| `run_regression_test` | A saved test rerun on a policy or checkpoint: pass, fixed, fail, regression, still_failing or inconclusive, with the reasons. |
| `find_weakest_point` | The smallest shove that topples a policy, by direction and moment of the stride (a push map), with the weakest case saved as two regression tests. A minute or two. |
| `hardware_check` | Ready for hardware? From a check-up's runs of normal walking: end stops, torque, heat, chatter, speed, landing force, cost of transport. |
| `add_checkpoint` | A policy file of yours (`.onnx`, or a PyTorch `.pt` read without PyTorch) added to a robot so tests can run it; `notes` warns about an ONNX export whose memory restarts every step. |
| `list_plugins` | The loaded disturbances, techniques and fall rules, with their settings. |
| `plugin_template`, `plugin_folders`, `reload_plugins` | How to write a plug-in, where plug-in files are loaded from, and loading them again after a file is written. |
| `import_robot` | Brings in the person's robot from its URDF, xacro or MuJoCo model with no trained policy (it holds its pose), and returns every joint, what was assumed and a trial. See [Import](IMPORT.md). |
| `robot_torques` | Motor sizing: the torque each joint needs to hold the robot up, as a share of its limit; for an arm, in the worst of 500 poses and with a load at its tip. |
| `draft_template`, `draft_robot` | Build a robot that exists only on paper: the assistant describes its parts and joints from the person's documents, every number with a source; Creature Lab writes the URDF, imports it, checks it and lists what has no source. See [Draft a robot](DRAFT_A_ROBOT.md). |
| `check_robot` | What does not add up: parts overlapping at rest, motors that cannot hold the default pose, a total mass far from the documents', whether it stands. |
| `show_robot` | A picture of the robot in its default pose (returned as an image), to compare with its drawings. |

Plug-ins are passed by name with optional settings: `"moon"`, `"gust:from_side=left"` or
`{"name": "smooth_actions", "params": {"keep": 0.7}}`. A mistake (an unknown robot, plug-in,
setting or value) comes back as an `error` field that says what to fix.

## Guard rails

- **Licenses are the person's decision.** A robot that is not downloaded answers with its license
  notice (Microduck's meshes, for example, are non-commercial, CC BY-NC-SA 4.0). The server's
  instructions tell the assistant to show the notice and accept only after the person agrees.
- **Plug-ins are code.** The server uses plug-ins from the folders you added
  (`creature-lab robots plugins add FOLDER`), but no tool can add a folder. An assistant with file
  access can write a new plug-in file into a folder you added, which the next run loads.
- **It is a simulation.** Every answer is about MuJoCo models of published robots, not hardware.
