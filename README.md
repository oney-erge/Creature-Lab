<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-logo.svg" width="96" height="96" alt="Creature Lab logo" />
</p>

<h1 align="center">Creature Lab</h1>

<p align="center"><strong>Turn a robot's fall into a regression test.<br />Run two walking policies through the same shoves, see where they differ, and keep each failure as a test your team can rerun.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/creature-lab/"><img src="https://img.shields.io/pypi/v/creature-lab" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20to%203.14-blue" alt="Python 3.11 to 3.14" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license" /></a>
  <a href="https://colab.research.google.com/github/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the sandbox notebook in Colab" /></a>
</p>

<p align="center">
  <a href="https://oneyerge.com/media/creature-lab-tour.mp4"><img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-demo.webp" width="800" alt="The Creature Lab app: a Unitree G1 humanoid takes a 150 N shove mid-stride and falls in slow motion while the side panel explains why. One click on 'A gentler shove' runs it again, and the two runs play side by side: at 100 N it keeps walking." /></a>
</p>

<p align="center"><sub>The real app on saved runs: a 150 N shove, why it fell, and one click to try it gentler.
<a href="https://oneyerge.com/media/creature-lab-tour.mp4">Watch the 1-minute tour</a>. Unitree G1 model and policy by Unitree Robotics, BSD 3-Clause. Simulation.</sub></p>

<p align="center"><a href="https://oneyerge.com/Creature-Lab/"><strong>Try it online</strong></a>: it opens on one recorded crash test, the same 400 N shove under two G1 policies, side by side. Nothing to install.</p>

## The workflow

A new checkpoint is better on some shoves and worse on others, and a reward curve does not say which.
Creature Lab runs the old and the new policy through the same MuJoCo cases, shows where they
differ, and keeps the case that broke as a file:

```bash
# 1. Crash-test a policy; every fall is explained.
creature-lab robots checkup unitree-g1-29dof
# 2. Keep the fall you care about as a test (the exact shove, a rule for passing).
creature-lab robots save-test RUN_FOLDER --out tests/robot/shove_400N.test.json
# 3. Rerun it on your next checkpoint, here or in CI. Exit 0 pass, 1 regression, 3 inconclusive.
creature-lab robots checkpoint add unitree-g1-29dof logs/model_1500.onnx --key candidate
creature-lab robots test tests/robot/shove_400N.test.json --policy candidate --against standard
```

- **No policy yet?** `creature-lab robots sample` runs the whole thing on a robot that ships in the
  package in about a second, with nothing to download.
- **A policy that will not walk?** `creature-lab robots doctor my-robot` names the one setting that
  is wrong (joint order, gravity, a scale...), and `robots validate --trace` compares it with a
  recording from your training environment.
- **Trained with unitree_rl_gym, legged_gym, Isaac Lab or mjlab?** A checkpoint is an `.onnx` or
  a PyTorch `.pt` (a TorchScript export or an rsl_rl `model_1500.pt`, read without PyTorch):
  `creature-lab robots checkpoint add unitree-g1 logs/.../policy_1.pt`. For a robot of your own,
  `robots init --deploy deploy/deploy_mujoco/configs/g1.yaml` drafts the whole pack from
  unitree_rl_gym's deploy config, and `robots init FOLDER --isaaclab RUN` from an Isaac Lab run
  (its observations, gains, default pose and Isaac Lab's joint order).
- **What to train next?** The report, the app and `creature-lab robots train-next RESULTS` turn each
  kind of failure into the training setting to change (pushes, foot friction, motor strength,
  command delay, loads, terrain), named for mjlab, Isaac Lab and legged_gym.
- **A training run?** `creature-lab robots watch RUN --robot R --against BASELINE` tests every
  checkpoint it exports (or its `model_N.pt` checkpoints) and says which to keep.
- **In CI:** [a pull-request workflow](examples/ci/robot-regression.yml) with a job summary and a
  badge. Guides: [save a failure as a test](docs/REGRESSION_TESTS.md),
  [follow a training run](docs/FOLLOW_A_RUN.md), [robot packs and the doctor](docs/ROBOT_PACKS.md).

Comparisons say when they are not fair: a different commanded speed, model or weakened motor makes
a comparison **inconclusive** with the reason, instead of a verdict. They also say when a change is
within the noise: every changed row carries its p-value, and with `checkup --phases 16 --repeats 5`
and `compare --alpha 0.05` only changes beyond chance count. Across the G1's 400 to 700 N
shoves, 12 of 24 stay up with the strong-shove policy and 3 of 24 with the small-shove one.

Creature Lab runs published robots with their **real trained walking policies**. It shoves them at
dozens of strengths and moments, walks them over stairs, ramps, rough ground and stepping stones,
and tries a failing motor, late commands, slippery floors, loads and weak batteries. Then it
explains every fall from the recorded
evidence: where the weight went relative to the feet, how fast the feet slid, whether a foot caught
a step or missed a stone, and whether the motors ran out of torque. Change one thing, or swap the
policy, and see whether the fall is fixed. The physics runs on the CPU (MuJoCo). It is a simulation, not
the hardware.

## Try it

```bash
uvx --python 3.12 --from "creature-lab[app]" creature-lab
```

Or `pip install "creature-lab[app]"`, then `creature-lab`, on Python 3.11 to 3.14 (the robots run
their policies with onnxruntime, which has no packages for Python 3.15 yet; `--python 3.12` keeps
uv off it).

Or from a clone, which also gives you the classic editor and the tests:

```bash
git clone https://github.com/oney-erge/Creature-Lab.git
cd Creature-Lab
./run.sh            # macOS: ./run.command   Windows: run.bat
```

Either way it installs prebuilt packages only (no compiler, about 300 MB) and opens the app. Press
**Try the sample test** for a first result in about fifteen seconds with nothing downloaded, or
**Download and check up** on the Unitree G1 and accept its license. On a laptop, the download and the
whole check-up (40 shoves, then uneven ground, weak motors, late commands, slippery floors and loads)
took 47 s from an empty cache. [The walkthrough](docs/WALKTHROUGH.md) goes from the recorded crash
test to the sample to your own robot.

Nothing to install: [try the recorded demo online](https://oneyerge.com/Creature-Lab/) (three
Unitree robots' check-ups in 3D), or [open the sandbox notebook in Colab](https://colab.research.google.com/github/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb),
shove a robot, write a five-line balance reflex and prove it with a check-up.

## What you can do

- **Watch a shove in 3D**, slowed down at the shove and the fall. The app draws the floor area that
  holds the robot up and the point where its weight would land.
- **Read why it fell** in plain words, with the numbers behind it.
- **Walk it over uneven ground**: stairs, a ramp, rough ground and stepping stones, sized to the
  robot. A fall there is explained as a toe caught on a step, a foot down a gap or a slope too
  steep.
- **Ask "what if"**: shove from the other side, harder or gentler, on a slippery floor, slower,
  faster or carrying a load. It runs again in about a second and plays beside the original.
- **Compare policies** on the same test. The 29-joint Unitree G1 has two policies trained for
  Creature Lab, one with small shoves and one with strong shoves; the Microduck has Pollen's walk-only
  and walk-and-get-up policies. A robot with more than two lets you pick which to compare.
- **Play it live**: *Play live* runs the robot in real time in the app. Drag any part to push it,
  pose it with a slider per joint and watch each motor's torque, and change its load, gravity
  and floor while it runs.
- **Draft a robot from its datasheets** through an AI assistant: it describes the parts and
  joints from your documents, every number with a source, and Creature Lab builds it, checks
  what does not add up and draws it ([guide](docs/DRAFT_A_ROBOT.md)).
- **Bring your robot from its URDF or MuJoCo model**, with no trained policy:
  `robots import robot.urdf` holds it in its pose and says every value it had to assume. A robot on
  legs then gets shoves, a weak motor and loads. An arm gets a holding check (loads at its tip) and
  motor sizing (`robots torques`: the torque each joint needs, in the worst of 500 poses)
  ([guide](docs/IMPORT.md)).
- **Bring your own robot and policy**: a MuJoCo model, an ONNX policy and a small `robot.toml`
  (`robots validate`, `robots add`; [guide](docs/ROBOT_PACKS.md)) get the same shoves and explanations.
- **Check for regressions** from the command line: `robots compare` says which tests got better or
  worse between two check-ups, or that it cannot tell and why (`--fail-on-regression` for CI: exit
  1 for a regression, 3 for inconclusive), and `robots card` writes an SVG robustness card for a
  README or model card. Save a fall as a [regression test](docs/REGRESSION_TESTS.md) and rerun it on
  any checkpoint.
- **Build your own** quadruped, hexapod, worm or humanoid with sliders, and run it.
- **Add your own tests and fixes**: a few lines of Python make a *disturbance* (a gust, Moon gravity,
  random kicks), a *technique* wrapped around the policy (a filter, sensor noise, a balance reflex)
  or a *fall rule* that adds evidence to every explanation. They work in the CLI, the full
  check-up, the app's What if menu and notebooks ([sandbox guide](docs/SANDBOX.md)).
- **Ask an assistant**: `creature-lab mcp` lets Claude, Cursor or VS Code shove robots, try
  plug-ins and compare check-ups in conversation ([MCP guide](docs/MCP.md)).

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/g1-two-policies.webp" width="720" alt="The Creature Lab app showing the 29-joint Unitree G1 twice, side by side, taking the same 400 N sideways shove at the same moment. The small-shove policy falls at 4.6 s and stays down; the strong-shove policy keeps walking. The panel says the strong-shove policy stayed on its feet." />
</p>

<p align="center"><sub>Same 400 N shove, same moment, two policies trained the same way except for how hard they were shoved in training (simulation). Over eight shoves at 400 N the small-shove policy fell 5 times, the strong-shove policy once. Unitree G1 model: Unitree Robotics, BSD 3-Clause.</sub></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/g1-terrain.webp" width="720" alt="The Creature Lab app showing the 29-joint Unitree G1 on stairs with 4 cm steps: a toe catches a step and it falls at 2.8 s, and the panel names the step it caught, with the force on the step's edge. Then the G1 on stepping stones 11 cm apart: a foot goes down into a gap and it falls." />
</p>

<p align="center"><sub>Uneven ground (simulation): stairs with 4 cm steps and stepping stones 11 cm apart. Neither of the G1's policies was trained on anything but a flat floor, and both fall on every stair height the check-up tries. Unitree G1 model: Unitree Robotics, BSD 3-Clause.</sub></p>

## From the command line

```bash
uv sync --inexact --extra robots
uv run creature-lab robots checkup unitree-g1     # or: microduck
uv run creature-lab robots compare BEFORE_DIR AFTER_DIR --fail-on-regression
uv run creature-lab robots try unitree-g1-29dof --push 400 --disturb moon   # one test, explained
uv run creature-lab robots checkup unitree-g1-29dof --technique smooth_actions:keep=0.6
uv run creature-lab robots plugins new mine/my_plugins.py                    # write your own
```

A check-up writes an HTML report; add `--film` for a 1080p film. See
[Robot check-up](docs/ROBOT_CHECKUP.md) for the tests, how falls are explained, licenses and limits.

Creature Lab started as a workbench for designing modular robots, and that is still here: a zoo of
working and deliberately broken creatures, a part-by-part build editor with URDF import and export,
root-cause diagnosis, and search for better bodies and gaits (`creature-lab zoo`, `build`,
`autopsy`, `evolve`). PyBullet is optional for these (`uv sync --inexact --extra sim`); outside
Linux it is built from source and needs a C++ compiler, so the launcher leaves it out and MuJoCo is
used instead.

## What it is not

A teaching and prototyping tool, not hardware qualification, a cloud service or large-scale GPU
training. Check-ups are deterministic simulations of published models; a robot that passes here can
still fall on a real floor.

## Documentation

| Guide | Use it for |
|---|---|
| [Browser app](docs/WEB_APP.md) | Robots, replays, "what if" and check-ups in the app |
| [Robot check-up](docs/ROBOT_CHECKUP.md) | The tests, how falls are explained, licenses |
| [Save a failure as a test](docs/REGRESSION_TESTS.md) | Regression tests, checkpoints, CI |
| [Follow a training run](docs/FOLLOW_A_RUN.md) | Test every checkpoint a run exports, and pick one |
| [Robot packs](docs/ROBOT_PACKS.md) | Your own robot and policy; the policy doctor and reference traces |
| [Sandbox](docs/SANDBOX.md) | Your own disturbances, techniques and fall rules |
| [MCP](docs/MCP.md) | Creature Lab as tools for AI assistants |
| [Colab notebook](examples/sandbox.ipynb) | Shove, write a reflex, prove it, with no install |
| [Getting started](docs/GETTING_STARTED.md) | A first experiment, and troubleshooting |
| [CLI reference](docs/CLI_REFERENCE.md) | Every command and export |
| [Known issues](docs/KNOWN_ISSUES.md) | Current limitations |
| [All documentation](docs/README.md) | Build editor, zoo, failure lab, schemas, contributing |

If the launcher fails, it prints what to do; `uv run creature-lab doctor` checks the setup. Docker
serves the same app on localhost: `./run.sh docker`.

Apache-2.0. Built by [Oney Erge](https://oneyerge.com).
