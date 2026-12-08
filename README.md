<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-logo.svg" width="96" height="96" alt="Creature Lab logo" />
</p>

<h1 align="center">Creature Lab</h1>

<p align="center"><strong>Turn a robot's fall into a regression test.<br />Shove a walking policy in simulation, see exactly why it fell, and rerun that case on every new checkpoint, here or in CI.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/creature-lab/"><img src="https://img.shields.io/pypi/v/creature-lab" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20to%203.14-blue" alt="Python 3.11 to 3.14" />
  <a href="https://github.com/oney-erge/Creature-Lab/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license" /></a>
  <a href="https://colab.research.google.com/github/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the sandbox notebook in Colab" /></a>
</p>

<p align="center">
  <a href="https://oneyerge.com/media/creature-lab-tour.mp4"><img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-demo.webp" width="800" alt="The Creature Lab app: a Unitree G1 humanoid takes a 150 N shove mid-stride and falls in slow motion while the side panel explains why. One click on 'A gentler shove' runs it again, and the two runs play side by side: at 100 N it keeps walking." /></a>
</p>

<p align="center"><a href="https://oneyerge.com/Creature-Lab/"><strong>Try it online</strong></a>, nothing to install: the same 400 N shove under two Unitree G1 policies, side by side. · <a href="https://oneyerge.com/media/creature-lab-tour.mp4">1-minute tour</a></p>

## Why

A new checkpoint of a walking policy is usually better at some things and worse at others, and a
reward curve does not say which. Creature Lab answers the questions you have before a policy goes
on a robot: **what can't it survive, why, does it do what it is told, would it hurt the hardware,
and what should I train next?** It runs the old and the new policy through the same cases in
MuJoCo (shoves at every moment of the stride, stairs, ramps, rough ground, slippery floors, weak
motors, late commands, loads, noisy sensors, turns, sidesteps and stops), explains every fall from
the recorded evidence, and keeps the case that broke as a small file you rerun on the next checkpoint. It runs
on a laptop CPU: a full check-up of a humanoid takes under a minute per policy.

## Quick start

```bash
pip install "creature-lab[app]"     # Python 3.11 to 3.14; or: uvx --python 3.12 --from "creature-lab[app]" creature-lab
creature-lab robots sample          # the whole workflow on a robot that ships in the package, in about a second
creature-lab                        # the browser app: real robots, 3D replays, "what if", check-ups
```

In the app, **Try the sample test** gives a first result in about fifteen seconds; **Download and
check up** runs a Unitree robot with its real trained policy. From a clone, `./run.sh` (`run.bat`
on Windows) installs prebuilt packages only and opens the app. [The walkthrough](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md)
goes from the recorded crash test to the sample to your own robot.

## Bring your policy

| You trained with | One command | Then |
| --- | --- | --- |
| **unitree_rl_gym**, for a G1, H1 or H1-2 | `creature-lab robots checkpoint add unitree-g1 logs/.../policy_1.pt` | your policy beside Unitree's |
| **unitree_rl_gym**, your own robot | `creature-lab robots init --deploy deploy/deploy_mujoco/configs/my_robot.yaml` | `robots validate`, `robots add` |
| **Isaac Lab** (rsl_rl) | `creature-lab robots init FOLDER --isaaclab logs/rsl_rl/<experiment>/<date>` | FOLDER holds your robot's MuJoCo model (`robots import` makes one from a URDF) |
| **mjlab**, for the G1 | `creature-lab robots checkpoint add unitree-g1-29dof logs/.../<run>.onnx` | your policy beside two mjlab G1 policies |
| **mjlab**, your own robot | `creature-lab robots init FOLDER --run logs/rsl_rl/<experiment>/<run>` | reads the export's metadata |
| Anything else | a MuJoCo model, an `.onnx` or `.pt` policy and a short `robot.toml` | [Robot packs](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_PACKS.md) |
| No policy yet | `creature-lab robots import robot.urdf` (URDF, xacro or MJCF) | it holds its pose: shoves, loads, motor sizing |

PyTorch files (TorchScript exports and rsl_rl checkpoints such as `model_1500.pt`) are read without
PyTorch. Each setting is read from the files your framework wrote: the observation terms and
scales, gains, default pose, and the joint order (Isaac Lab's is breadth first, not the URDF's).
Policies that read the terrain (Isaac Lab's height scan) or a history of past steps are wired too.
In the app, *Add your own robot* takes the model and the training run. When an exported policy
will not walk, `creature-lab robots doctor` names the one setting that is wrong, and `robots
validate` catches an ONNX export whose memory was lost.

## What you get

- **Every fall explained** in plain words, from the evidence: where the weight went relative to
  the feet, how fast the feet slid, a toe caught on a step, a motor at its limit.
- **Does it do what it is told?** Every check-up asks the robot to turn, step sideways, stop and
  walk on, and speed up, and scores how much of each it did.
- **Its weakest point**: `robots weakest` searches eight directions and four moments of the stride
  for the smallest shove that topples it, draws a push-recovery map, finds the motor it can least
  afford to lose, and saves the weakest case as two regression tests.
- **How it walks**: for each foot, time on the ground, step rate, swing clearance, slip and
  left-right symmetry, and the footfall pattern (a trot, alternating steps, a limp).
- **Real sensors and motors**: every check-up adds sensor noise at training levels and motors that
  lose torque as they speed up (top speeds from Unitree's files, your URDF or your Isaac Lab run).
- **Ready for hardware?** From its normal walking: joints at their end stops, motors at their
  torque limit, motor heat, chatter, joint speed against the motor's top speed, landing force and
  the cost of transport, each ok, check or risk (`robots hardware`, the report and the app).
- **Regression tests**: `robots save-test` keeps a fall as a file (the exact case, a rule for
  passing); `robots test` reruns it on any checkpoint. Exit 0 pass, 1 regression, 3 inconclusive.
  In CI, [a reusable GitHub Action](https://github.com/oney-erge/Creature-Lab/blob/main/examples/ci/robot-regression-action.yml) adds a job
  summary and a badge.
- **Fair comparisons**: a different model, speed, timing, start pose or weakened motor makes a
  comparison inconclusive with the reason. Every changed row carries its p-value; with
  `checkup --phases 16 --repeats 5` and `compare --alpha 0.05`, only changes beyond chance count.
- **Is it the simulator?** `robots physics-check` reruns the check-up with the physics step
  halved, softer and stiffer contacts and another friction model, and marks the verdicts that
  change as fragile.
- **What to train next**: each kind of failure becomes the training setting to change (held
  pushes, foot friction, motor strength, command delay, loads, terrain), named for mjlab, Isaac
  Lab and legged_gym (`robots train-next`, the report and the app).
- **Sim versus real**: `robots real-log` puts your robot's log (CSV, NPZ or a ROS 2 MCAP bag)
  beside the same policy in simulation and says where they differ: how far behind their targets the
  motors run, how much each joint moves, where it sits, how often it steps.
- **Follow a training run**: `robots watch` tests every checkpoint a run writes and says which to
  keep (it is often not the last one), and `--tensorboard` puts robustness beside the reward curve.
- **Poke at it in the app**: side-by-side replays with the moment the two runs part pinned,
  one-click "what if" (harder, gentler, ice, a load), the push map, and *Play live*, where you
  drag the robot. `robots scoreboard` writes a page comparing every policy you checked.
- **Your own tests**: a few lines of Python make a disturbance, a technique wrapped around the
  policy or a fall rule, used everywhere ([sandbox](https://github.com/oney-erge/Creature-Lab/blob/main/docs/SANDBOX.md),
  [Colab notebook](https://github.com/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb)). `creature-lab mcp` lets an AI assistant run it all.

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/g1-two-policies.webp" width="720" alt="The Creature Lab app showing the 29-joint Unitree G1 twice, side by side, taking the same 400 N sideways shove at the same moment. The small-shove policy falls at 4.6 s and stays down; the strong-shove policy keeps walking. The panel says the strong-shove policy stayed on its feet." />
</p>

<p align="center"><sub>The same 400 N shove at the same moment under two G1 policies, trained alike except for how hard they were shoved. Across the 400 to 700 N shoves, 12 of 24 stay up with the strong-shove policy and 3 of 24 with the small-shove one. Unitree G1 model: Unitree Robotics, BSD 3-Clause. Simulation.</sub></p>

## An example from real runs

Two public Isaac Lab policies for the Unitree Go2
([IsaacLab-Quadruped-Tasks](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks), MIT), one
trained on flat ground and one on rough ground, on Unitree's own Go2 URDF: `init --isaaclab` wired
them with nothing written by hand. Rough-ground training made 3.3 and 5 cm stairs and a 24° ramp
pass (0/5 to 5/5, p = 0.01). It also made the robot fall to side shoves from 67 N that the flat
policy always stood, and fail when commands arrive 40 ms late (5/5 to 0/5, p = 0.01). The same
repository's height-scan policy, which sees the ground ahead, crossed stepping stones 2 cm apart in
5 of 5 runs where the blind one managed 3. A reward curve shows none of this.

## Limits

It is a simulation (MuJoCo, on the CPU), not the hardware: use it to compare policies and
conditions, and as a first screen before hardware, not as a guarantee that a real robot stands.
Control runs at 50 Hz. Motors are PD loops with torque limits and, when asked, a DC torque-speed
line (no friction, backlash or thermal model). More in
[Known issues](https://github.com/oney-erge/Creature-Lab/blob/main/docs/KNOWN_ISSUES.md).

## Documentation

| Guide | Use it for |
| --- | --- |
| [Getting started](https://github.com/oney-erge/Creature-Lab/blob/main/docs/GETTING_STARTED.md) | Install, a first result, your robot and policy, troubleshooting |
| [Walkthrough](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md) | Three ways in: the recorded crash test, the sample, your robot |
| [Robot check-up](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_CHECKUP.md) | The tests, how falls are explained, statistics, physics check, train next |
| [Save a failure as a test](https://github.com/oney-erge/Creature-Lab/blob/main/docs/REGRESSION_TESTS.md) | Regression tests, checkpoints, CI |
| [Robot packs](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_PACKS.md) | Isaac Lab, unitree_rl_gym, mjlab or any policy; the doctor |
| [Import a robot](https://github.com/oney-erge/Creature-Lab/blob/main/docs/IMPORT.md) | A URDF or MuJoCo model with no policy yet |
| [Follow a training run](https://github.com/oney-erge/Creature-Lab/blob/main/docs/FOLLOW_A_RUN.md) | Test every checkpoint a run writes, and pick one |
| [Browser app](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WEB_APP.md) · [Sandbox](https://github.com/oney-erge/Creature-Lab/blob/main/docs/SANDBOX.md) · [MCP](https://github.com/oney-erge/Creature-Lab/blob/main/docs/MCP.md) | The app, your own tests, AI assistants |
| [CLI reference](https://github.com/oney-erge/Creature-Lab/blob/main/docs/CLI_REFERENCE.md) · [All documentation](https://github.com/oney-erge/Creature-Lab/blob/main/docs/README.md) | Every command; everything else |

Creature Lab began as a workbench for designing modular robot creatures from JSON, and that is
still here (a zoo, a build editor, URDF and MJCF export, gait search):
[the classic lab](https://github.com/oney-erge/Creature-Lab/blob/main/docs/CLASSIC_LAB.md).

Apache-2.0. Built by [Oney Erge](https://oneyerge.com).
