<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-logo.svg" width="96" height="96" alt="Creature Lab logo" />
</p>

<h1 align="center">Creature Lab</h1>

<p align="center"><strong>Turn a robot's fall into a regression test.</strong><br />Save the shove that made a simulated robot fall and try it again when you change its controller.</p>

<p align="center">
  <a href="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/Creature-Lab/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/creature-lab/"><img src="https://img.shields.io/pypi/v/creature-lab" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20to%203.14-blue" alt="Python 3.11 to 3.14" />
  <a href="https://github.com/oney-erge/Creature-Lab/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license" /></a>
  <a href="https://colab.research.google.com/github/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the sandbox notebook in Colab" /></a>
</p>

<p align="center">
  <a href="https://youtu.be/NGshQr28xy0"><img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/creature-lab-demo.webp" width="800" alt="The Creature Lab app: a Unitree G1 humanoid takes a 150 N shove mid-stride and falls in slow motion while the side panel explains why. One click on 'A gentler shove' runs it again, and the two runs play side by side: at 100 N it keeps walking." /></a>
</p>

<p align="center"><a href="https://oneyerge.com/Creature-Lab/"><strong>Try the recorded demo</strong></a> · <a href="https://youtu.be/NGshQr28xy0">Watch the video</a></p>

In the online demo, select **Play the crash test**. The same humanoid takes the same 400 N
sideways shove under two different controllers. One falls and the other keeps walking.
**Open the measurements** shows the numbers behind the replay.

<a id="quick-start"></a>

## Run your first test

With Python 3.11 to 3.14 installed, open PowerShell on Windows or Terminal on macOS or Linux.

```bash
pip install "creature-lab[app]"
creature-lab
```

Keep the terminal open and select **Try the sample test** in the browser. The sample robot comes
with the package and runs on the CPU. Its first controller keeps it standing through a 12 N
shove. The second controller falls under the same shove, so the app reports **Regression**.
Select **Watch Leaning checkpoint** to replay the fall.

The terminal command `creature-lab robots sample` runs the same test and saves it to
`outputs/sample/shove.test.json`. With uv, `uvx --python 3.12 --from "creature-lab[app]" creature-lab`
opens the app in its own environment. From a Git checkout, run `.\run.bat` on Windows,
`./run.command` on macOS or `./run.sh` on Linux. [Walkthrough](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md)

## Testing a Walking Policy

A walking robot is usually controlled by a trained policy, a neural network that reads the sensors
and sets the joint angles many times a second. Each training run produces new versions of it (i.e.
checkpoints), and a new checkpoint is often better in some situations and worse in others, which the
training reward does not show. Before a policy goes on a robot one needs to know which shoves,
floors and terrains it cannot survive, why it falls, whether it follows the commands, whether it
stresses the motors and what to change in the training.

Creature Lab runs the old and the new policy through the same cases in a physics simulator (MuJoCo)
and gives the answers with the data behind them:

- it runs on a laptop CPU, and a full check-up of a humanoid takes under a minute for each policy;
- every fall is explained from the recorded data, such as where the weight went relative to the feet;
- the case that broke is kept as a small file and rerun on the next checkpoint, locally or in CI
  (the automated tests that run on each code change).

One of my biggest research interests is the intersection of physics and AI, and I may build
modular robotic parts in the future. I am slowly putting together a sandbox to simulate physical
systems and the AI that controls them. Creature Lab is the part of it that tests that AI against
physics: shoves, slopes, weak motors, late commands, etc. The other parts are
[Agent Gymnasium](https://github.com/oney-erge/AgentGymnasium) (LLM agents that build, simulate and
improve physical designs) and [Text2Model Forge](https://github.com/oney-erge/text2model-forge) (3D
models from text or reference images), and I hope they will come together into a better
understanding of AI and physics.

## Bringing Your Policy

| You trained with | One command | Then |
| --- | --- | --- |
| **unitree_rl_gym**, for a G1, H1 or H1-2 | `creature-lab robots checkpoint add unitree-g1 logs/.../policy_1.pt` | your policy beside Unitree's |
| **unitree_rl_gym**, your own robot | `creature-lab robots init --deploy deploy/deploy_mujoco/configs/my_robot.yaml` | `robots validate`, `robots add` |
| **Isaac Lab** (rsl_rl) | `creature-lab robots init FOLDER --isaaclab logs/rsl_rl/<experiment>/<date>` | FOLDER holds your robot's MuJoCo model (`robots import` makes one from a URDF) |
| **mjlab**, for the G1 | `creature-lab robots checkpoint add unitree-g1-29dof logs/.../<run>.onnx` | your policy beside two mjlab G1 policies |
| **mjlab**, your own robot | `creature-lab robots init FOLDER --run logs/rsl_rl/<experiment>/<run>` | reads the export's metadata |
| Anything else | a MuJoCo model, an `.onnx` or `.pt` policy and a short `robot.toml` | [Robot packs](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_PACKS.md) |
| No policy yet | `creature-lab robots import robot.urdf` (URDF, xacro or MJCF) | it holds its pose: shoves, loads, motor sizing |

PyTorch files (TorchScript exports and training checkpoints such as `model_1500.pt`) are read
without installing PyTorch. The settings are read from the files that the training framework wrote,
such as what the policy observes, the motor gains, the default pose and the joint order. Policies
that look at the terrain ahead (Isaac Lab's height scan) or at their past observations are
supported too, and the app does the same from *Add your own robot*. If an exported policy does not
walk, `creature-lab robots doctor` names the setting that is wrong, and `robots validate` catches an
ONNX export whose memory was lost.

## What It Does

- Fall explanations: where the weight went relative to the feet, how fast the feet slid, a toe
  caught on a step, a motor at its limit, etc.
- Commands: each check-up asks the robot to turn, step sideways, stop and walk on and speed up, and
  reports how much of each it did.
- Weakest point: `robots weakest` searches for the smallest shove that topples the policy from eight
  directions, draws a push map and keeps that case as two tests. It can also find the motor that the
  robot can least afford to lose.
- Gait: time on the ground, step rate, foot clearance and slip for each foot, and the footfall
  pattern (e.g. a trot or a limp).
- Realistic sensors and motors: sensor noise at training levels and motors that give less torque the
  faster they turn.
- Hardware readiness: joints at their end stops, motors at their torque limit, motor heat, chatter,
  landing force and energy use during normal walking (`robots hardware`).
- Sim versus real: `robots real-log` puts your robot's log (CSV, NPZ or a ROS 2 MCAP bag) next to
  the same policy in simulation and shows where they differ.
- Regression tests: `robots save-test` keeps a fall as a file and `robots test` reruns it on any
  checkpoint (exit 0 pass, 1 regression, 3 inconclusive). A [reusable GitHub Action](https://github.com/oney-erge/Creature-Lab/blob/main/examples/ci/robot-regression-action.yml)
  adds a summary and a badge to a pull request.
- Fair comparisons: if the model, speed, timing or start pose differ, the comparison is reported as
  inconclusive with the reason. Additionally, each change carries its p-value and
  `compare --alpha 0.05` counts only the changes that are beyond chance.
- Simulator sensitivity: `robots physics-check` repeats the cases with different physics settings
  and marks the results that change as fragile. For one saved test, use `robots test` with
  `--check-physics`.
- Training advice: each kind of failure points to the training setting to change in mjlab, Isaac Lab
  or legged_gym (`robots train-next`).
- Training runs: `robots watch` tests every checkpoint of a run and says which one to keep, which is
  often not the last one. Also, `--tensorboard` puts the results next to the reward curve.
- Browser app: side by side replays, one click "what if" and *Play live*, where you can drag the
  robot around. `robots scoreboard` writes a page that compares the policies you checked.
- Your own tests: a few lines of Python add a disturbance or a change around the policy (see the
  [sandbox](https://github.com/oney-erge/Creature-Lab/blob/main/docs/SANDBOX.md) and the
  [Colab notebook](https://github.com/oney-erge/Creature-Lab/blob/main/examples/sandbox.ipynb)).
  AI assistants can run it all through `creature-lab mcp`.

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/Creature-Lab/main/docs/assets/g1-two-policies.webp" width="720" alt="The Creature Lab app showing the 29-joint Unitree G1 twice, side by side, taking the same 400 N sideways shove at the same moment. The small-shove policy falls at 4.6 s and stays down; the strong-shove policy keeps walking. The panel says the strong-shove policy stayed on its feet." />
</p>

<p align="center"><sub>The same 400 N shove at the same moment on two G1 policies, which were trained the same way except for how hard they were shoved in training. From 400 to 700 N, the strong-shove policy stays up in 12 of 24 shoves and the small-shove one in 3 of 24. Unitree G1 model: Unitree Robotics, BSD 3-Clause. Simulation.</sub></p>

## An Example with Isaac Lab Policies

Two public Isaac Lab policies for the Unitree Go2 were tested, one trained on flat ground and one on
rough ground ([IsaacLab-Quadruped-Tasks](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks),
MIT). Both were set up from their training runs without writing any settings by hand. The rough
ground training made the robot climb stairs and a steep ramp that the flat policy could not.
However, it also made the robot fall to side shoves that the flat policy always survived and fail
when the commands arrive 40 ms late. Therefore, a policy that looks better in training can be worse
in other situations, which is hard to see from the reward alone.

## Limits

Note that this is a simulation. It is useful to compare policies and conditions and as a first check
before the hardware, and a policy that passes here can still fall on a real floor. The motors are
modeled with their gains, torque limits and speed limits (no friction or backlash), the policy runs
at 50 Hz and the real log comparison has not been checked against a log from a physical robot yet.
More in [Known issues](https://github.com/oney-erge/Creature-Lab/blob/main/docs/KNOWN_ISSUES.md).

The robot models, meshes and policies belong to their makers, keep their own licenses and are
provided as they are, with no claim or warranty from Creature Lab. Creature Lab is not affiliated with
or endorsed by any of them, and its results describe simulations, not real robots and not safety. The
details are in the
[third-party notices and disclaimer](https://github.com/oney-erge/Creature-Lab/blob/main/THIRD_PARTY_NOTICES.md).

## Documentation

| Guide | Use it for |
| --- | --- |
| [Getting started](https://github.com/oney-erge/Creature-Lab/blob/main/docs/GETTING_STARTED.md) | Install, a first result, your robot and policy, troubleshooting |
| [Walkthrough](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md) | Three ways in: the recorded crash test, the sample, your robot |
| [Robot check-up](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_CHECKUP.md) | The tests, how falls are explained, statistics, physics check, training advice |
| [Save a failure as a test](https://github.com/oney-erge/Creature-Lab/blob/main/docs/REGRESSION_TESTS.md) | Regression tests, checkpoints, CI |
| [Robot packs](https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_PACKS.md) | Isaac Lab, unitree_rl_gym, mjlab or any policy; the doctor |
| [Import a robot](https://github.com/oney-erge/Creature-Lab/blob/main/docs/IMPORT.md) | A URDF or MuJoCo model with no policy yet |
| [Follow a training run](https://github.com/oney-erge/Creature-Lab/blob/main/docs/FOLLOW_A_RUN.md) | Test every checkpoint a run writes, and pick one |
| [Browser app](https://github.com/oney-erge/Creature-Lab/blob/main/docs/WEB_APP.md) · [Sandbox](https://github.com/oney-erge/Creature-Lab/blob/main/docs/SANDBOX.md) · [MCP](https://github.com/oney-erge/Creature-Lab/blob/main/docs/MCP.md) | The app, your own tests, AI assistants |
| [CLI reference](https://github.com/oney-erge/Creature-Lab/blob/main/docs/CLI_REFERENCE.md) · [All documentation](https://github.com/oney-erge/Creature-Lab/blob/main/docs/README.md) | Every command; everything else |

Creature Lab started as a workbench for designing modular robot creatures from JSON and that is
still here (a zoo, a build editor, URDF and MJCF export, gait search), see
[the classic lab](https://github.com/oney-erge/Creature-Lab/blob/main/docs/CLASSIC_LAB.md). Hope it
helps.

Apache-2.0. Built by [Oney Erge](https://oneyerge.com).
