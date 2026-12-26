# Bring your own robot and policy

A **robot pack** is a folder that lets Creature Lab shove *your* MuJoCo robot with *your* trained
policy, then explain each fall, exactly as it does for the built-in Microduck and Unitree G1.

No trained policy yet? `creature-lab robots import robot.urdf` writes a pack from a URDF or MuJoCo
model by itself, with a built-in policy that holds the robot's pose: see
[Your robot from its URDF or MuJoCo model](IMPORT.md).

```text
my-robot/
  robot.toml      how the policy talks to the robot (this page)
  robot.xml       the MuJoCo model (MJCF), with its meshes
  policy.onnx     your trained policy
```

## Try the example

[`examples/robot-pack/`](../examples/robot-pack) in the repository is a small two-legged robot with
a stand-still policy. It needs no download.

```bash
uv run creature-lab robots validate examples/robot-pack   # checks everything, walks it for 10 s
uv run creature-lab robots add examples/robot-pack        # remembers the folder
uv run creature-lab robots checkup stick-biped            # report.html with every fall explained
uv run creature-lab robots remove stick-biped             # forgets it; your files are untouched
```

Copy the folder, replace the model and the policy with yours, and edit `robot.toml`.
`validate` lists every problem in plain words; fix them and run it again.

### Trained with Isaac Lab

An Isaac Lab run keeps everything a pack needs in `params/env.yaml`. Point `init` at the folder
holding your robot's MuJoCo model (an imported URDF's folder works) and at the run:

```bash
uv run creature-lab robots import go2.urdf                       # prints the folder it wrote
uv run creature-lab robots init FOLDER --isaaclab logs/rsl_rl/go2_flat/2026-12-01_10-00-00 --force
uv run creature-lab robots validate FOLDER
```

It copies the run's policy into the folder (`exported/policy.onnx`, else `exported/policy.pt`,
else the newest `model_<iteration>.pt`, all read without PyTorch) and writes, from `env.yaml`: the
observation terms in order with their scales (`base_lin_vel`, `base_ang_vel`,
`projected_gravity`, the velocity command, `joint_pos_rel`, `joint_vel_rel`, `last_action`), the
action scale, the default pose and each actuator group's stiffness, damping and effort limit
(patterns such as `.*_thigh_joint` resolved joint by joint), the physics step, and a spawn height
at which the trained pose just stands. The joints are listed in **Isaac Lab's order, breadth first
through the robot's tree** (all hips, then all thighs, then all calves on a quadruped), which is
not the order a URDF lists them in; the doctor tries the other orders if the policy will not walk.
The model's position servos are driven as plain motors with the run's gains (`actuator = "pd"`).

Observation history (`history_length`, per term or for the group) and Isaac Lab's height scan
(its grid, offset and clip, read from the ray caster's settings) are wired too: a public Isaac Lab
Go2 policy with a 187-point height scan walked first time. What a pack cannot run yet is named
instead of guessed: observation terms from your own extension, history stacked by a custom policy
class (`history_length` in `agent.yaml`), learned actuator networks, and term modifiers. The app's
*Add your own robot*, under *A model and a trained policy*, takes the model and the run folder (or
a unitree_rl_gym deploy config) and does the same. A DCMotor's torque-speed curve and an actuator's delay are noted in the draft
(the check-up's late-command tests add delays).

A real example, from two public Isaac Lab runs of the Unitree Go2
([felipemohr/IsaacLab-Quadruped-Tasks](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks),
MIT: `go2_blind_flat` and `go2_blind_rough`) on Unitree's own Go2 URDF (unitree_rl_gym, BSD
3-Clause): `init --isaaclab` wired the flat policy with nothing written by hand, and it walked
4.6 m in the 10 s trial. Its rsl_rl checkpoint, read without PyTorch, gives its ONNX export's
actions to within 3e-6. The rough-ground policy added as a checkpoint, both checked up with
`--phases 16 --repeats 5`: rough-ground training made stairs of 3.3 and 5 cm and a 24° ramp pass
(0/5 to 5/5, p = 0.01 each), and also made it fall to side shoves from 67 N that the flat policy
always stood (16/16 to 11/16) and fail with commands 40 ms late (5/5 to 0/5, p = 0.01).

### Ramp slope and command delay

![Go2 passes out of 20 starts for each slope and command delay](assets/go2-slope-delay.png)

The two Go2 policies changed places on the 16° ramp.

With no delay in the commands, the Go2 passed all 20 trials with the rough-ground policy and
4 with the flat-ground policy. At 40 ms the flat-ground policy passed 9 trials and the
rough-ground policy failed all 20.

Counting falls alone can be misleading. At 20 ms the Go2 fell only once with the flat-ground
policy, but it also passed only once. At 40 ms it passed more often but fell 10 times.

The [example](../examples/ramp_delay.py) uses the same 20 starting poses throughout.
One walk starts from the nominal pose and 19 start with each joint up to 0.05 radians from
its nominal angle. The script checks the initial state of each pair.

Each walk lasts 10 s at a commanded speed of 0.5 m/s. To pass, the robot has to
finish beyond the end of the ramp without falling, stalling or leaving the lane over the ramp.
Level ground uses the same lane and finish line.

To reproduce the 1,600 simulated walks, use the [Go2 URDF](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/go2)
with its meshes and the [two Isaac Lab exports](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/tree/6d2f0b39c162330f9697db132238b64855cb6ae3/models).
From a checkout with the robots and import extras, set UNITREE and TASKS to the respective
repository folders. Use a new pack folder and an unused robot key. This run used MuJoCo 4.1.0
and ONNX Runtime 1.32.0 on the CPU.

```bash
creature-lab robots import "$UNITREE/resources/robots/go2/urdf/go2.urdf" --out pack --key go2 --no-check
cp "$TASKS/models/go2_blind_flat/exported/policy.onnx" pack/flat.onnx
cp "$TASKS/models/go2_blind_rough/exported/policy.onnx" pack/rough.onnx
creature-lab robots init pack --isaaclab "$TASKS/models/go2_blind_flat" --key go2 --policy flat.onnx --policy rough.onnx --force
creature-lab robots validate pack --trial
python examples/ramp_delay.py go2 flat rough --slopes 0 8 10 12 14 16 18 20 22 24 --delays 0 20 40 60 --repeats 20 --out paired.csv
```

### Trained with unitree_rl_gym (or legged_gym's deploy step)

unitree_rl_gym keeps everything a pack needs in its deploy config. One command drafts the pack
from it, reading `motion.pt` directly (no PyTorch, no export step):

```bash
uv run creature-lab robots init --deploy unitree_rl_gym/deploy/deploy_mujoco/configs/g1.yaml
uv run creature-lab robots validate unitree_rl_gym/resources/robots/g1_description
```

It takes the model from `xml_path` (the robot file `scene.xml` includes, since Creature Lab adds
its own floor), copies the policy from `policy_path` beside it, and writes the gains, default pose,
action scale, command and the observation layout `deploy_mujoco.py` builds (angular velocity,
gravity, command, joints, velocities, last action and a 0.8 s stride clock, chosen by `num_obs`).
Only the maker and license lines are left to fill in.

For the Unitree G1, H1 and H1-2 themselves there is nothing to draft: add your own policy file to
the built-in robot (`creature-lab robots checkpoint add unitree-g1 logs/.../motion.pt`) and your
saved tests run on it beside Unitree's.

### Start from your own files

Put your MuJoCo model and your policy in a folder and let Creature Lab draft the file:

```bash
uv run creature-lab robots init my-robot     # writes my-robot/robot.toml
uv run creature-lab robots validate my-robot
```

`init` reads what your files already say. From the model: the trunk (the body with the free
joint), the mass, the standing height, the physics step, whether the actuators are position servos,
and which sensors it has. From an ONNX policy's metadata (mjlab writes it, and so do Pollen
Robotics' policies): the joint order, the gains, the default pose, the action scales and the
observation layout. Anything it cannot know is left as `TODO` (who made the robot, its license,
the walking speed and stride), and `validate` warns until those are filled in. mjlab rounds the
numbers in its metadata to three decimals; if you need exact gains or scales, use the training
config's values.

In the [browser app](WEB_APP.md), **Add your own robot** (under the robot cards) does the same:
type the folder, press **Check it**, read what it found, then **Add**. An added robot gets a
**Your robot** badge, runs the same check-up, and **Remove from the list** forgets it again.

The folder stays where it is (nothing is copied), so edits to `robot.toml` or the policy are
picked up on the next run. Creature Lab writes one generated file, `checkup_scene.xml` (the model
plus a floor and lights), beside your model. Only add folders you trust: Creature Lab opens the
model and policy files in them.

## `robot.toml`

```toml
key = "my_robot"                 # lowercase letters, digits, underscores
title = "My robot"
maker = "Me"
summary = "A 1 m, 20 kg biped trained in my own simulator."
height_cm = 100
mass_kg = 20                     # sizes the default shoves and loads

model = "robot.xml"              # relative to this folder; must not contain a ground plane
trunk = "pelvis"                 # the body with the free joint; "upright" means this body's z axis up
physics_dt = 0.005               # seconds; must divide 0.02 (control runs at 50 Hz)
actuator = "pd"                  # "pd" or "position", see below
action_scale = 0.25              # target pose = default pose + action x action_scale
walk_command = 0.5               # forward speed the policy was trained for (0 to 1)
gait_period_s = 0.8              # seconds per stride; shoves are spread across one stride

[license]
notice = "Where the model and policy come from, and under what license."
credit = "One line printed on every report and video."
non_commercial = false

[joints]                         # every actuated joint, in the order the policy outputs actions
hip = { default = 0.0, kp = 80.0, kd = 2.5 }
knee = { default = 0.3, kp = 80.0, kd = 2.5 }

[[observation]]                  # the policy's input, in order
term = "base_ang_vel"
scale = 0.25
# ...more terms...

[[policies]]                     # one or more; a check-up runs every policy
key = "walk"
title = "My walking policy"
file = "policy.onnx"
gets_up = false                  # true if it stands back up after a fall
```

Optional: `action_clip`, `spawn_height_m` (when the model's own start height is wrong),
`[levels]` (`shoves_n`, `grips`, `payloads_kg`) and `[view]` (`camera_distance_m`,
`floor_tile_m`).

By default the shoves are fractions of body weight (15, 30, 45, 60 and 90 percent of `mass_kg`
times 9.81) and the carried loads are 10, 20 and 30 percent of `mass_kg`. For a 35 kg humanoid
that is about 52 to 310 N and 3.5 to 10 kg, close to the numbers chosen by hand for the G1. List
your own levels under `[levels]` if you want others.

### Observation terms

List the terms in the order your policy was trained on. `scale` is one number or one per entry.

| `term` | What it is | Numbers |
| --- | --- | --- |
| `base_ang_vel` | Trunk angular velocity in the trunk's own frame | 3 |
| `base_lin_vel` | Trunk velocity in the trunk's own frame | 3 |
| `projected_gravity` | Where "down" is in the trunk's frame | 3 |
| `command` | The walking command: forward speed first, then zeros (`size = 3` unless set) | `size` |
| `joint_pos` | Joint angles minus the default pose | one per joint |
| `joint_vel` | Joint velocities | one per joint |
| `last_action` | The policy's previous output | one per joint |
| `gait_phase` | `sin` and `cos` of a stride clock (`period_s` = seconds per stride) | 2 |
| `sensor` | A named MuJoCo sensor (`sensor = "imu_gyro"`) | the sensor's width |
| `height_scan` | Height of a body above the ground at each point of a grid that turns with the robot's heading (below) | one per point |

The policy's input size must equal the total. `validate` shows the layout and the two numbers when
they disagree.

A joint can also say its motor's top speed, `velocity_limit = 30` (rad/s), which the
torque-speed test and the hardware check use; `import` reads it from a URDF's
`<limit velocity>`, and `init --isaaclab` from the run's actuator groups.

Any term can also say how it was shaped in training: `history = N` stacks its last N control steps,
oldest first (the history starts filled with the first step, as Isaac Lab's and mjlab's do);
`offset` is subtracted and `clip = [low, high]` applied before the scale (Isaac Lab's height scan
subtracts 0.5 m and clips to ±1). The `command` term gives forward speed, sideways speed and turn
rate, in that order; they change over time in the check-up's command tests.

`height_scan` is what a policy trained on rough ground reads to see the ground ahead. It gives the
same numbers as mjlab's `height_scan` (a grid of rays cast straight down onto the ground only,
ordered with x changing fastest): the body's height minus the ground's height under each point,
capped at `max_distance_m`. `grid_m` is the grid's length along the heading and its width,
`spacing_m` the gap between points, and `body` the body it is centred on (the trunk when left out).
mjlab's G1 uses `grid_m = [1.6, 1.0]`, `spacing_m = 0.1` (187 points), `max_distance_m = 5.0` and
`scale = 0.2`.

When one policy reads a different list from the others, give that policy its own
`[[policies.observation]]` entries; the pack's `[[observation]]` list is used by every policy that
does not.

### Actions, torque and limits

The policy outputs one action per joint. The target pose is
`default + action x action_scale` (after an optional `action_clip`). A joint can set its own
`action_scale`, which replaces the pack's for that joint; the pack-level one may then be left out.

- **`actuator = "pd"`**: the model's actuators are plain motors and Creature Lab computes
  `torque = kp x (target - angle) - kd x velocity` at every physics step, with the `kp` and `kd`
  you list per joint. This is how Unitree's legged_gym-style policies are trained.
- **`actuator = "position"`**: the model's actuators are position servos that hold their own
  gains (MuJoCo `<position>`). The target is sent as the control.

"Torque limit" is what counts as 100 percent load in the report (the "motors ran out of torque"
test). It is read from the joint's `actuatorfrcrange`, or the actuator's `forcerange` or
`ctrlrange`; add `torque_limit = <N·m>` to a joint when the model has none.

### Policy files

- **`.onnx`**: one input (the observation, shape `[1, N]`) and one output (the action). Export
  from PyTorch with
  `torch.onnx.export(policy, torch.zeros(1, N), "policy.onnx", input_names=["obs"], output_names=["action"])`.
- **`.npz`**: a one-layer LSTM followed by a two-layer head with ELU, which is the shape of
  Unitree's G1 policy. The arrays are PyTorch's: `lstm_weight_ih_l0`, `lstm_weight_hh_l0`,
  `lstm_bias_ih_l0`, `lstm_bias_hh_l0`, `fc1_weight`, `fc1_bias`, `fc2_weight`, `fc2_bias`.

- **`.pt`**: a PyTorch file, read without PyTorch and without running anything in it: a
  TorchScript export (legged_gym's and unitree_rl_gym's `export_policy_as_jit`, Isaac Lab's
  `exported/policy.pt`, or any scripted `Sequential`), or an rsl_rl training checkpoint
  (`model_1500.pt`, from legged_gym, Isaac Lab or mjlab). Linear layers with ELU, ReLU, Tanh,
  LeakyReLU, SELU, Sigmoid or SiLU between them, an LSTM or GRU memory (any number of layers) and
  an observation normalizer are supported. A training checkpoint does not save its activation:
  ELU (rsl_rl's default) is assumed and `validate` says so.

A recurrent ONNX export runs when it carries its memory as inputs and outputs (Isaac Lab writes
`obs, h_in, c_in -> actions, h_out, c_out`). A straight `torch.onnx.export` of a recurrent
TorchScript policy keeps the LSTM but freezes its memory at zero: it may walk for a few seconds
and then fall, and nothing in `robot.toml` can fix that. `validate`, `checkpoint add` and the
doctor recognise such a file and say so; use the `.pt` itself. Policies that stack past
observations are not supported yet.

## When the robot falls in the trial walk

`validate` walks the robot for ten seconds with no shove, as long as the check-up's baseline. If it
falls, the pack is still usable
(a bad policy is a legitimate thing to check up), but the usual cause is a mismatch with training:

- the observation terms, their order or their scales differ from training;
- the default pose or the gains differ;
- the model differs from the one the policy was trained on (masses, friction, joint limits);
- the policy expects a different control or physics rate (only 50 Hz control is supported);
- a recurrent policy's memory was lost in export (see above: `validate` names it).

## The policy doctor: which setting is wrong?

```bash
uv run creature-lab robots doctor my-robot --policy my_checkpoint
```

It walks the robot as the pack says. If it falls or stalls, it walks it again with one suspected
mistake corrected at a time and says which single change makes it walk, with the line to change:

| Tried | What it corrects |
| --- | --- |
| `gravity_sign` | the sign of the `projected_gravity` observation |
| `joint_order` | the order of `[joints]`: the model's own, breadth-first through the model, left and right swapped |
| `action_scale_*` | every action scale by 0.5, 2, 0.25 or 4 |
| `joint_vel_scale_*` | the `joint_vel` observation's scale by 0.05 or 20 |
| `default_zero` | every default pose set to 0 |
| `gains_*` | every kp (and kd) by 0.5 or 2, for `actuator = "pd"` |

It suggests; it never edits your files. Each trial walks 5 s (`--seconds`), so a whole diagnosis
takes seconds. When two changes are needed, or the policy does not match the model, it says "no
single change" and what each attempt did. It only looks when the robot does not walk: a mistake
the policy shrugs off (a doubled action scale, on the G1's policy) is not found.
Tested on the Unitree G1: with each of a swapped joint order, flipped gravity, a wrong
joint-velocity scale and a six-times action scale injected into the correct pack, the doctor names
that mistake. Not tried: a control period other than 50 Hz (only 50 Hz is supported) and a quaternion
order (no pack term reads a quaternion).

## A reference trace

When the doctor cannot name it, record a few seconds where the policy was trained and compare:

```bash
uv run creature-lab robots validate my-robot --trace training_trace.npz --policy my_checkpoint
```

The trace is a NumPy `.npz` with one row per control step:

| Array | What it holds |
| --- | --- |
| `qpos`, `qvel` | the full state of this pack's model (its `nq` and `nv` numbers) |
| `obs` | the observation vector the policy was given |
| `action` | the raw action the policy returned |
| `command`, `target`, `joint_names`, `time` | optional: the command each step, the joint targets the actions became, the policy's joint order, the time |

The check rebuilds the observation from the recorded state and compares it with `obs`
term by term. It allows for older recordings where a sensor reading could be one physics
step behind. It also compares the policy's answer with `action` and the joint targets with
`default + action x scale`. It names the first term, joint or number that differs, with the
expected and measured values:
`observation term 5 (joint_vel), left_hip_pitch_joint: expected -1.478, got -29.56`.
`robots record-trace my-robot --out t.npz` writes a trace of a pack that already works, in this
format, to see one and to check the check. To record one in your training environment, dump those
arrays for a few seconds of a rollout of the trained policy: you need the environment's state, its
observation and the policy's output at each step, which every training framework can give.

`robots init my-robot --run logs/my-run` drafts `robot.toml` from a training run: it copies the
run's newest exported policy (`.onnx`, up to two folders down, else its newest `.pt`, such as
rsl_rl's `model_1500.pt`) into the pack folder and reads its metadata, as mjlab writes it.
For an Isaac Lab run, `--isaaclab RUN` reads its `params/env.yaml` (see above).

## What is checked

The same tests as for the built-in robots: shoves at five strengths at eight points of the stride,
slippery floors, and carried loads. The explanation of each fall (where the weight went relative
to the feet, how fast the feet slid, whether the motors ran out of torque) comes from the recorded
run, so it does not depend on which robot it is. There is no battery test for your robot.

The Unitree G1 itself is verified this way: a pack holding the G1's constants runs bit for bit
identically to the built-in G1 (tests `test_the_g1_as_a_pack_matches_the_built_in_adapter_exactly`).

## Limits

- Control runs at 50 Hz; `physics_dt` must divide 0.02.
- The trunk must carry the robot's free joint, and the model must not contain a ground plane.
- Every actuated joint is listed and driven by the policy. A policy that drives only some joints
  and holds the rest still is not supported yet.
- The browser app draws a model's visible meshes. A model with no meshes is drawn from its
  boxes, capsules, cylinders, spheres and ellipsoids (geom groups 0 to 2); a model that has both
  draws only the meshes, since published robots keep their collision shapes beside them.
