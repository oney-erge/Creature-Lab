# Robot check-up

Run a real, published robot with its real trained walking policy, shove it, make the floor
slippery, weaken the battery, and get a plain-language answer to *why it fell*.

```bash
uv sync --inexact --extra robots
uv run creature-lab robots checkup microduck
```

The [browser app](WEB_APP.md) shows the same results in 3D, puts a shove to both policies side by
side, and can start a check-up for you.

"Balance point vs feet" compares where the body is heading with the area the feet hold it up
from. That area is the hull of the foot contacts, or, for a mesh foot such as Microduck's, of the
part of the sole within 6 mm of the floor (MuJoCo reports a mesh touching at a few points
millimetres apart, which would make a flat foot look like a point).

The first run downloads the robot (14 to 40 MB, depending on the robot) after showing you its
license. It then runs
about fifty ten-second simulations per policy on the CPU (20 to 40 seconds), and writes a folder
containing `report.html`, a `checkup.json` per policy, and the saved runs behind every claim.
Add `--film` for a 1080p film of the same results (about 5 minutes to encode).

| Command | What it does |
| --- | --- |
| `creature-lab robots list` | The robots, their policies, and whether they are downloaded |
| `creature-lab robots fetch ROBOT` | Download a robot's files, verified against pinned SHA-256 hashes |
| `creature-lab robots checkup ROBOT` | Run every test, write the HTML report (`--film` for the video) |
| `creature-lab robots init FOLDER` | Draft `robot.toml` from your model and policy (see [Bring your own robot](ROBOT_PACKS.md)) |
| `creature-lab robots validate FOLDER` | Check your own robot and policy, then walk it for ten seconds |
| `creature-lab robots add FOLDER` / `remove ROBOT` | Add or forget your own robot (see [Bring your own robot](ROBOT_PACKS.md)) |
| `creature-lab robots physics-check RESULTS` | Rerun the saved runs under other physics settings; say which verdicts change |
| `creature-lab robots gait RESULTS` | How each foot walks: time down, step rate, clearance, slip, pattern |
| `creature-lab robots real-log LOG --robot R` | Your robot's log beside the simulation |
| `creature-lab robots scoreboard FOLDERS` | A page comparing every policy checked, with push maps |
| `creature-lab robots weakest ROBOT` | The smallest shove that topples it, by direction and moment: a push map and two tests |
| `creature-lab robots hardware RESULTS` | Ready for hardware? End stops, torque, heat, chatter, speed, landing force |
| `creature-lab robots train-next RESULTS` | What the failures suggest changing in training, with the setting in mjlab, Isaac Lab and legged_gym |
| `creature-lab robots film RESULTS` | Encode the film for an existing results folder |
| `creature-lab robots loop RESULTS` | The short side-by-side README loop (animated WebP) |

## The robots

| Robot | Policy | Where it comes from |
| --- | --- | --- |
| **Microduck** (25 cm, 14 servos; Pollen Robotics and Hugging Face) | `alpha_walking`: an earlier walk-only policy | [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies) |
| | `velstand`: Pollen's current walk + get-up policy | same repository |
| **Unitree G1** (1.3 m humanoid; leg joints only, arms held still) | `motion`: Unitree's pretrained walking policy | [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) |
| **Unitree G1, 29 joints** (1.3 m humanoid; every joint driven; the model as [mjlab](https://github.com/mujocolab/mjlab) trains it) | `standard`: mjlab's standard G1 recipe, trained with small random shoves; `shoved`: the same run trained further with shoves twice as strong. Both trained for Creature Lab, see [scripts/mjlab_g1](../scripts/mjlab_g1/README.md) | mjlab v1.6.0 (Apache-2.0); Unitree's model and meshes (BSD 3-Clause) |
| **Unitree H1** (1.8 m humanoid; 10 leg joints, upper body held still) | `motion`: Unitree's pretrained walking policy | same repository |
| **Unitree H1-2** (1.8 m humanoid; 12 leg joints, upper body held still) | `motion`: Unitree's pretrained walking policy | same repository |

Microduck is the robot Jensen Huang showed at GTC Berlin in October 2026. Creature Lab is not
affiliated with or endorsed by any of these companies; their names only say what was tested.

### Licenses

- **Microduck:** the code, model XML and policies are Apache-2.0, but the 3D mesh files are
  **CC BY-NC-SA 4.0**: non-commercial, share-alike, credit Pollen Robotics. Creature Lab never
  bundles them. `robots fetch` shows this notice and asks before downloading, and every film and
  report that shows the meshes carries the credit line. Treat pictures and videos made with the
  meshes as non-commercial.
- **Unitree G1 with 29 joints:** the model and meshes are Unitree's (BSD 3-Clause; the meshes are
  byte-identical to MuJoCo Menagerie's `unitree_g1`) as distributed with mjlab (Apache-2.0). The
  meshes are downloaded on first use from mjlab at a pinned commit; the model XML (mjlab's G1 task
  exported as it is simulated) and the two policies, which were trained for Creature Lab, ship with
  it, with both license texts beside them in `creature_lab/robots/data/packs/unitree_g1_29dof/`.
- **Unitree G1, H1 and H1-2:** BSD 3-Clause. The model is downloaded on first use. The policy
  weights are bundled as a small `.npz` converted from Unitree's `motion.pt` (checked against the
  original TorchScript outputs); the license text sits beside them in
  `creature_lab/robots/data/` (G1) and `creature_lab/robots/data/packs/<robot>/` (H1, H1-2).
  H1 and H1-2 are described by a bundled robot pack ([Bring your own robot](ROBOT_PACKS.md)): a
  `robot.toml` and the policy ship with Creature Lab, and only the model and meshes are downloaded.
- **Servo model:** Microduck's policies were trained against Rhoban's
  [BAM](https://github.com/Rhoban/bam) XL330 servo model (Apache-2.0). Creature Lab
  reimplements just those equations (`robots/actuator.py`); a test pins it to values produced by
  the BAM package.

Downloaded files live in `%LOCALAPPDATA%\creature-lab\robots` (Windows),
`~/Library/Caches/creature-lab/robots` (macOS) or `~/.cache/creature-lab/robots` (Linux).
Set `CREATURE_LAB_ROBOTS_DIR` to move them.

## In the editor

Open **Real robots: Microduck, Unitree G1** at the top of the build editor's panel (`uv run
creature-lab build`):

- **Show robot in 3D** swaps your creature for the real robot, drawn from its meshes.
- **Replay in 3D** plays any saved run of the newest check-up (baseline, the shoves that fell and
  the ones that did not, slippery floors) on that robot, with a camera that follows it.
- **Run robot check-up** starts a check-up in the background and opens its report when done.
- **Back to my creature** returns to the design you were editing.

The panel never accepts a license for you: if the robot is not downloaded yet it tells you to
run `creature-lab robots fetch ...` in a terminal, which shows the license first.

## What it tests

1. **Baseline walk.** Ten seconds forward at a fixed command.
2. **Shoves.** A sideways force on the trunk for 0.2 s, at several strengths. Each strength is
   tried **eight times, at eight points of the stride, alternating sides**, because whether a
   shove topples a walking robot depends on which foot is down when it lands. One lucky or
   unlucky timing would otherwise decide the result. Every second strength is also tried from
   the front (pushing the robot the way it walks) and from behind, at four points of the stride;
   these are kept apart from the side ladder (`direction_shoves` in `checkup.json`), so "never
   falls up to" and the report stay about the side shoves, and `robots compare` lists them by
   direction. For a shove it stays up through, `checkup.json` keeps the median time until its
   forward speed was back to 80% of its pre-shove pace and held for a second, and how many never
   got it back. A shove from any angle is `Scenario.push_angle_deg` (0 is the way it walks, 90 its
   left).
3. **Uneven ground.** Four short courses laid ahead of the robot, each at a few heights: stairs
   (four steps up, a landing, four down), a ramp up and over, rough ground of randomly raised
   tiles, and stepping stones over a pit. Every course is sized from the robot's height: for the
   1.34 m G1 the steps are 4, 8, 12 and 16 cm on 30 cm treads, the ramps 8°, 16° and 24°, the
   bumps up to 3, 5 and 8 cm and the gaps between 40 cm stones 5, 11 and 16 cm; the 25 cm
   Microduck meets the same shapes at a fifth of the size.
4. **Damage.** The motor that works hardest in the baseline walk (the highest 95th-percentile share
   of its torque limit; an ankle on most humanoids) limited to 60% and then 30% of its torque, and
   every command reaching the motors 20, 40 and 60 ms late. A weak motor that stays up can still
   cost distance: the table shows it beside the baseline.
5. **Conditions.** Floor grip at 0.5×, 0.3× and 0.15× normal; a weak battery (Microduck); a
   carried load (G1).
6. **Real sensors and motors.** Sensor noise at the levels Isaac Lab's and legged_gym's walking
   recipes train with (plus or minus 0.2 rad/s on the gyro with a small bias, 0.01 rad on joint
   angles, 1.5 rad/s on joint speeds, 0.05 on the gravity direction, 0.1 m/s on the trunk speed),
   then twice that; and motors that give less torque the faster they turn (a DC motor's line to
   zero at the top speed, as Isaac Lab's `DCMotor` computes it), with a mid-strength shove. The
   motor test needs the joints' top speeds (`velocity_limit`; the Unitree robots' come from
   Unitree's URDF, an imported URDF and an Isaac Lab run give theirs).
7. **Following commands.** Two seconds into a walk the command changes: turn left or right at
   0.5 rad/s while walking, step sideways at 60% of the walking speed, stop for three seconds and
   walk on, or speed up to 1.6 times the walking speed. Each run is scored on how much of it the
   robot did, measured from the trunk after a second to settle: it passes when it stays up and does
   at least half of what it was asked, the right way round (for the stop: under a quarter of its
   walking speed while told to stand, then back to half its pace). `robots try --maneuver
   turn_left` runs one.

A run **falls** when the trunk tilts past 60°. It **gets back up** if it is within about 26° of
upright for half a second afterwards.

## How it explains a fall

For the first fall in a run, `analysis.py` reads the recorded signals and names the one that
fits, always showing all of them:

| Cause | Evidence used |
| --- | --- |
| Pushed off balance | A shove just before the fall, and the **extrapolated centre of mass** (where the body is heading, `x + v/√(g/h)`) leaving the outline of the feet |
| Missed the stones | On stepping stones, a foot down in a gap between them (lower than 15% of the pit's depth) in the second before it started to tip |
| Caught a step | A foot pressing on the side or edge of a step, stone or tile (a contact whose surface leans more than 45° from flat) with at least a quarter of the body's weight, in the second before it started to tip |
| Too steep | On a ramp, a fall with nothing caught and nothing pushing |
| Weak motor | The weakened motor at 95% of its reduced limit for at least 30% of the 0.8 s before the fall |
| Late commands | Commands delayed, a floor with normal grip and no shove: what is left is the delay |
| Slipped | Median sliding speed of the touching points above 0.05 m/s in the 0.8 s before the fall |
| Servos saturated | Any servo at 95% of its torque limit for at least 30% of that window |
| Unclear | None of the above: the report says so instead of guessing |

The pass/fail table and the explanations come from the same saved runs, so each number can be
traced to a replayable scenario.

## Reading the result

The Microduck check-up shows the kind of finding this is for. The older walk-only policy tops
out at a 1 N shove: from 2 N up, most shoves leave it on the floor for good. Pollen's newer
policy falls a little more often, but never stays down, because it gets back up. On a very
slippery floor (0.15× grip) *both* fail, and the report says that no policy swap fixes that:
the feet need grip. Re-run it to see the current numbers on your machine.

## Train next

The report, the app and `creature-lab robots train-next RESULTS` turn each kind of failure into a
change to try in training, most basic first:

| It failed | Try in training | mjlab | Isaac Lab | legged_gym, unitree_rl_gym |
| --- | --- | --- | --- | --- |
| the plain walk | fix it first (the doctor), or train longer | | | |
| shoves | pushes held like the check-up's: forces up to a quarter past the one it fell to, held 0.1 to 0.3 s | an `mdp.apply_body_impulse` event (`force_range`, `duration_s`) | an interval event with `apply_external_force_torque`, cleared after the push | not built in (`max_push_vel_xy` only sets the speed) |
| a slippery floor | foot friction down to a little below the grip it fell at | `events["foot_friction"]` `ranges` | `events.physics_material` friction ranges | `domain_rand.friction_range` |
| a weak motor | torque limits down to a little below the share it failed at | an event with `dr.effort_limits` | an event that scales `effort_limit` | not built in |
| late commands | a random command delay 20 ms past the one it failed at | the actuator's `delay_min_lag`/`delay_max_lag` | `DelayedPDActuatorCfg` | not built in |
| a load | added trunk mass a quarter past the load it failed with | an event with `dr.body_mass` | `events.add_base_mass` | `domain_rand.added_mass_range` |
| stairs, ramps, rough ground, stones | a terrain curriculum, and a height scan to see the ground | the rough-terrain task, `height_scan` | `ROUGH_TERRAINS_CFG`, a height scanner | `mesh_type = 'trimesh'`, `measure_heights` |
| sensor noise | noise on every reading | `enable_corruption` and the terms' noise | `observations.policy.enable_corruption`, the terms' noise | `noise.add_noise`, `noise.noise_scales` |
| a shove it stands only with ideal motors | a DC motor model | `DcMotorActuatorCfg` | `DCMotorCfg` | not built in |
| turns, sidesteps, stops, speed-ups | wider command ranges, and some robots told to stand | `commands["twist"]` ranges and `rel_standing_envs` | `commands.base_velocity` ranges and `rel_standing_envs` | `commands.ranges` (standing still is not built in) |

The values are starting points. A shove here is a force held on the trunk for 0.2 s. The usual
training push sets the trunk's speed at once instead, and a policy trained only with those can
fall to a held push far smaller: Unitree's G1 policy was trained with pushes of up to 1.5 m/s and
starts to fall at a 100 N shove, about 0.6 m/s of the same body's speed. Train, check up the new
policy, and compare: the strength where it starts to fall should move up.

## Find the weakest point

```bash
uv run creature-lab robots weakest unitree-g1 --motors
```

The check-up's shoves are a ladder; `robots weakest` searches instead. For eight directions (every
45°) at four moments of the stride (eight from each side, the moments the check-up's side shoves
use), it halves the gap between a shove the robot stands and one that topples it until they are
within 4%: that is its limit there. The smallest limit is its weakest
point. It writes `push_map.svg` (a polar chart, the robot walking up the page, each wedge on the
side the shove comes from, the weakest in red) and `push_map.json`, and saves the weakest case as
two regression tests: 10% under the limit (`weakest_holds.test.json`: it stands; a checkpoint that
falls there regressed) and 10% over (`weakest_falls.test.json`: it falls; a checkpoint that stands
got stronger). Searched from the app, both also appear under its saved tests, to watch and to rerun
on any checkpoint. `--motors` also finds, for each motor, the least share of its torque the policy
can walk ten seconds with: the motor at the top is the one to oversize or protect. For Unitree's
G1 policy, about two minutes: its weakest point is 91 N from its left at one moment of the stride
(it stood 89 N there), while at another moment it takes 262 N from the same side; the knees need at
least 17 to 20% of their torque, the ankles 5%.

## How it walks

```bash
uv run creature-lab robots gait RESULTS
```

A policy can pass every test and still walk badly. From the plain walk, for each foot: the share of
the time on the ground, steps a second, how high it clears in swing, how fast it slides while
loaded, its peak force and when it lands within the first foot's stride, with the footfall pattern
(alternating steps, a trot, a pace, a bound, a limp). Three rules of thumb flag what is worth a
look: a foot clearing less than 2.5% of the robot's height (shuffling), sliding faster than 0.1 m/s
while loaded, or left and right differing by more than 20%. The report and the app show it.

## Sim versus real

```bash
uv run creature-lab robots export-log RUN_FOLDER --out template.csv   # the format, from a simulation
uv run creature-lab robots real-log my_robot.csv --robot my-robot --policy my_policy
uv run creature-lab robots real-log bag.mcap --robot my-robot --target-topic /joint_commands
```

Your robot's log goes beside the same policy in simulation, given the log's walking commands. It
needs `time` and `pos.<joint>`; with the asked angles (`target.<joint>`) it measures how far behind
them each motor runs, real against simulated. CSV and NPZ need nothing extra; a ROS 2 bag in MCAP
form needs `pip install "creature-lab[logs]"` (`sensor_msgs/JointState`, `Imu` and `Twist`). The
two are compared in what training can change, not frame by frame (a walk drifts out of phase): lag
behind targets, how much each joint moves, where it sits, the step rate. A log exported from a G1
simulated with 40 ms command delay is read as running 46 ms behind the plain simulation, with the
advice to check up with `--delay 40`.

## Ready for hardware?

```bash
uv run creature-lab robots hardware RESULTS
```

A policy that stays up in simulation can still be one you would not put on a robot. From a
check-up's runs of normal walking (the plain walk, the changes of command, the loads, sensors as
noisy as in training and floors with at least half their grip; shoves, rough ground, late commands
and weakened motors are left out), it reports the worst of each, where it happened, and a status by
a rule of thumb:

| Item | Check from | Risk from |
| --- | --- | --- |
| A joint at its end stop (within 2% of its range) | 1% of the run | 10% |
| A motor at 95% of its torque limit or more | 5% of the run | 20% |
| Motor heat: root-mean-square torque as a share of the limit | 45% | 65% |
| Chatter: root-mean-square change of torque share per 20 ms step | 12% | 25% |
| Time a joint turns above 90% of its motor's top speed (when known) | 1% of the run | 5% |
| Landing force of the hardest landings (the top 1% of the run), in body weights | 2.5 | 4 |

Speed and landing force are judged over time, not by one sample: a foot strike can spin a joint past
its motor's top speed, or spike the ground force, for a single 20 ms step. The peak is shown beside
the judged value.

It also reports the landing force when shoved or on rough ground, and the cost of transport
(mechanical power over weight times speed; lower is better), without a status. The report and the
app show the same. Unitree's G1 policy: nothing stands out, cost of transport 0.25. The 29-joint
G1's mjlab policy: worth a look (its right ankle at its torque limit 5% of the time carrying 10
kg, at 57% of it on average, torque chatter when speeding up), cost of transport 0.64. A joint's
top speed is checked when `robot.toml` gives `velocity_limit` (an Isaac Lab run gives it).

## Did a change make it more robust?

`robots compare` reads two saved check-ups (no simulator needed) and says, test by test, what got
better or worse:

```bash
uv run creature-lab robots compare outputs/checkup/old outputs/checkup/new --policy velstand
uv run creature-lab robots compare old new --fail-on-regression --json compare.json --markdown compare.md
```

Each argument is a folder holding `checkup.json`, or a results folder with policy folders inside
(choose one with `--policy`). A shove strength gets worse when more of its shoves end on the floor
(a shove that leaves the robot down counts 2, one it recovers from counts 1; `--tolerance N`
forgives small changes), and the table gives an exact test for the counts: 7 of 8 against 3 of 8
can be chance (p = 0.12), 12 of 24 against 3 of 24 is not (p = 0.01). A floor, battery, payload or
terrain test ends one of three ways, **walked**, **stalled** (still on its feet but no longer
getting anywhere) or **fell**, and gets worse when the ending does.

### Is the comparison fair?

A comparison says so when it is not. It is **inconclusive**, with the reason, when:

- the commanded speed differs, or the robot's model file does (a check-up records both);
- the control rate or physics step differs, the robot starts from another pose, or the two were
  judged by different versions of the rules (check-ups from this version record all three);
- the check-up was saved before this was recorded (rerun it, or compare it as it is with
  `--allow-legacy`);
- a case was run by only one side;
- a test ended worse but went farther than the other run's: a stalled robot that went 2.5 m and
  one that crawled 1 m are both hurt, so both measurements are shown and the verdict is left open;
- the weak-motor tests weakened a different motor on each side. A check-up of several policies
  weakens the first policy's hardest-working motor for all of them; `--weak-joint NAME` picks one.

Every random disturbance is seeded from the case itself (not the policy, the techniques or the
title), so each policy meets the same ones.

### Is it a real change, or chance?

A shove strength is eight shoves; a terrain, motor, floor or load test is one run. A difference of
one or two shoves, or one run that ended the other way, can be chance: the robot met the step or
the shove at another moment of its stride. Every changed shove row shows Fisher's exact test on the
two counts ("7/8 up before, 5/8 after; p = 0.57, within noise"), a change that rests on one run
each says so, and the summary ends with how many changes are beyond chance (p < 0.05).

To make every row a count that can be tested:

```bash
uv run creature-lab robots checkup unitree-g1-29dof --phases 16 --repeats 5 --out new
uv run creature-lab robots compare baseline new --alpha 0.05 --fail-on-regression
```

`--phases 16` shoves each strength sixteen times across the stride (front and back get half as
many). `--repeats 5` runs every terrain, motor, floor and load test five times, each repeat from a
slightly different start (every joint up to 0.05 rad off, seeded, so every policy gets the same
five starts); the nominal run comes first and is the one shown. With `--alpha 0.05`, `compare` only
calls a change better or worse when it is beyond chance: one within the noise counts as the same,
and one that rests on a single run each is inconclusive. Both check-ups need the same `--phases`
and `--repeats`. On the G1 (29 joints) this takes about two minutes per policy on a laptop CPU. A
noisy-gyro technique on that G1 changed ten rows of a plain comparison; with 16 phases and 5
repeats, two were beyond chance: the 300 N shove (16/16 up, then 11/16; p = 0.04) and the ankle at
30% strength (5/5 passed, then 0/5; p = 0.01).

### Is it the simulator?

A verdict from one simulator setting can belong to that setting: a foot that catches a step edge
with one contact stiffness may slide over it with another. `creature-lab robots physics-check
RESULTS` reruns every run a check-up saved (the baseline, an example of each shove strength that
held and one that failed, every terrain, motor, floor and load test) four more ways: the physics
step halved, MuJoCo's contact time constant 1.5 times longer (softer contacts) and 1.5 times
shorter (stiffer), and elliptic friction cones. A verdict that changes under any of them is marked
**fragile** (`--json` saves the table; `--fail-on-fragile` exits 1 for CI). On the G1 (29
joints), 31 of 41 verdicts held under all four; the 10 that did not are the borderline ones (a
shove at the strength where falls begin, commands 40 ms late, the slipperiest floor, the steepest
ramp). On an Isaac Lab Go2 policy, 32 of 38 held. A regression in a fragile case is worth a second
look before it blocks a release.

`--fail-on-regression` is for a training pipeline: it exits **0** for a pass, **1** when a fair
comparison found a test that got worse, **3** when the comparison is inconclusive, and **2** when
the results could not be read. The Markdown file is a table for a pull-request comment. A sketch
for a GitHub Actions step, after the new policy is trained:

```yaml
- run: uv run creature-lab robots checkup unitree-g1 --yes --out new
- run: uv run creature-lab robots compare baseline/unitree_g1 new/motion --fail-on-regression --markdown compare.md
```

`--yes` accepts the robot's license for you, so only use it where you have read it. A full check-up
runs on the CPU in a few minutes. Keep the baseline folder in your repository or a cache.

## A robustness card for your README

```bash
uv run creature-lab robots card outputs/checkup/microduck-20261110/velstand --out docs/robustness.svg
```

writes a self-contained SVG (the shove strengths as rows of coloured squares, the grip, battery and
payload tests, and the credit and "simulation, not hardware" line) and prints a one-sentence claim to
paste beside it, for example "never fell up to 1 N; never stayed on the floor up to 6 N. 21 of 48
simulated shoves ended standing...". It is built only from the saved results.

## Saved runs

Each run is a folder with `robot_run.json` (scenario, hash, versions, policy SHA-256) and
`states.npz` (50 Hz poses, velocities, servo load, contact outline, slide speed). Runs are
deterministic: the same files and versions give the same arrays. `RobotRun.read(folder)` loads
one for analysis or filming.

## Honest limits

- **It is a simulation, not the hardware.** The Microduck policies were trained against a
  different simulator (MuJoCo Warp on a GPU); Creature Lab runs them in CPU MuJoCo through a
  reimplemented servo model. Our walking speed is below the commanded speed, and absolute
  results differ from Pollen's own. Use the comparisons between policies and conditions, not
  the absolute numbers.
- **Shove forces are applied at the trunk for 0.2 s.** They are a standard test, not a model of
  any real person's push.
- **The courses are boxes.** Steps have sharp edges and the same grip as the floor, and the robot
  walks straight at them with the same command it walks with on the flat. A policy that never saw
  stairs in training is expected to trip; the courses show where, and whether another policy does
  better.
- **G1:** only the 12 leg joints are driven; the arms hang in a fixed pose, and the policy has no
  get-up behaviour.
- **Rendering** needs OpenGL. On a headless Linux machine set `MUJOCO_GL=egl` (or `osmesa`).
  The check-up itself and the HTML report need no graphics.
- The editor's 3D robot view and replay are unit-tested and were drawn once in a headless
  browser; the buttons have not had a walkthrough in a GPU browser.

## Adding another robot

Add a `RobotInfo` to `robots/catalog.py` with a pinned manifest in `robots/data/`
(`url` pinned to a commit, `sha256`, `bytes` for every file), a `MujocoRobot` subclass that wires
observations and actuators, and a test that the manifest is pinned. Prefer permissive licenses;
never bundle files whose license is more restrictive than this repository's.

Hash the upstream bytes (`git show <commit>:<path>`), not a Windows checkout: a checkout may
convert line endings in text files, and the downloader will then refuse the genuine file.
Read the policy's training configuration for its observation layout (Microduck's policies take
projected gravity, not the raw accelerometer) and compare a short run against the authors' own
reference script before trusting results.
