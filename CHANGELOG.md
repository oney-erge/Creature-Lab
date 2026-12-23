# Changelog

## Unreleased

- **Check-ups run several tests at a time**, on half the logical processors (at most 8). The
  results are byte for byte the ones a single worker gives. `--workers N` on `robots checkup`,
  `weakest` and `physics-check`, or `CREATURE_LAB_WORKERS`, sets the number; in Python,
  `run_checkup(..., workers=8)`.
- **Each run costs less.** Contacts are measured once per step instead of three times, an ONNX policy
  runs on one thread (a thread per core used to wait in a busy loop), a robot's files are read and
  checked once per check-up, and saved simulation results no longer wait for the disk.
- **The progress of a check-up in the app** counts every test. Terrain, weak motors and late
  commands were missing from the total, so the bar reached 99% early.
- **Setup recovers from a failed lock write.** When the disk is full or the folder is read-only,
  the Windows launcher now reports that error and lets go of its lock, instead of leaving it open
  and saying another setup is running. It also refuses to delete an incomplete environment that
  is, or contains, a link to another folder.
- **MCP setup for Claude Desktop, Cursor and VS Code** asks for Python 3.12, as the Claude Code
  command already did, so it no longer fails where `uvx` picks an older Python.
- **The GitHub Action** installs the Creature Lab version of the tag you use it at. Its default
  had stayed at 0.9.0.

## 0.9.1 (2026-12-12)

What was merged after 0.9.0, before the Product Hunt launch.

- **Gear pairs import.** A MuJoCo model whose joint is turned through a gear (a motor on a drive
  joint, an equality tying the driven joint to it) now imports: the motored joint is driven and only
  the follower is left to the model. Stanford's ToddlerBot (54 cm, 3.45 kg) was refused before; it
  now imports with 35 joints and stands. Its hands touch its hips in the model's home pose, which
  loads one shoulder; that is still to look at.
- **Third-party notices and disclaimer** (`THIRD_PARTY_NOTICES.md`, also in the package): what
  Creature Lab bundles and downloads from others, under which license and with which changes; that it
  makes no claim or warranty for those files, is not affiliated with their makers, and shows simulations,
  not real robots or safety.
- **A real robot's log with gaps.** `robots real-log` pairs only the readings both sides have: a joint
  with too few paired angles is listed as missing instead of skewing its offset and range, a gyro or
  target with gaps is left out of the numbers it would spoil, and a log with no usable joint says so.
- **README.** It leads with the recorded demo and the local sample, and links the new video
  (youtu.be/NGshQr28xy0) instead of the earlier tour.
- **Dependencies.** filelock 4.3.0 in the lock file (a security update).

## 0.9.0 (2026-12-08)

Bring a policy from the framework you train in, learn what to train next, and tell a real change
from chance or from the simulator. From three rounds of testing with roboticist personas and real
robot files (Unitree's unitree_rl_gym, two public Isaac Lab runs): the hard part of bringing a
policy was getting it in, a check-up stopped at why it fell instead of what to train next, and a
comparison called changes that were within the noise. 0.9.0 also carries the fixes prepared as
0.8.1, which was not published (below).

- **PyTorch policies, read without PyTorch.** A `.pt` (a TorchScript export from legged_gym,
  unitree_rl_gym or Isaac Lab, or an rsl_rl training checkpoint such as `model_1500.pt`) runs in
  numpy: linear layers with their activations, an LSTM or GRU memory and an observation
  normalizer. The file is read, never run (no name in its pickle is ever looked up). Unitree's
  own G1 `motion.pt` gives exactly the actions of the policy Creature Lab ships.
- **Your policy on the built-in Unitree G1.** `robots checkpoint add unitree-g1 motion.pt` (and the
  app's *Add a checkpoint*) now works for the G1, as it already did for the H1, H1-2 and the
  29-joint G1; a file of the wrong shape is refused with the sizes.
- **A unitree_rl_gym deploy config drafts the whole pack.** `robots init --deploy
  deploy/deploy_mujoco/configs/g1.yaml` reads the model, policy, gains, default pose, scales and
  observation layout. `init` picks the robot file a scene includes (a scene's floor failed
  validation), and `--run` uses a run's newest `.pt` when it exports nothing.
- **ONNX exports that lose their memory are caught.** A straight `torch.onnx.export` of a recurrent
  policy freezes its LSTM's memory: it walks for a few seconds and falls. `validate`,
  `checkpoint add` and the doctor now name it, and a recurrent export that carries its memory
  (`obs, h_in, c_in -> actions, h_out, c_out`, as Isaac Lab writes) runs. `validate`'s trial walk
  is ten seconds, as long as the check-up's baseline (two seconds let that policy through).
- **Train next.** The report, the app (under the check-up, with a framework picker) and
  `robots train-next RESULTS` turn each kind of failure into a change to try in training (bigger
  pushes, slipperier floors, weaker motors, command delays, loads, terrain), with a starting value
  and the setting in mjlab, Isaac Lab and legged_gym. `run_checkup` (MCP) returns it too.
- **Real change or chance.** Every changed row of a comparison carries Fisher's exact test ("p =
  0.47, within noise"), a change that rests on one run each says so, and the summary counts the
  changes beyond chance. `checkup --phases N` shoves each strength N times; `--repeats N` runs every
  terrain, motor, floor and load test N times from slightly different starts (seeded, the same for
  every policy); `compare --alpha 0.05` calls only changes beyond chance.
- **Isaac Lab runs.** `robots init FOLDER --isaaclab RUN` reads the run's `params/env.yaml`: the
  observation terms and scales, the action scale, the default pose and each actuator group's
  gains and limits (joint patterns resolved), the physics step, and Isaac Lab's breadth-first joint
  order; it copies the run's policy beside the model and sets a spawn height for the trained pose.
  What a pack cannot run (custom terms, observation history, actuator networks) is named. With
  `actuator = "pd"`, a model's position servos are driven as motors. A checkpoint inside a run
  takes its activation from `params/agent.yaml`, and `torch.save`'s state dicts with metadata are
  read. Checked on two public Isaac Lab Go2 runs: the flat policy walked first time.
- **Is it the simulator?** `robots physics-check RESULTS` reruns every saved run of a check-up
  with the physics step halved, softer and stiffer contacts and elliptic friction cones, and marks
  the verdicts that change as fragile (`--json`, `--fail-on-fragile`). On the G1 (29 joints), 10
  of 41 verdicts were fragile, all at the edge of what the policy survives. A scenario's
  `physics` setting is new; a scenario that does not use it hashes as before.
- **Does it do what it is told?** Every check-up of a walking policy now asks it to turn left and
  right, step sideways both ways, stop and walk on, and speed up (`Scenario.maneuver`; the command
  each step is recorded), and scores how much of each it did. Compare, the report, the app (a
  *Following commands* group) and Train next (wider command ranges) use it; `robots try
  --maneuver`. Unitree's G1 and H1 policies follow turns at 87 to 94%; the 29-joint G1's mjlab
  policies at 13 to 39%.
- **The weakest point.** `robots weakest ROBOT` searches eight directions and four moments of the
  stride (eight from each side) for the smallest shove that topples the policy, draws a push-recovery map
  (`push_map.svg`), saves the weakest case as two regression tests, and with `--motors` finds the
  least share of each motor's torque it can walk with.
- **Ready for hardware?** `robots hardware RESULTS`, the report and the app judge a check-up's
  runs of normal walking: joints at their end stops, motors at their torque limit, motor heat,
  chatter, joint speed against the motor's top speed (`velocity_limit`, which an Isaac Lab run
  gives), landing force (runs now record the ground's force), and the cost of transport.
- **Policies that see and remember.** A pack's observation terms take `history` (Isaac Lab's and
  mjlab's observation history), `offset` and `clip`; `init --isaaclab` wires Isaac Lab's height
  scan from the ray caster's settings. A public Isaac Lab Go2 policy with a 187-point height scan
  walked first time and crossed stepping stones the blind one could not.
- **The app takes a training run.** *Add your own robot*, *A model and a trained policy*: the model
  and an Isaac Lab run folder or a unitree_rl_gym deploy config.
- **Robustness where people look.** `robots watch --tensorboard DIR` writes each checkpoint's pass
  rate and cases as TensorBoard scalars (written without TensorBoard; real TensorBoard reads
  them). A reusable GitHub Action, `oney-erge/Creature-Lab/actions/robot-test`, runs a saved test
  on a pull request's checkpoint. The MCP server gains `find_weakest_point` and `hardware_check`.
- **How it walks.** `robots gait`, the report and the app: each foot's time on the ground, step
  rate, swing clearance, slip and peak force, left-right symmetry and the footfall pattern. Runs
  record each foot's force, slip and height, and the angles the policy asked for.
- **Real sensors and motors.** Check-ups add sensor noise at training levels (and twice it) and,
  where the motors' top speeds are known, a DC torque-speed line with a mid-strength shove
  (`Scenario.sensor_noise`, `motor_curve`). The Unitree packs carry Unitree's own speed limits;
  `import` reads a URDF's. Train next covers both.
- **Sim versus real.** `robots real-log LOG --robot R` compares a robot's log (CSV, NPZ, or a ROS 2
  MCAP bag with the new `logs` extra) with the same policy in simulation: motor lag, how much each
  joint moves, where it sits, step rate. `robots export-log` writes the format from a simulation.
- **Weakest point in the app**, and **a public scoreboard page** (`robots scoreboard`), which the
  online demo now builds with push maps. A search from the app adds its two tests to the saved
  tests, named "Just under its weakest point" and "Just over its weakest point (it falls)".
- **From a walkthrough of 0.9.0 in Chrome, on a fresh install.** A command test says how much of
  the command the robot did ("Partly · Did 39% of what it was asked"), not a distance or "Stuck",
  in the app and the report. Joint speed and landing force are judged over the run, so a single
  20 ms spike at a foot strike no longer flags a risk (the peak is still shown); runs with a
  weakened motor are left out of the hardware check, as documented. A fall long after a shove no
  longer reads "nothing pushed the robot". The checkpoint name box takes plain words, and a file
  named like the robot's own policy (Unitree's `motion.pt`) is numbered instead of refused. A
  small robot's weakest point and push map keep a decimal ("6.2 N, it stood 6.0 N") and its map is
  drawn to its own scale. The demo's links wrap on a phone, and it no longer asks for a missing
  file. Side by side, a long outcome ("Pushed over, stayed down") no longer covers the robot's name.
- **MCP tools refuse arguments they do not know** (a misspelt one was silently dropped).
- **Credits.** The README, the media notes, the demo's licenses file and the scoreboard say the robot
  models belong to their makers, what was changed (renders, the G1 policy converted to NumPy, nothing
  in the model files) and that Creature Lab is not affiliated with or endorsed by them.
- **`robots watch`** follows a run's rsl_rl checkpoints (`model_N.pt`) when it exports no ONNX.
- **Smaller things.** `creature-lab --version`; `robots try --json` for scripts and notebooks;
  `--help` leads with the app and the robots; robot names in errors are spelled as commands take
  them; an unknown policy is no longer printed in quotes; a check-up says where its results show
  in the app; a standing reference reads "It stayed on its feet." (it said "went -0.0 m"); the
  sample no longer calls itself the stick biped; a newly added robot's camera is framed once its
  size is known (it could start inside the robot); the online demo says what a policy is and how
  hard its shove is, with a link to the 1-minute tour.

### Prepared as 0.8.1 (not published separately)

Fixes from an exploratory test of 0.8.0 in Chrome: a first-time visitor, a normal user and one
who does not know what they are doing, on an empty robot cache.

- **The first minute.** A first visit leads with what Creature Lab is for and *Try the sample
  test* (it was at the bottom of the robot list, off-screen), shows the sample's progress where you
  clicked, and when it is done says what it did and its verdict above the replay. *Run check-up*
  is shown only for a robot that is downloaded.
- **A policy that only stands** (`walks = false` in a pack) gets a standing check: shoves, loads
  and weak motors, judged by staying up. The sample's stand-still policy was checked as a walker
  ("Floor grip at 0.15x: 2% of normal distance - Pass").
- **Checkpoints stay with their robot.** A folder being checked or a model being imported that
  shares a listed robot's key no longer gets that robot's checkpoints (importing a model named
  like the sample failed on the sample's leaning checkpoint). Import picks a free key among added
  robots too, and the check says when a pack's key is already in the list instead of "ready to
  add". The sample robot is now `sample_biped` (it shared `stick_biped` with the README's example
  pack); a sample added by 0.8.0 is moved over.
- **The right robot's job.** While one robot's check-up runs, another robot's page says which
  robot is busy instead of showing that job as its own (its Stop button stopped the other one).
  The progress sits in the header and names the robot; it no longer covers the 3D view's buttons.
- **Plain words.** Saved tests name policies by their titles; the saved reference says what it
  did ("It fell 4.6 s into the run"); the next run defaults to the other policy; *Copy for a pull
  request* says Copied. A file that is not a test says so (it showed a validator dump), a test
  from a newer version names its unknown fields, a pasted link is explained, a lost server is
  named instead of "Failed to fetch", a link to an unknown robot says so, and old error messages
  clear when you move on (and can be dismissed). On a phone the robot's name no longer hides
  under the outcome badge.

Then a second round, as personas: a junior roboticist bringing a URDF, a senior bringing a
trained mjlab policy, an enthusiast who wants to see something.

- **The doctor reads the policy's own record.** mjlab writes the joint order, action scales and
  default pose into the ONNX file; `robots doctor` and `robots validate` now compare the pack
  with it and name the exact difference ("every action scale is 4 times the policy's"). A scale
  4x too big had been diagnosed as 2x, the single change that walked farthest.
- **URDF slips are not fatal.** A joint with no `<limit>` (legal, and common in exports) was
  refused with an internal "torque_limit must be greater than 0"; it is now assumed like the
  other joints when holding the pose says nothing about the motors, and said so. A link with no
  `<inertial>` is named (it has no mass here).
- **Names.** `robots init --run` names an mjlab export by its run ("Chart policy (run
  2026-12-06 23:54)"), not its file name; an imported robot's maker is "Imported from FILE";
  "The holds its pose has no get-up behaviour" and "Check up your My quadruped" read properly; a
  robot that only stands is not promised slippery floors nor offered walking rules; saving a new
  pose says to run the check-up again; a checkpoint added to a robot is the next "Run on".

## 0.8.0 (2026-12-07)

- **A real training run, followed.** mjlab's G1 recipe, the one the bundled `standard` policy came
  from, trained again with the same mjlab and seed on another GPU, and every 50th iteration tested
  by `robots watch`: none of the 31 checkpoints matches `standard`, and the last is worse than
  iteration 1400 (a motor at 30% of its strength passes, fails, passes and fails again as training
  goes on). The run is in [`examples/watch/mjlab-g1-retrain`](examples/watch/mjlab-g1-retrain/README.md)
  and in the online demo under *Checkpoints over training*: an exported demo now carries each
  robot's followed runs and charts. The chart shows the baseline first, labels checkpoints by their
  step, outlines the one to keep and says so in words; it stays readable at 31 checkpoints.
- **Ask at import what you have.** *Add your own robot* first asks whether you have a model with no
  policy yet (a standing check, or a holding check for an arm), a model and a trained policy (a
  robot pack, shoved while it walks), or a new policy for a robot already in the list (a
  checkpoint), and says which check fits.
- **What makes a rerun the same test.** Every run records its control rate, physics step and a hash
  of its starting pose; check-ups and saved tests keep them with the version of the rules that
  judge a run. A comparison or a test rerun that differs in any of them is *inconclusive* and says
  which (a changed default pose in `robot.toml`, for example). Files saved before are checked on
  what they have. Tests saved by this version have fields 0.7 cannot read.
- **A link to watch the case.** `robots save-test --view URL` (and the assistant tool) keeps where
  anyone can watch the case; the result, its Markdown block and the app's saved-test card show it.
  A demo link can name a case by robot, policy and shove strength,
  `#/robots/ROBOT/case/POLICY/NEWTONS/compare`, so it opens the right run after the demo is
  rebuilt. The checked-in G1 test links to its case in the online demo.

## 0.7.1 (2026-12-07)

- **Why it fell, in plain words.** Each run is labelled *Foot slid, stayed down*, *Pushed over, back
  up in 1.2 s* or *Stopped moving at 0.7 m* in the run list, on the replay and side by side; the
  explanation's heading names the reading. When no one cause shows, the label is the outcome alone.
- **The sample tells the truth.** Its leaning checkpoint used to fall over by itself at 0.9 s, a
  second before the shove. It now stands on its own and falls to the shove, which is 12 N (the
  stand-still policy holds up to 16 N; the leaning one falls from 10 N), and a test checks that
  story. A saved test's two runs are each other's twin, so the sample's replay offers **See both side
  by side** with the moment they part pinned.
- **Keyboard, less motion, no colour needed.** Space or K plays and pauses the replay and the arrow
  keys move a second, wherever the focus is not already using the key. With reduced motion set,
  animations stop as well as transitions. The second run's line is dashed, a get-up mark dotted
  and a fell-and-got-up dot half filled, so none is told apart by colour alone.
  `scripts/app_access_smoke.py` (a new CI job) does the first minute in a real browser by keyboard
  only, with reduced motion and checks the colour-free cues; `scripts/demo_smoke.py` plays the demo
  from the keyboard and checks it with reduced motion.
- **The app no longer dies on a Linux computer with no display.** MuJoCo's default way to draw (a
  GLFW window) aborts the whole process there the first time it draws, and the app draws a
  thumbnail for every run. Creature Lab now picks OSMesa or EGL before MuJoCo loads when one is
  installed (`MUJOCO_GL` you set is left alone), and otherwise skips pictures instead of drawing.
  Found by the new browser check on CI.
- **One walkthrough.** [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) goes from the recorded crash
  test to the sample to your own robot; the README, the docs index and the demo link to it.
- **A saved test holds across systems.** The robot's fingerprint ignores line endings in a text
  model file, so a test saved from a Windows checkout (CRLF) matches the same robot installed from
  the package (LF); before, it was inconclusive with "not the one this test was made with". That
  message, and the comparison's, now show both hashes. `examples/regression/g1-shove-400N.test.json`
  carries the package's hash (it had a Windows checkout's).
- **Install on Python 3.12 with uvx.** Every `uvx` command in the docs, the app and the CI example
  asks for `--python 3.12`: uv otherwise picks the newest Python, 3.15, for which onnxruntime has
  no packages yet, and the install fails. With pip, use Python 3.11 to 3.14.

## 0.7.0 (2026-12-06)

- **Changed, and it can break a CI job.** `robots compare --fail-on-regression` now exits **3**
  (inconclusive) when either check-up was saved by an older version, because those files do not
  record what makes a comparison fair (the commanded speed, the model, the weakened motor). Rerun
  the old check-up with this version, or compare it as it is with `--allow-legacy`. A different
  speed, model or weakened motor between two check-ups is also exit 3 now (it used to read "No
  change"). Exit 1 still means a fair comparison found a test that got worse; 2 is still an error.
- **The first minute, finished.** *Try the sample test* in the app (one click from a fresh install);
  the timeline pins the first moment two runs part; the explanation says which numbers were
  *measured* and which is *our reading*; *Checkpoints over training* in the app; the notebook has
  a section on saving a fall as a test. A browser with no WebGL used to show a blank page: it now
  shows a note in place of the 3D view. `scripts/demo_smoke.py` checks the demo at desktop width,
  phone width and with WebGL off, and `.github/workflows/release-smoke.yml` installs the published
  package on three systems and checks they agree.
- **Smaller polish.** A saved test's robot check follows the model file only (a tidied
  `robot.toml` in a release no longer turns tests inconclusive); a checkpoint whose file moved or
  was overwritten says so with the fix (`robots checkpoint list` flags it too); `robots sample
  --forget` removes the sample robot and its checkpoint (and leaves a Stick biped you added
  yourself); the doctor says when several values of one setting walk; the app hides *Add a
  checkpoint* on robots that cannot take one and can remove a saved test; `examples/regression/`
  has the demo's 400 N case as a test.

- **A comparison you can trust** (Phase 8.1). `robots compare` now says when it is not fair.
  - **Inputs recorded.** `checkup.json` is schema 2: it keeps the commanded speed, a hash of the
    model, the simulator version and the motor the weak-motor tests weakened. A comparison of
    different speeds or models is `inconclusive` and says why; before it read "No change".
    A schema 1 file compares only with `--allow-legacy`.
  - **Three endings.** A test ends walked, stalled or fell. A stalled robot used to read as
    "walked" (the baseline) or "fell" (a floor test).
  - **Same disturbances for every policy.** Random plug-ins are seeded from the case (a new
    `Scenario.seed`), not from the policy or the title; saved scenarios without one behave as
    before. A check-up of several policies weakens the same motor in each (`--weak-joint` picks it).
  - **Honest where it cannot decide.** A test that ended worse but went farther is
    `inconclusive`, with both distances. Shove rows carry an exact test (p-value).
  - **CI.** `--fail-on-regression` exits 0 (pass), 1 (regression), 3 (inconclusive); 2 stays an error.
- **Save a failure as a test** (Phase 8.2). `robots save-test RUN` keeps the exact case, a pass rule
  (`stays_up`, `walks`, `recovers_speed`) and what the run did in a small JSON file;
  `robots test FILE --policy X [--against Y]` reruns it on any policy, and `robots checkpoint add`
  brings a policy file of yours. Results: pass, fixed, fail, regression, still failing, or
  inconclusive when the robot's model differs. Exit 0/1/3, a job summary, a README badge, a CI
  example (`examples/ci/robot-regression.yml`) and three assistant tools. See docs/REGRESSION_TESTS.md.
- **A sample you can run now.** `creature-lab robots sample` shoves the Stick biped that ships in
  the package, saves the run as a test and reruns it on a leaning checkpoint (a regression), with
  nothing to download; about a second.
- **Follow a training run** (Phase 8.5). `creature-lab robots watch RUN --robot R --against BASELINE`
  adds each exported checkpoint to the robot as it appears, runs it through a short suite on the
  CPU (a nominal walk, side shoves across the stride, a weakened motor, a slippery floor, and your
  saved tests) and writes `history.json`, `report.md` and `history.svg`: every case across
  checkpoints, where one first got worse, and which checkpoint to keep. On the G1 a checkpoint
  takes about five seconds. Each case that got worse is saved as a regression test in
  `regressions/`. See docs/FOLLOW_A_RUN.md.
- **The policy doctor** (Phase 8.4). `creature-lab robots doctor ROBOT` walks a pack, and if it
  does not walk, walks it again with one suspected mistake corrected at a time (gravity sign,
  joint order, action scale, joint-velocity scale, default pose, gains) and names the one change
  that works, with the line to change. On the real G1 it names each of four injected mistakes.
  `robots validate --trace FILE` compares a trace recorded where the policy was trained, term by
  term; `robots record-trace` writes one; `robots init --run FOLDER` drafts a pack from a training
  run's exported policy. See docs/ROBOT_PACKS.md.
- **Shoves from any direction.** A scenario has a shove angle (`push_angle_deg`; 0 is the way the
  robot walks). The check-up adds front and back shoves at every second strength, drawn in the
  app and the films. `shove` rows keep the median time for the speed to come back.

## 0.6.0 (2026-12-06)

- **Your robot from its URDF or MuJoCo model, with no trained policy.**
  `creature-lab robots import robot.urdf` (or a xacro file, or a MuJoCo model) writes a robot pack
  and adds it.
  - **What it reads:** torque limits and joint ranges from the file, meshes from wherever the ROS
    package keeps them (ASCII STL converted; Collada with the new `import` extra, which the `app`
    extra includes).
  - **What it decides:** whether the robot stands on the floor or is bolted down (an arm), and an
    arm's tip.
  - **What it holds:** a position servo on every joint, holding the default pose through a new
    built-in `hold` policy.
  - **What it assumes, out loud:** every value the file does not give (a torque limit, the servo
    gains, a URDF's default pose) is printed and listed in `robot.toml`'s new `[imported]` table.
  - **Tested on:** the Unitree Go2 (URDF and MuJoCo), G1 and H1, the Franka Panda, the UR5e and the
    Unitree Z1. See docs/IMPORT.md.
- **A check-up for a robot that holds still**: shoves while standing, a weakened motor and loads.
  Terrain, late commands and slippery floors need a walk, so they are left out. Its verdicts say
  "Stood still on its feet", not "kept walking".
- **The holding check for an arm** (`robots checkup` on a robot with `base = "fixed"`): its pose
  held with loads at its tip from 10% to 100% of its own mass, then a weakened motor. It says what
  gives first: a motor out of torque, or servos too soft for the load.
- **Motor sizing for any robot**: `robots torques ROBOT [--load KG]`. For an arm it is exact
  statics: the torque each joint needs in its default pose and in the worst of 500 poses, and the
  heaviest load each joint can hold. For a robot on legs, what each motor pushes while it stands.
  MuJoCo Menagerie's Franka Panda holds 10.6 kg at its hand in its home pose; with its rated 3 kg,
  the worst pose asks 95% of joint 2's torque.
- **The app's *Add your own robot*** takes a URDF or MuJoCo model as well as a robot pack, and shows
  what was assumed.
- **The assistant (MCP)** gets `import_robot` and `robot_torques`; `run_checkup` runs an arm's
  holding check.
- **Robot packs:** a policy can be `builtin = "hold"` instead of a file, `base = "fixed"` with a
  `tip` for an arm, and a scenario's load goes up to 2000 kg (it was 50).
- **Fixed:** a weakened motor on a robot with position servos (the 29-joint G1) reported more than
  100% of its torque. The torque now read is what reaches the joint after its limit.
- **Play live in the app.** *Play live* runs a robot in MuJoCo in real time on this computer.
  - **Push:** drag any part of it to push it, or push it from a side at a chosen strength.
  - **Pose:** a slider per joint, each with a bar for how hard its motor works; joints move at a
    servo's speed, and a walking policy steps aside while you pose and takes over again on request.
  - **The world:** a load on its trunk or an arm's tip, gravity (Moon, Mars, Earth or up to twice
    Earth's) and floor grip, all while it runs.
  - **Save a pose:** *Save this pose as its default* writes an imported robot's `robot.toml`.

  Arms come to the app here: an arm's page is live play, with its motor sizing following the
  load slider.
- **Draft a robot from its documents.** An assistant (MCP `draft_template`, `draft_robot`) or a
  JSON file (`robots draft`) describes the robot from its datasheets and drawings: parts as
  shapes with masses, joints with ranges, torques and speeds, and a source for every number.
  Creature Lab writes the URDF, imports it and lists what has no source and what it assumed.
  - **`check_robot` / `robots check`** says what does not add up: parts overlapping at rest, a
    motor that cannot hold the default pose, a total mass far from the documents', and whether
    it stands.
  - **`show_robot` / `robots picture`** draws it, to compare with the drawings.

  See docs/DRAFT_A_ROBOT.md.
- Roadmap: Phase 7 (your robot, today: import, live play, documents to robot, training) in
  docs/project/GRAND_PLAN.md.

## 0.5.0 (2026-12-06)

- **The sandbox: your own disturbances, techniques and fall rules.** A few lines of Python in an
  ordinary file (`creature_lab.sandbox`): a *disturbance* acts on the world every step (push any
  body, change gravity or friction), a *technique* wraps the policy (filters, sensor noise, a
  balance reflex), a *fall rule* adds evidence to every explanation. They work in the new
  `robots try` (one test, explained, in about a second), in every test of
  `robots checkup --disturb/--technique` (so `robots compare` measures a fix), in the app's What if
  menu, in Python and in notebooks. Six examples ship: `moon`, `gust`, `random_kicks`,
  `sensor_noise`, `smooth_actions` and the `fall_direction` rule ("Fell: to its left"). Plug-ins
  load from folders you add (`robots plugins add|remove|list|new`), `CREATURE_LAB_PLUGINS` and
  `creature_lab.plugins` entry points; runs record each one's settings, source and file hash, and a
  scenario without plug-ins keeps its old hash. See docs/SANDBOX.md.
- **`creature-lab mcp`: Creature Lab for AI assistants.** Claude, Cursor or VS Code can list
  robots and plug-ins, shove a robot and read why it fell, run and compare check-ups and write a
  plug-in, over the Model Context Protocol (`mcp` extra). A robot's license is only accepted after
  the person agrees. See docs/MCP.md.
- **A Colab notebook** (`examples/sandbox.ipynb`, badge in the README): shove a robot, write a
  five-line balance reflex that survives twice the shove, and prove it with a check-up, with
  nothing to install.
- **A shove timed after the end of a run** no longer breaks the explanation (it never happened, and
  the verdict no longer mentions it). A What if run is now validated as a whole scenario.
- **The sandbox in the app.** Under **What if**: *Your own shove* (how hard, which way, when;
  up to twice the check-up's strongest) and the loaded plug-ins, each with a ⚙ button to change
  its settings before it runs. **Prove a fix** runs the whole check-up with a technique and says
  which tests got better or worse than the plain check-up, which stays the main view; it also
  lists the loaded plug-ins and reloads them after you save a file. **Share this result** opens
  the robustness card as an SVG and copies a sentence and a README line.
- **Try it online**: a recorded demo of the G1, the 29-joint G1 and the H1 check-ups at
  https://oneyerge.com/Creature-Lab/, built by `.github/workflows/demo.yml` on each release. An
  export now carries `LICENSES.txt` (each robot's credit, notice and license text), linked from
  the page.
- The designer's sliders show their units (m, kg, rad, Hz).
- **On MuJoCo the designer says when a packaged gait stalls.** Without PyBullet (Windows, by
  default) the humanoid's gait, tuned on PyBullet, drifted 0.07 m backwards and the run read
  "Moved -0.07 m". It now reads "Went 0.07 m backwards and stayed upright", with "Gait: tuned on
  PyBullet" first in the evidence (the hexapod's gets it too). A search of about 10,000 open-loop
  gaits found no MuJoCo walk for the humanoid that stays up; see docs/KNOWN_ISSUES.md.
- The recorded demo's banner is styled again: a missing brace in the stylesheet had nested its
  rules inside the screen-reader-only rule since 0.4.0, so it showed as plain text.
- `robots compare` no longer crashes on Windows when its output is piped or redirected (it
  printed an arrow that cp1252 cannot encode).
- The timeline no longer starts a moment before 0 s (a frame's timestamp could come before the
  clock started, and the browser logged a negative width).
- Roadmap: Phase 6 (sandbox, assistants and reach) in docs/project/GRAND_PLAN.md.

Found by a user test of the app (G1, 29-joint G1 and H1 check-ups, the designer, side by side,
a phone and a laptop screen):

- **A shove that knocks a robot over on a normal floor is blamed on the shove**, not on the feet
  sliding as it went. The 29-joint G1's 550 N fall read "the feet slid on the floor" with the
  balance point 103.5 cm outside its feet; it now says the shove did it and that the feet slid
  (median 0.09 m/s). On a slippery floor, or with the balance point still over the feet, sliding
  stays the cause.
- **The classic editor no longer crashes when both G1s have check-ups.** It took the newest folder
  whose name *starts* with the robot's key, so the 12-joint G1 read the 29-joint G1's runs ("no
  policy 'shoved'"); the Unitree H1 and H1-2 had the same clash. Folders now match by the robot
  their `checkup.json` names.
- **History in number order**: 50 N before 300 N, 4 cm steps before 16 cm, a 0.15x grip before
  0.3x (the names were sorted as text). The filters show how many runs each holds and leave out an
  outcome no run had ("Got up" for a policy that never gets up).
- **A designed creature's replay starts where it has landed.** It is placed about a metre up, so
  every replay began (and looped) with it out of view above the camera; the timeline still shows
  the drop.
- **The clock stops at the end of a run** ("5.0 s / 5.0 s", not "5.7 s / 5.0 s") while the last
  frame is held before the loop, and so does the playhead.
- **Stop check-up looks like a button** (it was the browser's plain grey bar, as if disabled).
- **The 3D legend no longer runs under the credit line** in the side-by-side view, and on a phone
  it is hidden (it covered the robot) and the credit stays clear of the view buttons.
- The add-robot check reads "Trial walk (stand)", not "Trial Walk (Stand)"; `robots try --side`
  says which way the shove pushes (toward the robot's left or right).
- **The check-up runs again after a fresh `pip install` or `uvx`.** Those pick the newest MuJoCo,
  and MuJoCo 4.1 removed the `solmix` contact setting, so every check-up stopped at its first
  terrain test with `AttributeError: 'mujoco._specs.MjsGeom' object has no attribute 'solmix'`.
  A clone started with `run.sh` was unaffected (uv.lock held MuJoCo 4.0.1). Terrain boxes now copy
  the floor's contact settings that the installed MuJoCo has, and a test checks that every box
  touches the robot like the floor does. MuJoCo is capped below 4.2 until the tests have run on it,
  and uv.lock moves to 4.1.0, so the tests run on what new users get.
- **A weekly run tests the newest releases** of every dependency, and the newest MuJoCo past the
  cap, so a breaking release shows up there before users install it.

## 0.4.2 (2026-11-12)

Found by running the app end to end from a fresh `pip install`.

- **Stuck is not a pass.** A run that stays on its feet but stops making headway (its last two
  seconds cover under a quarter of its best two) is now "Stuck", not "Pass". The G1 pressed
  against the foot of the 16° and 24° ramps for eight seconds and both counted as passes, and the
  panel said it "walked 0.7 m up a ramp" it never reached. The sentence now says where it
  stopped ("Stopped at the foot of the 24° ramp after 0.7 m"), the run reads amber, and the list
  says Stuck. A policy whose own walk goes nowhere (the example pack's stand-still policy) is
  judged on falls alone. Saved check-ups are shown by the same rule; their saved reports are not
  rewritten.
- **A robot with two policies opens on a shove they disagree on**, shown on the one that fell, so
  the panel reads "Yes, for this shove" with the other one beside it. The 29-joint G1 opened on a
  550 N shove both policies fell at.
- **The designer's resting preview is on the floor.** It was the creature's first physics step, a
  metre in the air: the 3D view showed only its shadow, with the legs cut off at the top.
- **Downloads try a dropped connection again** (three tries per file). One reset connection among
  a robot's 22 or 55 files failed the whole download; a download that still fails says the files
  already fetched are kept.
- **Robots show a picture before they are downloaded.** Every card on a first visit was a blank
  tile. The Unitree robots (BSD 3-Clause) ship a small picture; the Microduck's meshes are
  non-commercial, so it has none until it is downloaded.
- A "what if" beside its original names the new shove ("What if: 100 N shove, gentler than the
  150 N original"), and a pack's trial walk that did not move reads "0.00 m", not "-0.00 m".

## 0.4.1 (2026-11-12)

- **`pip install creature-lab` starts again.** With no extras, `creature-lab --help` stopped on
  `No module named 'numpy'`: the robots commands load `robots/pack.py`, which imported numpy at
  the top and through `robots/types.py`. numpy is now loaded only where a height scan is built,
  and the 50 Hz control rate lives in `robots/catalog.py`. 0.4.0's release check caught this and
  it was never published to PyPI; 0.4.1 carries everything listed under 0.4.0. CI now installs
  the wheel with no extras and runs `creature-lab --help`, and a test imports the CLI with every
  optional package blocked.

## 0.4.0 (2026-11-11, not published)

- **Robots with more than two policies.** Each run now lists the same test under every other
  policy, and the app opens on the one whose outcome differs most (a walk beside a fall); the
  "another policy" panel lets you pick another. Before, a run was paired only when exactly one
  other policy had the same test, so a robot with three policies had no comparisons at all.
- README clip `docs/assets/g1-terrain.gif`: the 29-joint G1 tripping on 4 cm stairs and missing a
  stepping stone, with the panel naming the cause. `scripts/media` records it (`g1stairs`,
  `g1stones`) and composes it (`compose_app.py terrain`, and `site_terrain` for the site card);
  the recorder now waits for a robot's first run before opening another, which had let the
  featured run replace the chosen one.
- **Uneven ground.** The check-up now walks every robot over four short courses, each at a few
  heights: stairs (up four steps, along a landing, down four), a ramp up and over, rough ground of
  randomly raised tiles, and stepping stones over a pit. Each is sized from the robot's height (for
  the G1: steps of 4 to 16 cm, ramps of 8° to 24°, bumps up to 8 cm, gaps up to 16 cm). Every run
  now records the force on the sides and edges of the ground and the lowest point touching it, so a
  fall can be explained as a foot that caught a step, a foot that missed the stones, or a slope too
  steep, with the numbers shown. The app draws the courses in 3D, puts the foot outline and the
  balance point on the ground under the robot, and lists the runs as "Uneven ground"; the report
  and `robots compare` include them. Flat-floor runs are unchanged, and runs saved before this read
  as before.
- **Damage tests.** The check-up limits the motor that works hardest in the baseline walk to 60%
  and 30% of its torque, and delays every command by 20, 40 and 60 ms. A fall is explained as a
  weak motor at its limit, or as late commands on a floor with normal grip; a run that stays up
  says what it walked with. On the 29-joint G1 the small-shove policy limps 0.8 m on a right ankle
  at 30% (4.1 m healthy) and falls with 40 ms delays; the strong-shove policy walks 2.7 m and
  keeps its feet at 40 ms.
- **Robot packs can read the ground ahead.** A new observation term, `height_scan`, gives the same
  numbers as mjlab's height scan (the body's height above the ground on a grid that turns with the
  robot), and a policy can have its own observation list when it reads something the others do not.
- The report says why each condition failed, and `robots compare` lists the tests in the check-up's
  order. In the app, opening another run of the same robot carries the camera along to where the
  new run starts, keeping its angle and zoom.

- **A recorded demo for a web site.** `creature-lab app --export-static DIR` writes the app and the
  saved check-ups of the robots you choose as plain files (`--robot`, repeatable; Microduck's
  non-commercial meshes only with `--include-non-commercial`). The same page runs in *static
  mode*: library, 3D replay, timeline, side-by-side view and explanations read recorded files, with
  a banner saying it is a recording and how to run the real app, and without the buttons that need
  a server. The exporter calls the app's own endpoints in-process, so the files are exactly what the
  live app serves; paths are relative (a `/demo/` folder works); and it refuses to write into a
  folder that is not empty or an earlier export.
- **A third Unitree G1: all 29 joints, with two policies trained for Creature Lab.** Both were
  trained with mjlab's own G1 recipe (1500 iterations, same seed); the second spent its last 600
  iterations against shoves twice as strong. The check-up shows what that bought: at 400 N the
  small-shove policy stays up in 3 of 8 shoves and the strong-shove policy in 7 of 8 (550 N: 0 vs 3,
  700 N: 0 vs 2), it also walks on a floor with 0.15x grip, and nothing got worse. The model is
  mjlab's G1 task exported as it is simulated (checked against mjlab on 24 model properties); the
  meshes download from mjlab at a pinned commit and are byte-identical to MuJoCo Menagerie's
  `unitree_g1`. The training recipe and tools are in `scripts/mjlab_g1/`. README clip:
  `docs/assets/g1-two-policies.gif`.
- **Every shove can be watched under both policies.** A check-up of a robot with two policies now
  also runs each saved shove under the other policy, at the same strength, side and moment
  (`checkup.add_twins`), so the app's side-by-side view has a twin for every shove, not only for the
  ones that happened to be saved first.
- Running a bundled robot first makes sure it is downloaded and its pack files are current, so a
  run never uses a policy file left by an older version.
- **Two more robots: Unitree H1 and H1-2**, with Unitree's own pretrained walking policies (BSD
  3-Clause). They are the first robots described entirely by a bundled robot pack: a `robot.toml`
  and the converted policy ship in the package (`creature_lab/robots/data/packs/`), and `robots
  fetch` downloads only the model and meshes, verified against pinned hashes, then copies the pack
  files beside them. The policies are Unitree's `motion.pt` converted to `.npz`; the NumPy forward
  pass matches the original TorchScript to about 1e-6. Both walk 4.4 to 4.6 m in 10 s, and a full
  check-up takes about 35 to 45 s on a laptop. No robot-specific code was needed: the check-up,
  report, film and the app treat them like any other robot. `RobotInfo.pack` marks pack-driven
  robots and `catalog.builtin_robots()` lists the ones that ship with Creature Lab.
- **Shove, improve and export what you design.** In the app's *Build your own*, **Test shoves**
  kicks a designed creature sideways from each side at rising strength (0.2 to 5 m/s, also stated
  in newtons for 0.2 s) and says how far it stays up; **Improve it** tries about 30 small changes to
  the sliders and offers one only if it stays up through more shoves (or equally many and walks
  clearly farther), re-measured on the full ladder beside the original, with the walking trade-off
  shown (on the quadruped it went from holding 2 m/s to 5 m/s at the cost of walking half as far);
  **Take it with you** downloads the creature as JSON, a MuJoCo model or a URDF.
  `POST /api/creatures/{id}/shove`, `/improve` and `GET /api/creatures/{id}/export/{json|mjcf|urdf}`.
- **Bring your own robot and policy.** A robot pack is a folder with a `robot.toml`, a MuJoCo model
  and a trained policy (`.onnx`, or the `.npz` LSTM form of Unitree's G1 policy). `robots validate`
  checks it and says each mistake in plain words (observation length against the policy's input,
  missing joints, a ground plane in the model, a missing torque limit, and more) and walks the
  robot for two seconds; `robots add` and `robots remove` keep a list of added folders; every
  check-up command and the app then treat it like Microduck or the G1, with shoves and loads scaled
  from `mass_kg`. Observation terms, PD or position-servo joints, and named sensors are declared in
  the file ([docs/ROBOT_PACKS.md](docs/ROBOT_PACKS.md), example in `examples/robot-pack/`). The
  Unitree G1 written as a pack runs bit for bit like the built-in adapter. Per-robot staging and
  test levels moved from tables in `render.py` and `checkup.py` onto `RobotInfo`.
- **`robots init FOLDER` drafts `robot.toml`** from a MuJoCo model and its policies: the trunk, mass,
  height, physics step, actuator kind and sensors from the model, and the joint order, gains,
  default pose, action scales and observation layout from an ONNX policy's metadata (mjlab and
  Pollen Robotics write it). Whatever only a person knows is left as `TODO`, and `robots validate`
  warns until it is filled in. A joint can now have its own `action_scale`.
- **Add a robot in the app.** Under the robot cards, **Add your own robot** takes a folder, checks
  it (`POST /api/robots/validate`), shows each problem in plain words and adds it (`/api/robots/add`);
  an added robot has a **Your robot** badge and **Remove from the list**
  (`DELETE /api/robots/{key}`, which never touches its files). The 3D view now draws robots built
  from boxes, capsules, cylinders, spheres and ellipsoids when the model has no meshes, and sizes
  the shove arrow from the robot's own test levels.

## 0.3.0 (2026-11-10)

- **Published on PyPI** as `creature-lab`: `pip install "creature-lab[app]"`, then `creature-lab`.
  Releases are built, tested and published by `release.yml` when a GitHub release is published
  (PyPI trusted publishing; no token in the repository).
- In a side-by-side "what if" view, each panel and timeline line now says which run it is
  ("Original: 150 N shove", "What if: gentler than the 150 N original"). Both used to show the same
  policy name, so the two could not be told apart.
- README rewritten shorter, around a new screen recording of the app (`docs/assets/creature-lab-demo.gif`)
  and a 1-minute tour video. `scripts/media/record_app.py` and `compose_app.py` re-record them from
  the real app (CDP screencast in headless Edge, captions from the runs on screen).
- **A first launch needs no compiler.** The launchers (`run.ps1`, `run.sh`, `scripts/start.py`)
  install only prebuilt packages (`viz`, `web`, `robots`) and keep extras added by hand
  (`--inexact`). PyBullet, which is built from source on Windows and macOS and cost a clean Windows
  start about three minutes (or a failure on a long folder path), is now optional: the classic
  editor and the new `creature-lab quick` fall back to MuJoCo and say so, `doctor` reports it as
  optional, and the error for a missing PyBullet names `--backend mujoco` and the compiler caveat.
  A cold start from an empty cache measured about 16 s on a fast connection.
- **Fix: `./run.sh` stopped after the install on macOS.** macOS ships Bash 3.2, where expanding an
  empty array under `set -u` aborts ("forward[@]: unbound variable"), so a plain `./run.sh` or
  `./run.command` with no extra arguments never started the app. Found by the new first-launch CI
  job, which also showed that a Mac whose newest Python is 3.15 cannot install onnxruntime: the
  launchers now ask uv for Python 3.12 on a first install (an existing environment is kept).
- When an install does fail, the launcher says what to do for the usual causes (a path too long for
  Windows, no C++ build tools, a full disk, no network) instead of leaving raw build errors.
- A bare `creature-lab` now opens the browser app (or says how to install it). The old terminal
  demo is `creature-lab quick`. New `app` extra for pip installs: `pip install "creature-lab[app]"`.
- **The first run is one click.** The app opens on the robot whose first check-up is quickest (the
  G1, about 45 s from nothing), shows a bundled looping clip of its shove before anything is
  downloaded, says how long the first run takes, and **Download and check up** goes straight from
  the license to the results. Measured from an empty package cache with the real Windows launcher:
  about 50 s from the click to a moving, explained robot.
- **"What if…" in the app.** Under any run, one click changes one thing (the shove from the other
  side, harder or gentler, a very slippery floor, half speed or faster, a load on the G1, a weak
  battery on the Microduck), runs it again in a second or two, and opens it beside the original
  with a sentence saying what the change did. A one-policy robot such as the G1 now has a "does
  this change the ending?" story too. `POST /api/runs/{id}/whatif` takes a name from a fixed menu,
  never numbers; the run is saved under the check-up and a repeat reuses it.
- `robots compare BEFORE AFTER` (with `--fail-on-regression`, `--json`, `--markdown`) says which
  tests of a saved check-up got better or worse, for CI and pull-request comments, and
  `robots card` writes an SVG robustness card plus a one-line claim for a README or model card.
- README leads with the one-command start and the same shove on two policies; stale preview-build
  links are gone.

- Add the robot check-up (`creature-lab robots ...`, `robots` extra): run Pollen Robotics'
  Microduck and the Unitree G1 with their published policies in CPU MuJoCo, shove them at eight
  points of the stride, vary grip, battery and load, and explain each fall from the recorded
  evidence. Writes an HTML report and an optional 1080p film. Robot files are downloaded on
  demand against pinned SHA-256 hashes; Microduck's CC BY-NC-SA meshes are never bundled.
- Revert the toy duckling, its PyBullet "showcase" renderer and guided experiment; the check-up
  replaces them. The editor opens on the quadruped again.
- The build editor gets a **Real robots** panel: show Microduck or the G1 in the 3D view from their
  meshes, replay saved check-up runs with a follow camera, and run a check-up in the background.
- `build`, `demo`, `replay` and `compare` now serve on the first free port from the one requested
  and say so. Viser used to move on silently, so the CLI opened the requested port, which an older
  editor often still held.
- Add a **browser app** (`creature-lab app`, `web` and `robots` extras) and make it what the
  launcher opens: pick Microduck or the G1, watch saved shoves in 3D from the real meshes with
  slow motion at the shove and the fall, see the feet's support area and the shove drawn in the
  scene, switch policies, and start a check-up or a download (after the license) from the page.
  FastAPI server in `creature_lab/web/`, React and three.js front end in `web-ui/`, built into
  the committed `creature_lab/web/static/`. `scripts/start.py` defaults to `--mode app` and
  installs the app's extras itself; `--creature`, `--creature-path` or `--task` still open the
  build editor.
- Browser app polish from a full click-through: on wide screens the library, 3D view and results
  each scroll on their own, so picking a run never scrolls the robot away; a downloaded robot is
  shown in the invitation; a download or check-up still running after a page reload is picked up
  again (`GET /api/jobs`); the report opens with its film (served under `/report/`); the history
  is one keyboard stop (arrow keys, plus a skip link); an unreachable server offers **Try again**;
  and the 3D view draws only when something changed.
- Browser app, second pass: the support area is a filled teal (or red) floor patch with a legend,
  the weight point has a plumb line, and both policies can be shown side by side on one clock
  and one timeline with a **Can it be fixed?** panel; the history can be filtered; every view has
  an address and the back button works; **Save a clip** records the run as a WebM with the credit
  line; **Build your own** is now a designer inside the app (sliders, 3D preview, run, result)
  with the classic editor one click away; the 3D view simplifies itself without a GPU and
  respects reduced motion; a finished check-up no longer moves you off the run you are watching.
- Fix the Microduck's support area: MuJoCo reports a mesh foot touching at a few points
  millimetres apart, so the outline was a point. It is now the sole of the foot (the part within
  6 mm of the floor), which makes "balance point vs feet" margins a little more accurate. The
  headline results are unchanged (34 of 48 shoves leave the walk-only policy on the floor, 0 of 48
  for the get-up policy). A walk that went nowhere after a shove reads "Stayed up, barely moved"
  instead of "Walked -0.2 m".
- The Docker image now serves the browser app (with the `web` and `robots` extras and a volume for
  downloaded robots); `creature-lab app` honours `CREATURE_LAB_HOST` like `build` and `demo`.
- `build --preset NAME` (and **Build your own** in the app) opens the editor on that creature;
  it used to open on the Microduck whenever the robot was downloaded. `doctor` now reports
  whether the browser app's extras are installed.
- Update five editor tests that still described behavior changed on purpose earlier (the quadruped
  runs a packaged gait, controller choice is undoable, replay requires the same design) and add
  tests for the replay refusal.

## 0.2.0 (preview, 2026-10-29)

- Skip indistinguishable controller counterfactuals, preserve reference and perturbation
  recordings in verified evidence packs, and report individual trial conditions.
- Align side-by-side 3D playback by recorded time and render each task's own terrain and target.

All notable changes to Creature Lab are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).


### Changed

- The former `evolve --strategy llm` name is a deprecated alias for the seeded,
  offline `tool_random` strategy; it never invoked a model. Reports distinguish
  heuristic evidence from calibrated confidence.
- Diagnosis uses an approximate terrain-relative height and reports recorded
  positions outside the finite heightfield. Steep-terrain fall detection remains
  a heuristic.
- Launch with the Python environment that was just synchronized, rather than
  requesting Python 3.11 after a different supported version was installed.
- Explain the PyBullet source-build requirement on Windows and macOS before
  users begin setup.

### Security

- The viewer, replay, compare and build-editor servers now listen on `127.0.0.1` only. They used
  Viser's default, which accepts connections from every network interface, so on a shared network
  anyone could open the build editor. The editor has no sign-in and can open and save files by path.
  To share it on purpose, pass `--host 0.0.0.0` (or set `CREATURE_LAB_HOST`); the command prints a
  warning when you do. The Docker image sets `CREATURE_LAB_HOST=0.0.0.0` inside the container, and
  `compose.yaml` still publishes the port on `127.0.0.1` only. A plain `docker run -p 8080:8080`
  publishes it on all interfaces, so use `-p 127.0.0.1:8080:8080`.
- Added `SECURITY.md`.

### Added

- The editor loads three failure lessons, records a repeatable lateral push,
  runs the existing autopsy, compares saved runs, and downloads reports, verified
  packs, and experimental standalone recorded 3D replays.
- **Re-fit gait:** the build editor's Test phase can now CMA-ES retune a body's own motor
  amplitude/frequency/phase in place, as a background job with progress and Cancel — the same
  search behind `creature-lab optimize`, for when a packaged gait no longer fits an edited body.
  The result is one undo step, like any other design change.
- **Camera framing:** the build/replay viewer now points the camera at the creature and scales
  the flat floor grid to its size (`viewers.viser_viewer.creature_reach`), instead of a fixed
  10x10 m grid; the editor also re-frames automatically on a template swap and offers an explicit
  **Frame creature** button.
- A bare `creature-lab` with no arguments now runs a built-in creature through its measured gait
  and prints score + diagnosis directly to the terminal — no browser or subcommand required.
- Streamlined CLI/docs/scripts: `--help` now leads with `Start Here` instead of `Advanced`;
  maintainer-facing roadmap/release docs moved to `docs/project/`; the root README was trimmed;
  `scripts/start.py`/`scripts/browser_smoke.py` share their process/port helpers.
- **Experiment Autopsy and Failure Zoo:** `creature-lab autopsy` runs a selected-controller
  baseline, curated-controller counterfactual, task-aware perturbation trials, and optional
  backend comparison, then attributes the likely cause and emits JSON/Markdown/HTML plus a
  verified experiment pack. `failure list`/`failure export` provide six intentional teaching
  failures with expected causal categories.
- **Verified design-pack v2:** every saved run snapshots its exact controller and optional policy
  payload; packs hash every byte artifact and semantic JSON model; `verify-pack` detects missing,
  modified, unsafe, or incompatible content. Reports reproduce with the saved controller.
- **Executable showcase contracts:** `curated` is the Zoo/editor/demo first-run controller,
  unstable entries are challenges, and `zoo check-showcases` enforces score/no-fall thresholds.
- **Release readiness:** package metadata is 0.2.0, CI covers Linux/Windows/macOS and Python
  3.11/3.12, a dedicated Chromium job drives the real first-run editor, and tagged/manual release
  workflows build verified distributions without publishing automatically.

### Fixed

- **`curated` no longer silently drops the packaged walking gait after a body edit.** The gate
  required an exact `spec_hash` match against the untouched zoo creature, so any slider edit fell
  back to `posture` (which never walks) with nothing indicating a swap happened. Now gated on
  joint-id compatibility instead — the same check `controller validate` already used — so
  resizing, retuning, or recoloring a part no longer defeats it. The Test panel also states what
  `curated` resolves to and notifies if it ever does fall back. See `docs/KNOWN_ISSUES.md`.
- **Build editor layout.** Undo/Redo/Advanced mode moved into an always-visible compact header;
  Project/History collapsed into folders below the phase tabs instead of ~500px of controls
  (7 of them disabled on load) sitting above the primary Design/Motion/Test navigation; the Result
  panel is now pinned directly after Run (Viser's `add_folder(order=...)`) so it survives rebuild
  churn instead of re-appending to the bottom; the Simulate completion message is a friendly
  creature/task/score summary instead of a raw `runs\<hash>` path, and fires a notification. The
  part hierarchy is a clickable button tree instead of static markdown text.
- **The humanoid loop now delivers a measurable result and returns to Design.** Fixed a PyBullet
  tree-order bug that silently mismatched names, joints, contacts, and traces on branched bodies;
  added per-motor force limits and gait center offsets; corrected humanoid mass and horizontal foot
  geometry; and packaged a PyBullet-tuned 12-DOF gait that moves about 0.42 m in 5 s without a
  fall. The editor now owns its Design/Motion/Test phase state and **Back to Design** pauses
  playback and restores the editable preview. Regression tests cover link identity, controller
  fields, body construction, phase restoration, and real-browser operation. `scaffold humanoid`
  and `generate_humanoid()` now default to that footed 12-DOF body; the footless 8-DOF diagnostic
  challenge remains available with `--dof 8`.
- Qualification portability requests can no longer be silently skipped, robustness evaluates
  profile-specific task success rather than just survival, and cancelled partial sweeps cannot
  pass as complete.
- Nonfinite artifact numbers, motors on fixed joints, duplicate controller targets, unsafe
  policy/run paths, XML DTD/entities, and inconsistent target radii are rejected at validation.
- Editor autosave now clears dirty state, pauses on external conflicts, detects deletion/content
  changes, reloads creature+task transactionally, composes nested rotations correctly, and owns
  background-job/browser-process teardown.
- Learned policies record and validate their observation/action ABI and creature/task hashes;
  target tasks observe their targets by default, root orientation/angular velocity are available,
  evaluation seeds match, and both backends can address the same hinge action surface.

### Added earlier in this development cycle

- **`creature-lab optimize`** (Grand Plan Phase 5, Tier 1): tunes a creature's gait (CMA-ES over
  each motor's amplitude/frequency/phase, body untouched) and saves the result as a portable
  `controller.json`, so the existing `evolve --strategy cmaes` search produces a reusable
  artifact instead of a throwaway evolved creature file. Measured on the zoo: quadruped
  0.57 → 1.97 (3.4x), hexapod 0.54 → 1.68 (3.1x), worm 0.93 → 1.51 (1.6x), tripod −0.68 → 0.94
  (its default gait was actually net-negative). `quadruped`/`hexapod`/`tripod`/`worm` each now
  ship this as an additive `controller.json` — `zoo run <name> --controller optimized` opts in,
  and `zoo list` shows which creatures have one; the baked-in default `creature.json` and
  baselines are untouched, so this is zero-risk to existing workflows. A later correction added a
  separately measured controller for the rebuilt 12-DOF humanoid; see the current Zoo docs.
- **`--controller posture`** (Grand Plan Phase 5, Tier 2): the first controller that senses and
  corrects instead of blindly playing a waveform — PD feedback on the previous frame's
  forward/backward lean (`creature_lab/controllers/posture.py`), the same "read prev_frame,
  correct this step" pattern `target_seek` already uses for steering. Measured: a static,
  uncorrected humanoid stance falls at ~2.0s under a 400N forward push; with `posture`'s default
  gains it survives forward and backward pushes up to 1200N and 8s standing with no push at all.
  Honest, measured limitation: every hip/knee/ankle hinge this codebase generates is sagittal-only
  (no side-to-side balance joint anywhere), so `posture` cannot correct sideways tipping — see
  `docs/KNOWN_ISSUES.md`. Available everywhere `--controller` is (CLI, editor Controller
  dropdown, `controller scaffold posture`, `ControllerSpec` with `type: "posture"`).
- **`creature-lab train`** (Grand Plan Phase 5, Tier 3, new optional `rl` extra): trains a real
  PPO policy over `CreatureEnv` (Stable-Baselines3) and saves it as a `policy`-type
  `ControllerSpec` — a `controller.json` + sibling `policy.zip` bundle that runs through
  `--controller <dir>/controller.json` exactly like every other controller type.
  `CreatureEnv` itself was not changed (its `step()`/`reset()` are an older, already-tested API
  real callers depend on); a new `CreatureGymEnv` (`creature_lab/rl/gym_env.py`) wraps it as a
  real `gymnasium.Env` instead — verified against gymnasium's own `check_env` compliance checker.
  `PolicyController` (`creature_lab/controllers/policy.py`) drives a loaded policy through the
  same `(t, prev_frame) -> targets` interface every controller uses, reusing `CreatureEnv`'s own
  observation/action translation rather than duplicating it. Measured, not assumed: a
  100,000-timestep training run on the quadruped example (~110s wall-clock) reached a mean
  episodic return 1.46-2.06x a random baseline on the same task (two independent runs). Scoped
  honestly: a working training loop with a measured positive result, not a promise of a polished
  walker. A later hand-tuned humanoid baseline demonstrates slow PyBullet stepping, but is not an
  RL result or a claim of general bipedal control.
- **Single active roadmap** ([`docs/project/GRAND_PLAN.md`](docs/project/GRAND_PLAN.md)):
  reconciles the three overlapping plan drafts (now archived under `docs/archive/some-plans/`)
  into one phased plan; `docs/project/ROADMAP.md` is reduced to a pointer and
  `docs/archive/IMPROVEMENT_PLAN_2026.md` is marked completed.
  The README now leads with a plain-language "what is this" and the design→move→test→improve loop.
- **Editor foundation, complete** (Grand Plan Phase 1): the build editor is reorganised from a
  vertical folder wall into **Design / Motion / Test** phases with a Project + History header.
  **undo/redo**, named **snapshots**, **reset to template**, **dirty-state** tracking, a
  **Basic/Advanced** mode, and a delete-impact preview so destructive edits (deleting a part with
  children, reloading over unsaved edits) confirm first. **Simulate and the robustness sweep now
  run as background jobs** (`creature_lab/editor/jobs.py`) with a live progress bar, elapsed time,
  and Cancel — `_simulate` and `robustness.run_trials` gained optional, backward-compatible
  `on_step`/`should_stop` hooks for this. A finished run loads into a **Playback** panel
  (`creature_lab/editor/playback.py`: play/pause, frame scrubber, step, restart) instead of
  auto-replaying inline. Non-structural edits (selecting a part or motor) no longer rebuild the
  whole 3D scene — only the affected overlay, or nothing, is touched.
- **Guided design + actionable diagnosis** (Grand Plan Phase 2, shipped subset): a first-run
  creature x goal onboarding picker; human-readable part labels and a part hierarchy tree
  (`creature_lab/editor/labels.py`); diagnosis cards tagged by severity, with an **Apply fix**
  button for patterns that have a safe, bounded, deterministic edit (reduce motor amplitude,
  reverse gait, apply a gait preset, widen stance); an integrated **Run History** panel
  (restore/replay saved runs, `runs.list_recent_runs`); and simplified **Quick/Standard/Thorough**
  robustness levels with a plain-language verdict (`robustness.plain_language_verdict`). Guided
  limb creation, a visual gait composer, a kinematic motion preview, and an explicit before/after
  comparison view remain deferred — see `docs/project/GRAND_PLAN.md` Phase 2.
- **Target-seeking controller** (Grand Plan Phase 3): `--controller target_seek` steers the
  existing CPG gait toward a task's target — body-frame heading-error steering, distance-based
  speed scaling, and a stop radius (`creature_lab/controllers/target_seek.py`), deterministic and
  verified with real-physics scenario tests on both PyBullet and MuJoCo. Works everywhere
  `--controller` already did (`run`, `build`, `bench`, `robustness`, `sim2sim`, `qualify` —
  `evolve` has no `--controller` flag; its `--mutate controller` is a different, unrelated
  thing) via the existing shared `_make_controller`/`_simulate` dispatch, plus a new
  **Controller** dropdown in the build editor's Test phase. Also fixes a pre-existing bug where an
  invalid `--controller` name exited silently with no error message (`typer.BadParameter` raised
  outside a parameter callback isn't printed by Click). New `target_not_approached` diagnosis
  pattern with an Apply-fix that switches to `target_seek`. Posture/balance control and
  per-actuator force/torque limits remain deferred — see `docs/project/GRAND_PLAN.md` Phase 3.
- **`qualify` command** (Grand Plan Phase 4): combines a baseline run, a robustness sweep, and
  (for `backend-portable`, or `--check-portability`) a cross-backend comparison into one
  pass/fail result with a named primary blocker and a recommended next test
  (`creature_lab/qualification.py`). Built-in profiles: `basic-locomotion`, `target-reach`,
  `push-recovery`, `backend-portable`. PyPI publishing, multi-OS CI, and a CLI command-module
  split remain out of scope for this pass — see `docs/project/GRAND_PLAN.md` Phase 4.
- **Audit pass: bug fixes, `ControllerSpec`, and `export-pack`** (Grand Plan Phase 4.5): an
  end-to-end re-verification of Phases 1–4 against the running code found and fixed four real
  bugs — `fell` used to depend on `task.reward.fall_penalty` being configured and is now
  orientation-based (`diagnosis.is_upright`/`first_fall_time`, reward-independent) whenever a
  creature is available; the editor's `target_seek`-without-a-target case surfaced a blank
  `"Failed: "` message instead of the real error; `qualify`'s `target-reach`/`push-recovery`
  profiles ran a full physics baseline before failing on an incompatible task instead of checking
  task/profile compatibility first; and `list_recent_runs` fully pydantic-validated every trace
  (including every recorded frame) just to list a handful of summary rows. Also shipped the two
  highest-value Phase 3/4 deferred items: **`ControllerSpec`**, a fourth portable JSON artifact
  (`creature_lab/schema/controller.py`, `creature_lab/controllers/factory.py`) — `--controller`
  now accepts a `controller.json` path anywhere it accepted a built-in name, a new `controller
  scaffold`/`extract`/`validate` command group authors and checks them, and `TraceMeta.controller`
  records which controller produced a run — and **`creature-lab export-pack`**
  (`creature_lab/exporting.py`), which bundles a run's creature/task/controller/trace plus a
  reproducibility-hash `manifest.json` into one portable, shareable directory. Also added a
  **Qualify** panel to the build editor's Test phase, and a steerability warning when `target_seek`
  is selected on a creature with no `l`/`r`-suffixed motored joint. See
  `docs/project/GRAND_PLAN.md` Phase 4.5.

Earlier phases from
[`docs/archive/IMPROVEMENT_PLAN_2026.md`](docs/archive/IMPROVEMENT_PLAN_2026.md), building on
the complete MVP:

- **Self-contained HTML reports** (Phase R): `report --html` writes a single offline run
  card (score breakdown, signal sparklines, root-path plot, optional embedded GIF,
  diagnosis, and a reproducibility block with a runnable reproduce command).
  `compare --html` writes a before/after comparison report. `gallery build --zoo` now also
  emits `index.html` with baseline-vs-current score coloring per creature.
- **Terrain library** (Phase 1): `TaskSpec.terrain.type` gains `slope`, `steps`, `gaps`, and
  `rough`, built from a shared, deterministic heightfield (`creature_lab/terrain.py`) that
  both the PyBullet and MuJoCo backends simulate with the same shape. Three new quadruped
  zoo tasks: `slope_climb`, `step_over`, `gap_cross`.
- **Robustness and sim2sim analysis** (Phase 2): `robustness <run> --trials N` re-simulates
  under small seeded mass/friction perturbations and reports the score distribution and
  fail rate. `sim2sim <run>` runs the same creature/task on PyBullet and MuJoCo and reports
  the score gap and trajectory divergence. Both support `--save` to write a reportable run.
- **Quality-diversity gallery** (Phase 3): `evolve --strategy map_elites` now persists each
  filled cell's `CreatureSpec`. `archive show <run> --html` renders a scored heatmap (with
  optional per-cell replay GIFs via `--task`); `archive export --cell row,col` pulls one
  elite out as a standalone spec.
- **Sharpened LLM design loop** (Phase 4): `ask`'s prompt (and the offline policy's
  `Observation`) now includes the current diagnosis, so proposals can target a detected
  failure pattern instead of guessing blind. New `evolve --strategy llm` mutation operator
  reuses the offline, no-API-key `RandomToolPolicy` through the validated tool layer;
  per-attempt rationale is saved into `lineage.json`.
- **MuJoCo baselines** (Phase 5): every packaged zoo creature/task pair now has a
  real, measured MuJoCo baseline (`baselines/<task>.mujoco.json`) alongside the existing
  PyBullet one; `zoo_baseline(..., backend=...)` and `bench --backend mujoco --zoo` compare
  against the correct one (previously `bench` always compared against the PyBullet
  baseline, even when benchmarking MuJoCo — this silently made the pass/fail threshold
  wrong for every non-default-backend benchmark run).

- **Terrain fidelity in viewer/export/report**: `view`, `compare`, `export`, and the run
  report's embedded GIF now draw the *actual* terrain shape (a `trimesh` heightfield mesh
  in the Viser viewer, a PyBullet heightfield body in `render_trace`) instead of always a
  flat floor. Found in a post-implementation review: the terrain physics was correct but
  every visualization still showed a flat plane, so a `slope_climb`/`gap_cross` replay
  misleadingly showed the creature floating above or sinking into nothing.
- **Terrain surfaced in reports/inspect**: `creature_lab/terrain.describe_terrain()` gives
  a one-line summary (e.g. `"slope (angle=0.2 rad, friction=1)"`), now shown by `inspect`
  and included in every run report (Markdown, HTML, and JSON) — previously a report gave
  no indication of which terrain a run used.
- `docs/KNOWN_ISSUES.md`: a living list of latent gaps and deliberate limitations found in
  review, so findings have a home instead of being re-discovered or lost.
- **Self-contained archive heatmaps**: `archive show --html --task` now embeds per-cell
  replay GIFs as `data:` URIs (matching the run report), instead of writing them to a
  sibling directory the page depends on and breaks if moved.
- **CI now wheel-tests the package**: builds the wheel, installs it into a fresh venv, and
  runs `doctor` + `zoo run` against the installed package on every push/PR — the same check
  Phase 5 previously only ran by hand.
- `validate_episode_inputs` warns when a task's **target** lies outside the generated
  terrain's finite extent on non-flat terrain — closes part of the "non-flat terrain has a
  finite 6.4 m extent" known issue (the target-based case; open-ended locomotion tasks
  can't be checked this way, since expected travel isn't derivable from the spec alone).
- `terrain.py` now asserts its default grid is square at import time, since the
  PyBullet/MuJoCo axis convention was only verified empirically for `rows == cols`.

### Fixed

- **A successful onboarding run could still score negative, and the humanoid fell over
  instantly.** Measured every onboarding creature x goal x controller combination through real
  physics (not assumed) and found two separate real bugs:
  - **Reward miscalibration**: `reach_target`'s `energy_penalty` was ~10x too large relative to
    the actual energy an open-loop gait accumulates in a few seconds (measured: ~100-280 raw
    units), so a run that reached 83% of the way to the target still scored **-0.10**.
    `stability_hold` was built only from penalties, so its best possible score was 0 — a creature
    that stayed upright the whole episode could never score positive. Fixed by lowering the
    onboarding `energy_penalty` (re-measured empirically for every preset creature) and adding a
    new **`RewardSpec.survival`** field (`creature_lab/scoring.py`) — the positive mirror of
    `fall_penalty` — so "stay balanced" tasks can actually be won. The Result headline now also
    leads with concrete progress ("Moved 0.83 m closer to the target; stayed upright") with the
    raw score shown below it, not as the sole, unexplained headline.
  - **The humanoid**: a systematic stability sweep found that *any* nonzero open-loop sinusoid
    gait topples this biped in 0.8-3.3s regardless of stance width or leg length — only a fully
    static stance passively balances (a fundamental limitation of open-loop control on a biped,
    not a tunable parameter; real walking needs a balance controller, which doesn't exist yet).
    The onboarding humanoid now defaults to `dof=12` (feet/hands) and `amplitude=0` (a stable
    stance rather than a gait that reliably falls), and picking Humanoid in onboarding
    auto-switches the Goal to **Stay balanced** with an explanatory note, since that's the one
    goal it can actually achieve (measured: stays upright the full episode, score 1.000).
  See `docs/KNOWN_ISSUES.md` for the full measurement writeup.
- **The build editor's first run was unusable** (found by driving the real editor in a headless
  browser, which is the only thing that catches client-side rendering bugs): the Welcome
  onboarding was a Viser modal, and a Viser/Mantine modal traps focus onto its first control —
  which **auto-opened the Creature dropdown right on top of the Start/Skip buttons**. A
  first-time user could not click Start or Skip (clicking either hit a dropdown option), and the
  modal overlay blocked every other click too, so tabs and Simulate appeared dead — "can't go
  back to Design / Test doesn't work / it simply doesn't work." Onboarding is now an inline
  **Get started** panel at the top of the side panel (no focus trap, no auto-open); everything
  below it — tabs, controllers, Simulate — works normally.
- **The Test phase showed conflicting info after a run.** After Simulate, changing the controller,
  task, or body left the old score/breakdown/diagnosis showing next to a status describing a
  different configuration (e.g. a healthy sinusoid score beside a "target_seek needs a target"
  error). A run's result is now tagged with the `(creature, task, controller)` that produced it
  and cleared the moment the live config drifts from it, so the panel never shows a stale result.
- Added `scripts/browser_smoke.py` (new optional `browser` extra) — a headless-browser smoke
  test that drives the editor's first-run journey and asserts it stays usable and error-free.
  This is the class of test that catches the two bugs above; the fake-GUI unit tests
  structurally cannot (see `docs/BUILD_EDITOR.md`).
- **The build editor could fail to render at all** (a blank white page, found via a real
  headless-browser check, not just a server-boots check): the Test phase's Run History dropdown
  passed Viser/Mantine a list of option labels without deduplicating them. Two saved runs with
  the same creature, task, score, and "time ago" bucket (rounded to whole seconds/minutes/tenths
  of an hour) produce an identical label — trivial to hit just by re-running the same example
  twice — and Mantine's underlying `Select` component throws on a duplicate option value, which
  crashed the *entire* React app, not just the dropdown. `BuildControls._unique_run_history_labels`
  now disambiguates colliding labels with the run id, only when they actually collide.
- `bench --zoo --backend mujoco` compared results against the PyBullet baseline (a much
  higher score than nearly every gait achieves on MuJoCo), so the pass/fail threshold was
  meaningless for any backend other than the default.
- `evolve --strategy map_elites` discarded each archived cell's `CreatureSpec`, saving only
  its score/features — `archive export` had nothing to export until this was fixed.

## [0.1.0]

Initial MVP: schemas, CLI, PyBullet and MuJoCo backends, Viser replay, local evolution
(hill-climb/genetic/MAP-Elites/CMA-ES), offline/online `ask` design loop, the Creature Zoo,
diagnosis, URDF/MJCF export, and reports. See [`docs/archive/`](docs/archive/) for the
phase-by-phase history.
