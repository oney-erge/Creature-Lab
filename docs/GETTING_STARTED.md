# Getting started

From nothing installed to a regression test on your own policy. Everything here is simulation
(MuJoCo, on the CPU), not hardware.

## 1. Install

```bash
pip install "creature-lab[app]"
```

Python 3.11 to 3.14 (the policies run with onnxruntime, which has no packages for 3.15 yet).
Everything is a prebuilt package, about 300 MB, no compiler. With uv, nothing to set up:
`uvx --python 3.12 --from "creature-lab[app]" creature-lab`.

From a clone, the launcher does the same and opens the app; it also brings the tests and the
classic lab:

```bash
git clone https://github.com/oney-erge/Creature-Lab.git
cd Creature-Lab
./run.sh            # macOS: ./run.command   Windows: run.bat
```

## 2. A first result

```bash
creature-lab robots sample
```

In about a second, on a 70 cm two-legged robot that ships in the package: it shoves the robot,
saves that case as a regression test, and reruns the test on a second checkpoint, which falls. The
files are in `outputs/sample`.

Then the real robots, in the browser app or the terminal:

```bash
creature-lab                                    # the app
creature-lab robots checkup unitree-g1-29dof    # the terminal: asks you to accept the license, then writes report.html
```

A check-up shoves the robot at five strengths, at eight moments of its stride each, then walks it
over stairs, ramps, rough ground and stepping stones, weakens a motor, delays its commands, makes
the floor slippery and adds loads. Every fall is explained. Under a minute per policy on a laptop.

## 3. Your policy

Pick the row for the framework you train with:

| You trained with | Command |
| --- | --- |
| unitree_rl_gym, for a G1, H1 or H1-2 | `creature-lab robots checkpoint add unitree-g1 logs/.../policy_1.pt` |
| unitree_rl_gym, your own robot | `creature-lab robots init --deploy deploy/deploy_mujoco/configs/my_robot.yaml` |
| Isaac Lab (rsl_rl) | `creature-lab robots init FOLDER --isaaclab logs/rsl_rl/<experiment>/<date>` |
| mjlab, for the G1 | `creature-lab robots checkpoint add unitree-g1-29dof logs/.../<run>.onnx` |
| mjlab, your own robot | `creature-lab robots init FOLDER --run logs/rsl_rl/<experiment>/<run>` |
| anything else | a folder with your MuJoCo model, your `.onnx` or `.pt` policy, and `robots init FOLDER` |

`FOLDER` holds your robot's MuJoCo model. If you have a URDF instead, `creature-lab robots import
robot.urdf` converts it and prints the folder it wrote; then run `init` on that folder.

`init` writes `robot.toml` from what your files already say (observation terms and scales, gains,
default pose, joint order) and leaves `TODO` only for what only you know (the maker, the license).
Then:

```bash
creature-lab robots validate FOLDER     # every likely mistake in plain words, then a 10 s walk
creature-lab robots add FOLDER          # it joins the robot list, in the app too
creature-lab robots checkup my-robot
```

If it falls in the 10 s walk, `creature-lab robots doctor my-robot` tries one suspected mistake at
a time (joint order, a scale, gravity, the gains) and names the one that makes it walk. More in
[Robot packs](ROBOT_PACKS.md).

## 4. Keep a fall as a test

```bash
creature-lab robots save-test outputs/checkup/<robot>-<date>/<policy>/runs/shove_400N_fall \
    --out tests/robot/shove_400N.test.json
creature-lab robots checkpoint add my-robot logs/model_2000.pt --key candidate
creature-lab robots test tests/robot/shove_400N.test.json --policy candidate
```

Add `--check-physics` to test the candidate under four other simulation settings.
The original result still determines the exit code.

`robots test` exits 0 when it passes, 1 for a regression, 3 when the comparison would not be fair
(another model, timing or start pose), 2 when it could not run. In the app, **Save as regression
test** under any replay does the same. [The pull-request workflow](../examples/ci/robot-regression.yml)
runs it in CI with a job summary and a badge. More in [Save a failure as a test](REGRESSION_TESTS.md).

## 5. Compare two policies, and decide

```bash
creature-lab robots checkup my-robot --phases 16 --repeats 5 --out new
creature-lab robots compare baseline/my_policy new/candidate --alpha 0.05 --fail-on-regression
creature-lab robots physics-check new/candidate     # which verdicts change with the simulator
creature-lab robots train-next new/candidate        # what the failures suggest changing in training
```

`compare` says which tests got better or worse, with p-values, and is inconclusive when the two
were not run alike. `physics-check` reruns the cases with other physics settings and marks the
verdicts that change as fragile. `train-next` names the training setting to change, for mjlab,
Isaac Lab and legged_gym. More in [Robot check-up](ROBOT_CHECKUP.md). To test every checkpoint of a
run as it trains, see [Follow a training run](FOLLOW_A_RUN.md).

## Troubleshooting

```bash
creature-lab doctor
```

says which extras are installed and whether a robot simulates. Common fixes:

- **The browser did not open**: copy the printed `http://localhost:<port>` address into it.
- **A port is busy**: `creature-lab app --port 8090`.
- **"onnxruntime has no packages for Python 3.15"**: use Python 3.11 to 3.14
  (`uvx --python 3.12 ...`).
- **No display (a Linux server)**: check-ups and reports need none; pictures and films use
  `MUJOCO_GL=egl` or `osmesa`, which Creature Lab picks by itself when it can.
- **From a clone, the launcher failed**: it prints what to do and keeps a log in
  `.setup/install.log`; `python scripts/start.py --dry-run` shows the commands it would run.

The classic creature lab (designing robots from JSON, the zoo, the build editor) has its own guide:
[The classic lab](CLASSIC_LAB.md).
