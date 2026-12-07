# Walkthrough: three ways in

Creature Lab turns a robot's fall into a regression test: the exact shove, a rule for passing,
rerun on every new checkpoint. There are three ways to start, from nothing installed to your own
policy. Each one ends where the next begins.

| | You need | First result |
| --- | --- | --- |
| [1. Watch the recorded crash test](#1-watch-the-recorded-crash-test) | A browser | A minute |
| [2. Try the sample test](#2-try-the-sample-test) | One command | About fifteen seconds |
| [3. Test your robot](#3-test-your-robot) | Your model, and a policy if you have one | Minutes |

Everything here is simulation (MuJoCo), not hardware.

## 1. Watch the recorded crash test

Open the [online demo](https://oneyerge.com/Creature-Lab/). It opens on one case: a Unitree G1
walking, shoved from the side with 400 N, under two policies trained with mjlab. The sentence on
top says what happened; the stills and numbers below it are the evidence.

- **Play the crash test** plays both runs on one timeline. The lean-angle chart marks the shove,
  the moment the two runs part (click the time to jump there), and each fall.
- Each run is labelled in words: *Foot slid, stayed down*, *Pushed over, back up in 1.2 s*,
  *Stopped moving at 0.7 m*. The panel beside it splits what was **measured in this run** from
  **our reading of it**.
- **Open the measurements** shows the numbers behind each label, with their units.

From the keyboard: Tab reaches every control, Space or K plays and pauses, the arrow keys move a
second. With reduced motion set in your system, nothing plays until you press play. In a browser
without WebGL the page keeps the stills and the numbers and says why the 3D view is missing.

Next: run it yourself, on a robot whose files ship with Creature Lab.

## 2. Try the sample test

```bash
uvx --python 3.12 --from "creature-lab[app]" creature-lab
```

The app opens in your browser. Press **Try the sample test**. Nothing is downloaded: the sample
robot is a 70 cm two-legged stick biped in the package, with a stand-still policy and a second
checkpoint that stands leaning to one side. The sample:

1. shoves the stand-still policy with 12 N while it holds its pose (it stays up);
2. saves that run as a regression test: the case, the rule *stays on its feet*, the result;
3. reruns the test on the leaning checkpoint, which stands on its own but falls to the same shove:
   the test says **regression**.

The replay of the failure opens. Press **See both side by side** to put the two checkpoints on
one timeline with the moment they part pinned. In the **Regression tests** panel, any replay can
be kept as a test, and a saved test can be run on another checkpoint.

The same, without the app (exit code 1 means a regression, as in CI):

```bash
uvx --python 3.12 --from "creature-lab[robots]" creature-lab robots sample --out sample
uvx --python 3.12 --from "creature-lab[robots]" creature-lab robots test sample/shove.test.json \
    --policy leaning --against stand
```

Next: the same workflow on your robot. [Save a failure as a test](REGRESSION_TESTS.md) covers the
rules, the result files and the CI example.

## 3. Test your robot

Start from what you have.

**A trained policy for a published robot.** Check up a robot from the list (the Unitree G1 with
29 joints has two mjlab policies) and add your own checkpoint to it:

```bash
creature-lab robots checkup unitree_g1_29dof   # shows the model's license, then shoves, slopes, weak motors
creature-lab robots checkpoint add unitree_g1_29dof model.onnx --key mine
creature-lab robots test examples/regression/g1-shove-400N.test.json --policy mine --against standard
```

**Your own robot and policy.** Describe the robot in a pack (its MuJoCo model, the joint order,
how the observation is put together), then check it up. If training ran in mjlab,
`robots init my_pack --run <run folder>` takes the policy and its settings from the run. If the
policy will not walk, `robots doctor` tries one suspected setting at a time (gravity sign, joint
order, action scale) and names the one that fixes it; `robots validate my_pack --trace trace.npz`
compares the pack with a recording from your training environment, term by term.
[Bring your own robot](ROBOT_PACKS.md) has the details.

**A model, no policy yet.** `robots import robot.urdf` brings in a URDF, xacro or MuJoCo model;
the robot holds its pose, so the check-up becomes a standing check (or a holding check for an arm).
Every value the file does not give is assumed out loud. See [Import](IMPORT.md).

**A training run in progress.** `robots watch <run> --robot unitree_g1_29dof --against standard`
tests every checkpoint the run exports against the same cases and says which one to keep. See
[Follow a training run](FOLLOW_A_RUN.md).

**In CI.** [`examples/ci/robot-regression.yml`](../examples/ci/robot-regression.yml) reruns your
saved tests on each new checkpoint and fails the job on a regression.
