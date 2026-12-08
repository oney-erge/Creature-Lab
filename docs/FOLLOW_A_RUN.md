# Follow a training run

Reward is a poor way to choose which checkpoint to keep: the highest-reward one is often not the
most robust. `robots watch` tests every checkpoint a training run exports, on the CPU beside the
training, and says which one to keep and why.

```bash
uv run creature-lab robots watch logs/rsl_rl/g1/2026-12-06_10-00-00 \
  --robot unitree-g1-29dof --against standard --tests tests/robot
```

Add `--tensorboard DIR` to see robustness beside the reward: each checkpoint's share of the suite
passed (`creature_lab/pass_rate`) and each case as 1 or 0 (`creature_lab/case/...`) are written as
TensorBoard scalars at its training iteration (no TensorBoard needed to write them). Point
TensorBoard at the run's log folder and this one together.

It looks in the run folder for exported policies (`.onnx`, up to two folders down; in a run that
exports none, as legged_gym, unitree_rl_gym and Isaac Lab runs with rsl_rl, its training checkpoints
`model_<iteration>.pt`, read without PyTorch), adds each new
one to the robot as a checkpoint (nothing is copied; a file already tested, by hash, is not run
again) and runs it through the same cases as the baseline you name with `--against`:

| Case | What it is |
| --- | --- |
| nominal walk | only when the baseline walks: it covers at least half the commanded distance |
| shoves | three side shoves at a middle strength, across the stride, alternating sides |
| a weakened motor | the baseline's hardest-working motor at 30% of its torque |
| a slippery floor | grip at a middle value of the robot's levels |
| your saved tests | every `*.test.json` for this robot in `--tests` ([save a failure as a test](REGRESSION_TESTS.md)) |

Every case is deterministic and identical for every checkpoint. On the G1 a checkpoint takes about
five seconds. `--once` tests what exists and stops (for CI); the default keeps looking every
`--interval` seconds until you press Ctrl+C. It only reads the run folder.

## What you get

In `--out` (default `outputs/watch/<run name>`):

- `history.json`: every checkpoint's result for every case, its file, hash and time.
- `report.md`: a table of every case across the baseline and the checkpoints, the cell where a case
  **first got worse**, and the recommendation.
- `history.svg`: the same as a grid (each square carries `ok` or `x`, never only a colour).
- `regressions/*.test.json`: every case that got worse, saved as a regression test with the
  baseline's result as its reference. Rerun one on any later checkpoint with `robots test`.

The recommendation is the **latest checkpoint that passes everything the baseline passes**. When
another checkpoint passes more cases but fails one the baseline passes, both are shown with what
differs. If none passes everything the baseline does, it says so and names the closest. The exit
status is 0 with a recommendation and 1 without one.

```text
No checkpoint passes everything standard passes. The closest is shoved (5 of 6 cases).

| Case                               | `standard` | shoved   |
| nominal walk                       | pass       | pass     |
| 400 N shove, point 1 of the stride | **fail**   | pass     |
| 400 N shove, point 2 of the stride | pass       | **fail** |
| 400 N shove, point 3 of the stride | **fail**   | pass     |
```

That is the first four of six rows for the G1's two bundled policies run as if they were two
checkpoints (the other two cases, a weakened motor and a slippery floor, both pass): the stronger-shove one
fixes two shove timings and breaks a third, which is the kind of trade-off a reward curve hides.

## A real run

The G1's `standard` recipe trained again (same mjlab, same seed, another GPU), every 50th
iteration followed. In the chart the first column is `standard`, the outlined one the checkpoint to
keep:

![31 checkpoints of a G1 training run against the published policy](../examples/watch/mjlab-g1-retrain/history.svg)

The retrain walks from iteration 1250 but never matches the published policy, and its last
checkpoint is worse than iteration 1400: tolerance of a motor at 30% of its strength comes and goes
during training. [The run's folder](../examples/watch/mjlab-g1-retrain/README.md) has the numbers,
and the online demo shows it under *Checkpoints over training*.

## Limits

- An exported `.onnx` wins over the run's `.pt` checkpoints, so an mjlab run is followed by its
  export. A training checkpoint does not save the actor's activation: ELU, rsl_rl's default, is
  assumed. mjlab's velocity runner exports the policy at every checkpoint save (every 50 iterations) over
  one file, `<run>/<run>.onnx`: run `robots watch --follow` on the run folder while it trains and
  each version is tested as it appears (it is labelled by the newest `model_<n>.pt` beside it), or
  keep every version with [`copy_exports.py`](../scripts/mjlab_g1/README.md) and watch that folder.
- It does not read the training reward, so it cannot chart reward beside robustness. The app
  shows the chart and recommendation under *Checkpoints over training* (the folder must be
  `outputs/watch/<run>`, beside the check-ups, the default).
- The suite is small on purpose. For a full picture of one checkpoint use `robots checkup`.
- A checkpoint that does not suit the robot's pack (a different observation) fails every case:
  check it with [the doctor](ROBOT_PACKS.md) first.

Simulation, not hardware.
