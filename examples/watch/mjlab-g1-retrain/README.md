# A followed training run: the G1 recipe, retrained

The Unitree G1 (29 joints) pack's `standard` policy was trained with mjlab's own
`Mjlab-Velocity-Flat-Unitree-G1` recipe: 1500 iterations, 2048 robots, seed 7
([scripts/mjlab_g1](../../../scripts/mjlab_g1/README.md)). This folder is the same recipe trained
again on 2026-12-07, with the same mjlab (1.6.0) and seed, on a different GPU (an RTX 5090, 34
minutes) and newer libraries. mjlab exported the policy every 50 iterations, and
`creature-lab robots watch` tested each of the 31 checkpoints against `standard` on 7 cases:

![Each case across the 31 checkpoints](history.svg)

What it shows:

- **The retrain is not the published policy.** Its checkpoints walk normally only from iteration
  1250. None passes everything `standard` passes: all of them fall to the 400 N shove at the
  point of the stride where `standard` keeps walking.
- **The last checkpoint is not the one to keep.** Iteration 1400 passes 3 of the 7 cases, the
  last (1499) only 2: with one motor at 30% of its strength, the policy passes from iteration 250
  to 900, fails from 950 to 1300, passes again at 1350 and 1400, and fails at the end.

Files: `history.json` (every result; checkpoint files by name only), `history.svg` (the chart),
`report.md` (the table). The demo shows this run under *Checkpoints over training*.

To make your own: [Follow a training run](../../../docs/FOLLOW_A_RUN.md). To repeat this one,
`scripts/mjlab_g1/train_for_watch.sh` trains and keeps every export, then:

```bash
creature-lab robots watch ~/mjlab-g1-watch/exports --robot unitree_g1_29dof --against standard \
    --once --tests examples/regression
```

Simulation, not hardware. Each case is deterministic and the same for every checkpoint.
