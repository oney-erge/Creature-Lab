# Example regression test

`g1-shove-400N.test.json` is the case from the demo: a 400 N side shove on the 29-joint Unitree G1,
with the rule "stays on its feet". It was saved from the small-shove policy's check-up, which
falls to it at 4.6 s. It holds the case and what that run did, not the policy or the robot.

```bash
creature-lab robots fetch unitree-g1-29dof --yes     # BSD 3-Clause model (Unitree); read the notice first
creature-lab robots test examples/regression/g1-shove-400N.test.json --policy shoved --against standard
```

The strong-shove policy passes and the small-shove one fails, so the answer is **fixed** (exit 0).
Swap the two and it is a **regression** (exit 1). If the robot's model file differs from the one the
test was saved with, the answer is **inconclusive** (exit 3). See
[Save a failure as a test](../../docs/REGRESSION_TESTS.md) and
[the CI workflow](../ci/robot-regression.yml).
