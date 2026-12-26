# Save a failure as a test

A shove that knocked a policy over is a finding. A **regression test** keeps it: the exact case,
a rule that says what passing means, and what the policy did. Anyone reruns it on another
checkpoint, on a laptop or in CI, with no GPU.

```bash
# 1. Run something worth keeping (or take a run from a check-up) and save it as a test.
uv run creature-lab robots try unitree-g1-29dof --policy standard --push 400 --at 4.2 --out run400
uv run creature-lab robots save-test run400 --out tests/robot/shove_400N.test.json

# 2. Add the checkpoint you want to try (a file; nothing is copied).
uv run creature-lab robots checkpoint add unitree-g1-29dof logs/model_1500.onnx --key candidate

# 3. Rerun the test on it, against the policy the test was made from.
uv run creature-lab robots test tests/robot/shove_400N.test.json --policy candidate --against standard
```

## The rule

`save-test --rule` picks what counts as passing:

| Rule | Passes when |
| --- | --- |
| `stays_up` (default) | the robot does not fall |
| `walks` | it does not fall or stall, and covers at least half of the distance the command asks for |
| `recovers_speed` | it does not fall and its forward speed is back to 80% of its pre-shove pace, held for a second, within `--within` seconds (default 2) of the shove ending |

`recovers_speed` needs a shove and a robot that was walking before it. The smoothing, the 80% and
the second are fixed, so the same rule means the same thing everywhere. A failure becomes the test
"this must not fall": the policy it came from fails it, and a fix passes.

## In the app

Under a replay, **Regression tests** has everything above without a terminal:

- **Save as regression test** keeps the replay you are watching (pick the rule; for "speed back
  within" give the seconds) and offers the file to download for your repository.
- **Saved tests** lists them, newest first. Pick the policy to **Run on**, and optionally one to
  compare **against**; the answer says pass, fixed, regression and so on, with **Watch** buttons
  that open each run in the replay and **Copy for a pull request**.
- **Open a saved test…** takes a test file someone sent you. It is checked, never run as code.
- **Add a checkpoint of your own** takes the path of an `.onnx` file: it joins the robot's
  policies in the lists.

## What comes back

| Status | Meaning | Exit |
| --- | --- | --- |
| `pass` | the policy passes (and so did the reference) | 0 |
| `fixed` | the policy passes where the reference did not | 0 |
| `regression` | the reference passes and the policy does not | 1 |
| `fail` | the policy fails; nothing to compare with | 1 |
| `still_failing` | both fail | 1 |
| `inconclusive` | the robot's model, its starting pose, the control timing or the version of the rules is not what the test was made with, or the reference no longer does what it did (`--rerun-reference`) | 3 |

A test that could not run (an unknown policy, a robot not downloaded, a plug-in that is not
loaded) exits 2 and says what to change. Without `--against` the comparison is the reference
recorded in the test; `--rerun-reference` runs it again to check the setup still reproduces it.
`--out DIR` keeps `result.json`, `summary.md` and each policy's run (replay it in the app);
`--markdown`, `--json` and `--badge` write a pull-request block, the result and a README badge.

### Repeating a pass under other physics settings

Run `creature-lab robots test tests/robot/shove_400N.test.json --policy candidate --check-physics`.
The candidate runs again with a smaller time step, softer contacts, stiffer contacts and
elliptic friction cones. The starting conditions, random seed and pass rule stay the same.
A change in the verdict indicates sensitivity to that setting. The original result still
determines the exit code. An inconclusive comparison skips this check.

The terminal and Markdown summaries include the specified shove, ramp and command delay.
The command queue advances in 20 ms steps. For example, a 35 ms request gives a 40 ms delay.
In `result.json`, `case` holds the saved inputs, `applied_delay_ms` gives the simulated delay
and `physics_results` maps each additional setting tested to the candidate's pass or fail result.
The last field is empty when no additional settings ran.

## Everything the test contains

```json
{
  "schema_id": "creature-lab.regression-test/1",
  "name": "Unitree G1 (29 joints): 400 N shove, robot stays up",
  "robot": "unitree_g1_29dof",
  "robot_sha256": "…",
  "case": {"push_n": 400.0, "push_at_s": 4.25, "command": 0.6},
  "rule": {"kind": "stays_up"},
  "reference": {"policy": "standard", "passed": false, "measured": {"outcome": "fell", …}},
  "control_hz": 50,
  "physics_dt_s": 0.005,
  "initial_state_sha256": "…",
  "rule_version": 1,
  "view": "https://oneyerge.com/Creature-Lab/#/robots/unitree_g1_29dof/case/standard/400/compare"
}
```

Besides the case it records what makes a rerun the same test: the model file's hash, the control
rate and physics step, a hash of the starting pose and speeds, and the version of the rules that
judge a run. A rerun that differs in any of them is `inconclusive` and says which. Tests saved
before these were recorded are checked on what they have.

`view` is optional: a link where anyone can watch the case (`robots save-test --view URL`). For a
case in a public demo, link it by robot, policy and shove strength,
`#/robots/ROBOT/case/POLICY/NEWTONS` (add `/compare` to show both policies), rather than by run id:
the demo opens that shove, preferring the one the other policy ended differently, and the link
keeps working when the demo is rebuilt. The result, its Markdown block and the app's saved-test
card show the link.

It names no policy, technique or seed: a policy is what is tested, and random disturbances are
seeded from the case so every policy meets the same ones. It carries no code. A sandbox
disturbance in the case is a plug-in name and settings that must already be loaded where the test
runs. Bundling a policy or a model is your choice, under their licenses; the test never does.

## In CI

The shortest way in is the reusable action, in
[examples/ci/robot-regression-action.yml](../examples/ci/robot-regression-action.yml):

```yaml
- uses: oney-erge/Creature-Lab/actions/robot-test@v0.9.1
  with:
    robot: unitree-g1-29dof        # or your robot pack's folder in the repository
    test: tests/robot/shove_400N.test.json
    candidate: policies/new.onnx   # or a .pt
    reference: standard            # optional
```

[examples/ci/robot-regression.yml](../examples/ci/robot-regression.yml) is the same as a plain
workflow:
read-only, CPU, no secrets, a job summary, a badge and the result as a downloadable artifact. Use
it on `pull_request`, never `pull_request_target`, so a fork's policy never runs with your
permissions. Every status except 0 fails the job.

Simulation, not hardware: a pass says the policy handled this case in this model.
