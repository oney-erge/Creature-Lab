# Concepts

## Checking up a walking policy: the words

| Word | What it means here |
| --- | --- |
| **Robot** | A MuJoCo model with one or more policies: a built-in one (Unitree G1, H1, H1-2, Microduck, a sample biped) or one you added. |
| **Robot pack** | A folder with a model, policy files and `robot.toml`, which says how the policy talks to the robot: observation terms and scales, joint order, gains, default pose. `robots init` drafts it from what your training framework wrote. |
| **Policy**, **checkpoint** | A trained controller: an `.onnx`, a PyTorch `.pt` (read without PyTorch) or an `.npz`. A checkpoint is a policy file of yours added to a robot (`robots checkpoint add`), so tests can run it beside the robot's own. |
| **Run** | Ten simulated seconds of one case (a shove at one moment, a floor, a motor), saved with every number that makes it replayable. |
| **Check-up** | The full set of cases for one policy: a shove ladder (strengths, each at eight moments of the stride), terrain, a weak motor, late commands, slippery floors, loads. Writes `checkup.json`, the runs and an HTML report. |
| **Ending** | What a run did: *walked* on, *stalled* (stayed up, stopped making headway) or *fell* (the trunk tilted past 60°), with *got back up* when it did. |
| **Cause** | Why it fell, read from the recorded signals: pushed over, foot slid, tripped on a step, missed its footing, slope too steep, weak motor, late commands, motors at their limit, or unclear. |
| **Regression test** | One run kept as a file: the exact case, a rule for passing (stays up, keeps walking, speed back within a time) and what the reference policy did. `robots test` reruns it on any checkpoint. |
| **Inconclusive** | A comparison that would not be fair (another model, speed, control timing, start pose or rule version; a different motor weakened) says so instead of giving a verdict. |
| **Within noise**, **beyond chance** | Whether a change between two policies could be chance, by Fisher's exact test on the counts. `--phases` and `--repeats` give every row enough runs to tell. |
| **Fragile** | A verdict that changes when the same case is simulated another reasonable way (`robots physics-check`): it says more about the simulator than about the policy. |
| **Train next** | What a check-up's failures suggest changing in training, with the setting named for mjlab, Isaac Lab and legged_gym. |
| **Maneuver**, **tracking** | A change of command partway through a run (turn, sidestep, stop and go, speed up), and how much of it the robot did. |
| **Weakest point**, **push map** | The smallest shove that topples the policy, searched by direction and moment of the stride; the map is that limit for every direction. |
| **Gait** | How the feet walk: time on the ground, step rate, clearance, slip, symmetry, pattern. |
| **Sim versus real** | Your robot's recorded log beside the same policy in simulation: motor lag, motion, offsets, step rate. |
| **Ready for hardware?** | Whether its normal walking would be safe for the real joints, motors and feet: end stops, torque, heat, chatter, speed, landing force. |
| **Plug-in** | Your own Python: a disturbance (on the world), a technique (around the policy) or a fall rule (more evidence). See the [sandbox](SANDBOX.md). |

## The classic lab: creatures from JSON

Creature Lab is built around a small loop:

```text
design -> run -> trace -> diagnose -> improve -> replay/export
```

### CreatureSpec

`CreatureSpec` is the JSON source of truth for a creature. It describes body parts, primitive
shapes, masses, colors, joints, joint limits, and motor settings. Users should not need to write
URDF or MJCF by hand for the normal workflow.

### TaskSpec

`TaskSpec` describes the world and scoring objective: duration, timestep, terrain, target,
reward terms, and optional events such as damage or impulse events.

### EpisodeTrace

Every run saves an `EpisodeTrace` under `runs/<run-id>/` with:

- `creature.json`
- `task.json`
- `trace.json`

The trace records part poses, joint angles, contacts, scores, metadata, hashes, warnings, and
backend information. Replays and exports render recorded poses; they do not re-run physics.

The newest saved run is recorded in `runs/latest.txt`, so `inspect latest`, `diagnose latest`,
`report latest`, `view latest`, and `export latest` all refer to the most recent artifact.
Benchmarks save ordinary run folders too, which keeps reports and replays available for every
benchmark episode.

### Backends

PyBullet is the default backend. MuJoCo is available as an optional backend. Backend adapters are
implementation details behind the portable creature/task/trace contracts.

Specs, tasks, traces, and replays are portable. Exact motion is backend-dependent because
physics engines solve contacts, joints, and actuators differently.

### Improvement Loops

`evolve` runs local search over creature body/controller parameters and saves the best result.

`ask` edits a creature through validated design tools. `ask --offline` works without an API key;
online mode uses LiteLLM when the `llm` extra and provider credentials are configured.

### Creature Zoo

The zoo is the first place to explore the system. It ships curated creatures, tasks, and baseline
data with the package so new users can run interesting examples immediately.
