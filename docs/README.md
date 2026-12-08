# Documentation

## Check up a walking policy

1. [Getting started](GETTING_STARTED.md) - install, a first result, your policy, a test, a comparison.
2. [Walkthrough](WALKTHROUGH.md) - three ways in: the recorded crash test, the sample test, your robot.
3. [Concepts](CONCEPTS.md) - the words: pack, policy, checkpoint, check-up, test, inconclusive, fragile.
4. [Robot check-up](ROBOT_CHECKUP.md) - the tests, how falls are explained, real change or chance,
   is it the simulator, what to train next, licenses and limits.
5. [Save a failure as a test](REGRESSION_TESTS.md) - regression tests, checkpoints, CI.
6. [Robot packs](ROBOT_PACKS.md) - your robot and policy: Isaac Lab, unitree_rl_gym, mjlab, any
   ONNX or PyTorch file; the policy doctor and reference traces.
7. [Import a robot](IMPORT.md) - a URDF, xacro or MuJoCo model with no policy yet; motor sizing.
8. [Draft a robot](DRAFT_A_ROBOT.md) - a robot described from its datasheets, through an assistant.
9. [Follow a training run](FOLLOW_A_RUN.md) - test every checkpoint a run writes, and pick one.
10. [Browser app](WEB_APP.md) - replays, "what if", *Play live*, check-ups in the app.
11. [Sandbox](SANDBOX.md) - your own disturbances, techniques and fall rules, everywhere
    ([Colab notebook](../examples/sandbox.ipynb)).
12. [MCP](MCP.md) - Creature Lab as tools for AI assistants.
13. [CLI reference](CLI_REFERENCE.md) - every command.
14. [Known issues](KNOWN_ISSUES.md) - current limits.

## The classic lab: creatures from JSON

- [The classic lab](CLASSIC_LAB.md) - first run, the zoo, why a creature failed, improving it.
- [Build editor](BUILD_EDITOR.md) - the part-by-part editor for CreatureSpec JSON.
- [Creature spec](CREATURE_SPEC.md) and [Task spec](TASK_SPEC.md) - JSON authoring.
- [Run artifacts](RUN_ARTIFACTS.md) - saved traces, reports and reproducibility.
- [Zoo](ZOO.md) - packaged creatures, tasks, baselines, benchmarks and the gallery.
- [Failure lab](FAILURE_LAB.md) - three reproducible exercises.
- [Gait lesson](GAIT_LESSON.md) and [State machines](STATE_MACHINES.md).

## Project and release

Maintainer-facing material, not needed to use the tool:

- [Grand plan](project/GRAND_PLAN.md) - the single active roadmap.
- [Roadmap](project/ROADMAP.md) - the durable guard rails (points to the grand plan).
- [Releasing](project/RELEASING.md) - verified distributions, clean-install smoke, publication gates.

Historical plans and audits live in [archive](archive/).
