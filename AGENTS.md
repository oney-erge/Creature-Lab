# AGENTS.md

## Project Overview

Creature Lab is a local, Python-first lab for designing, running, diagnosing, and improving
modular robot creatures from JSON.

The durable contracts are:

- Every creature is a `CreatureSpec` JSON document.
- Every task is a `TaskSpec` JSON document.
- Every episode is an `EpisodeTrace` saved under `runs/`.
- Every movement policy can be described as a `ControllerSpec` JSON document (optional; a run
  defaults to the built-in `sinusoid` gait when none is given).
- Every simulator is an adapter behind the same creature/task/trace/controller contracts.

PyBullet is the default simulator, but it must remain isolated as one backend rather than the
shape of the whole project.

## Start Commands

Use the launcher from a checkout:

```powershell
.\run.bat
```

```bash
./run.command  # macOS
./run.sh       # Linux
```

Use `python scripts/start.py` for more options after the root launcher has prepared the
environment. It opens the browser app by default; `--creature`, `--creature-path` or `--task` (or
`--mode build`) open the build editor, and `--mode demo` the playback viewer.

Manual first run:

```bash
uv sync --inexact --extra sim --extra viz
uv run creature-lab demo --open-browser
```

Full development environment:

```bash
uv sync --inexact --all-extras
```

## Checks

Run relevant checks before finishing code changes:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -n auto --dist loadfile
```

For documentation or agent-guidance-only changes, verify referenced paths and run
`git diff --check`; application tests are not required.

For CLI or packaging changes, also run:

```bash
uv run creature-lab doctor
uv run creature-lab validate examples/tripod.json --task examples/crawl_forward.json
```

## Architecture Boundaries

- `creature_lab/schema/` contains data models and must not import physics engines.
- `creature_lab/backends/` contains simulator adapters.
- `creature_lab/viewers/` consumes frame and trace data.
- `creature_lab/editor/` contains build-editor session logic and Viser controls; keep
  `session.py` pure and testable without GUI or physics imports.
- `creature_lab/agents/` uses validated tools and must not access backend internals directly.
- `creature_lab/zoo/` contains packaged creatures, tasks, and baselines.
- `creature_lab/robots/` runs published robots with their trained policies (optional
  `robots` extra). It is separate from the `CreatureSpec` contracts, downloads robot files
  on demand against pinned hashes, and must never bundle files under a license stricter than
  Apache-2.0 (Microduck's meshes are CC BY-NC-SA). `actuator.py`, `analysis.py`, `types.py`,
  `report.py` and `catalog.py` are numpy-only; MuJoCo stays in `rollout.py`, `render.py` and
  the per-robot modules.
- `creature_lab/web/` is the browser app's local server (optional `web` extra, FastAPI). It
  reads saved check-ups, serves meshes and poses as binary arrays, builds and runs the preset
  creatures designed in the browser (`creatures.py`, on the same mesh and pose streams), runs
  one live simulation for *Play live* (`live.py`: a thread stepping MuJoCo in real time, polled
  for frames, commanded by joint targets, pushes and world changes), and starts downloads and
  check-ups as jobs. It listens on loopback only and guards against DNS rebinding and
  cross-origin posts; never accept a file path from the browser. `web-ui/` is its React and
  three.js front end; `npm run build` writes the bundle to `creature_lab/web/static/`, which is
  committed, so rebuild and commit it with any front-end change. Keep `web-ui/src/types.ts`
  and `decode.ts` in step with `server.py` and `scene.py`.
- `creature_lab/robots/batch.py` runs many simulations of one batch, here or in worker processes,
  behind one interface (`Simulations`), and reads the robot's files once (`once`). Anything that
  runs more than a few tests goes through it; results must not depend on the number of workers.
  Work handed to it is a function at the top of a module. The parent saves files, the workers
  never do: they end at once when the parent is gone.
- `creature_lab/robots/plugins.py` is the sandbox: disturbance, technique and fall-rule plug-ins,
  their registry and loader (numpy-only; plug-ins reach MuJoCo through the run's `World`).
  Plug-ins are code: load them only from `plugin_examples.py`, folders a person added
  (`robots plugins add`), `CREATURE_LAB_PLUGINS` and `creature_lab.plugins` entry points; the
  browser app and the MCP server never add a folder. `creature_lab/sandbox.py` is the public
  import surface. A new `Scenario` field joins `_ADDED` in `types.py` so old hashes hold.
- `creature_lab/robots/importer.py` turns a URDF, xacro or MuJoCo model into a robot pack with
  the built-in `hold` policy (MuJoCo's own parser; Collada meshes with the optional `import`
  extra). A model file is data: parse it, never run it, and never download from it. Every value
  the file does not give is assumed out loud, in `robot.toml`'s `[imported]` table.
  `holdcheck.py` (an arm's check-up) and `torques.py` (motor sizing) use MuJoCo like `rollout.py`.
  `draft.py` turns a robot described from its documents (shapes, masses, joints, a source per
  number) into a URDF and imports it; `robotcheck.py` checks any robot and draws it. Creature
  Lab ships no language model: the assistant writes the draft, these give it the format and the
  checks.
- `creature_lab/robots/recipe.py` is the regression test: a saved case, a pass rule and the
  reference's result (`save_test`, `run_test`; pure data, never code), `checkpoints.py` adds a
  policy file of the person's to a robot (merged into the pack's policies at load, never written
  into a bundled pack), and `web/regression.py` keeps the app's tests in one folder per user. The
  browser never names a path for a test: it sends a test's text or a plain file name inside that
  folder. A checkpoint's file is typed by the person, like an added robot's folder, behind the
  same guard header and checks.
- `creature_lab/robots/doctor.py` and `trace.py` find why a pack's policy does not walk: the
  doctor corrects one suspected setting at a time on a copy of the spec in memory, and the trace
  compares a recording from the training environment term by term. Neither ever writes the pack.
- `creature_lab/robots/watch.py` follows a training run: it only reads the run folder, adds each
  exported checkpoint through `checkpoints.py`, runs a fixed suite built from `recipe.py` tests and
  keeps `history.json`, `report.md` and `history.svg` in its own output folder.
- `creature_lab/robots/torchfile.py` reads a PyTorch `.pt` policy (a TorchScript export or an
  rsl_rl checkpoint) without PyTorch; `policies.TorchPolicy` runs it in numpy. A policy file is
  data like a model file: its pickle's names become inert records and are never looked up or
  called; only tensor bytes are read. Keep it that way (no `torch.load`, no `pickle.load` on a
  person's file).
- `creature_lab/robots/isaaclab.py` reads an Isaac Lab run (`params/env.yaml`, `agent.yaml`) for
  `robots init --isaaclab`, with a safe YAML loader (Python tags become lists or None; nothing is
  constructed). Isaac Lab orders joints breadth first through the robot's tree; keep that
  explicit. `creature_lab/robots/physics.py` reruns a check-up's saved runs under other physics
  settings (`Scenario.physics`, applied in `rollout.MujocoRobot._other_physics`).
- `creature_lab/robots/tracking.py` (numpy only) gives a maneuver's command over time and scores a
  run against it; `weakest.py` searches for the smallest toppling shove and each motor's margin;
  `hardware.py` (numpy only) judges saved runs of normal walking against the hardware;
  `tensorboard.py` writes TensorBoard event files by hand (no TensorBoard dependency). The
  reusable GitHub Action lives in `actions/robot-test/` and is audited by zizmor with the
  workflows.
- `creature_lab/robots/gait.py` and `reallog.py` (numpy only) read what runs record (feet,
  targets) and a real robot's log (CSV, NPZ, MCAP behind the `logs` extra); `scoreboard.py`
  writes a self-contained page from saved check-ups; `web/pushmaps.py` searches push maps in
  a thread for the app. A log or policy file is data: parse it, never run it.
- `creature_lab/robots/advice.py` (no simulator: it reads `checkup.json` only) turns a check-up's
  failures into what to change in training, named for mjlab, Isaac Lab and legged_gym. Check a
  framework's setting names against its source before adding or renaming one.
- `creature_lab/mcp_server.py` serves the robots and plug-ins to AI assistants (optional `mcp`
  extra, stdio). stdout is the protocol, so it never prints; its tools are plain functions on
  `Tools` (tested without MCP). It never accepts a robot's license for a person:
  `download_robot` returns the notice first.
- `docs/` explains user workflows, architecture, and roadmap.
- `scripts/` contains repo automation that should run before package dependencies are installed.

## Code Style

- Target Python 3.11+.
- Use Typer for CLI commands and Rich for human-readable terminal output.
- Use Pydantic v2 models for structured JSON data.
- Prefer small, explicit modules over broad abstractions.
- Preserve backend-agnostic behavior unless a command is explicitly backend-specific.
- Do not add dependencies without a clear reason and matching docs.
- Do not add Unity, Godot, Isaac, ROS, CUDA, databases, web frameworks, hosted dashboards, or
  generic agent orchestration for the MVP unless explicitly requested. The one requested
  exception is the browser app: FastAPI in `creature_lab/web/` and React/three.js in `web-ui/`
  (extras `web` and `robots`). Keep web code out of everything else, and keep the app local-only.
  The MCP server (`mcp` extra) was requested too; it exposes experiments to assistants and is
  not agent orchestration.

## Testing Guidance

- Add tests for meaningful code changes.
- Keep optional integrations behind extras and use `pytest.importorskip` where appropriate.
- Do not require network access, API keys, GUI interaction, or provider credentials for the
  default test suite.
- When changing saved artifacts, update tests and docs together.

## Documentation Guidance

- Keep the first-run path short: launcher first, direct `uv` commands second.
- Document public CLI behavior in `README.md`, `docs/GETTING_STARTED.md`, and
  `docs/CLI_REFERENCE.md` when commands change.
- Document editor behavior in `docs/BUILD_EDITOR.md` when build-mode controls change.
- Keep advanced backend/export details out of the first-run path unless they are required.
- Treat this file as living project guidance; keep it specific and concise.

## Local State And Safety

- Do not commit generated `runs/`, `outputs/`, local reports, GIFs, MP4s, `.venv/`, or
  `CLAUDE.local.md`.
- Treat user-provided JSON as untrusted input and validate before simulation.
- Do not print or commit LLM provider keys or other secrets.

## Git and Handoff

- Preserve unrelated changes and keep commits focused.
- Use the configured repository-owner identity.
- Do not add assistant names, co-author trailers, session links, or tool
  attribution to Git artifacts.
- Report what changed, what was verified, what was skipped, and remaining risks.


## Install and run contract

- Keep `run.bat`, `run.ps1`, `run.command`, and `run.sh` as the stable
  user entry points. They must keep the same `run`, `doctor`, `repair`,
  `docker`, `logs`, and `stop` actions where the application supports them.
- Use the `native-app-delivery` Codex skill when changing first-run setup,
  repair, Docker, or launcher behavior. That is an internal workflow name and
  must not appear in product copy or the public README.
- Keep shared install mechanics in `scripts/install-utils.ps1` and
  `scripts/install-utils.sh`. Preserve idempotent reruns, bounded transient
  retries, install locking, disk checks, user state, and `.setup/install.log`.
- Verify launcher changes with PowerShell parsing, `bash -n`, the focused
  delivery audit, and `docker compose config`. Do not run the full application
  test suite unless the change affects application behavior.
