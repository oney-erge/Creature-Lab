# Creature Lab — Grand Plan (single source of truth)

**Status:** active roadmap; the historical 0.2 plan below is implementation history. This document supersedes the three drafts in `docs/archive/some-plans/`
(final roadmap, streamlined controller roadmap, UI/UX plan) and the completed
[`IMPROVEMENT_PLAN_2026.md`](../archive/IMPROVEMENT_PLAN_2026.md). When those disagree with this
file, this file wins. Keep **one** active roadmap.

## Current priorities

0. **[The remaining plan](#the-remaining-plan-after-070)** (2026-12-07). Phase 7 shipped as
   0.6.0 and Phase 8.1 to 8.5 as 0.7.0. What is left before the soft launch is a short list of
   product gaps, the G1 training run, and gate A, which needs people.
1. Provide a supported compiler-free starter runtime on each platform actually offered; measure
   full download size and first use before making delivery claims.
2. Verify project controller/backend/seed persistence, replay, the editor's active gait, restored
   controller, failure lessons, counterfactual analysis,
   comparison, and experimental standalone replay with real browser and clean-machine journeys
   when permitted.
3. Expand the failure lessons with recorded, reproducible outcomes and a controlled-perturbation
   comparison. Keep body-only and controller-retuned experiments distinct.
4. Calibrate and document per-body/per-joint backend differences and steep-terrain diagnosis
   before suggesting behavioral portability or hardware readiness.

The autopsy skips indistinguishable controller counterfactuals and saves recorded trial evidence
in individual packs. Both failing controllers leave the cause undetermined. The editor can copy
a packaged gait for editing, restore supported controller snapshots, and display time-aligned 3D
comparisons. Project mode also saves the selected controller, backend, and seed; saved recordings
can be replayed after a gait-only body conversion. These changes require direct runtime verification
when permitted. The updated Windows preview is unverified; Linux and macOS previews are older.

## Historical 0.2 delivery summary

The hardening/adoption pass is complete in the working tree:

- **Trust:** finite/path-contained schemas, task-aware qualification, exact controller/policy
  snapshots, atomic run files, version-2 verified packs, and reproducible report commands.
- **Editor:** conflict-safe autosave, transactional reload, rotated nested transforms, draggable
  task targets, cooperative job shutdown, and real-browser process cleanup.
- **First result:** `curated` is the default showcase controller; promoted Zoo entries have
  executable score/fall contracts; unstable entries are labeled challenges.
- **Differentiator:** `autopsy` attributes controller/body-task/fragility/backend failures and
  emits a report plus reproducible pack; the Failure Zoo supplies intentional examples.
- **Release preparation:** version 0.2.0 metadata, cross-platform workflows, a clean-wheel smoke
  path, and a manual artifact workflow. Those historical checks do not verify later changes.

The older phase narratives below remain as implementation history. Statements that something is
"deferred" there are superseded by this summary and the current CLI reference when the feature
now exists.

---

## 1. The creature workbench

> **Creature Lab is a failure-first, local workbench for reproducible robot morphology
> experiments.** It helps investigate whether a failure came from the body, controller, task,
> fragility, or simulator—without requiring URDF or simulator code. Explanations are heuristic.

The classic workbench loop:

```text
Design → Run → Autopsy → Improve → Verify → Share
```

The classic editor follows this design workflow. The robot-policy workflow has its own entry
point in [Phase 8](#phase-8--walking-policy-regression-and-launch).

### What it is **not** (hard boundaries, agreed by all three source plans)

Creature Lab is deliberately *not* AgentGymnasium and not a simulation platform. Do **not** add:
multi-agent arenas, agent personas/memory, generic agent orchestration, challenge-generation
chat, world-building systems, leaderboards, cloud execution, hosted dashboards, real-time LLM
motor control, GPU-scale RL infrastructure, or a second frontend framework. An optional LLM may
*edit designs between simulations*; it must never drive the robot at simulation frequency.

---

## 2. The core problem this plan fixes

The engine is strong; the **product is confusing**. Concretely, today:

1. **The repo tells three different stories.** Overlapping roadmaps and three unmerged plan
   drafts make it unclear what Creature Lab *is* and what to do next. → Fixed by this document
   plus doc cleanup (Phase 0, done).
2. **The editor is a vertical folder wall.** `Start / Body / Selected part / Motion / Run /
   Metrics / Robustness` stacked in one narrow panel, basic and advanced controls mixed, raw
   file paths shown before you have a creature.
3. **Editing is fragile.** No undo/redo, no snapshots, delete/template-replace are one-click and
   unrecoverable, and every slider change rebuilds whole UI folders *and* the entire 3D scene.
4. **Running blocks everything.** Simulation runs on the UI thread and immediately plays back;
   no progress, no cancel, no scrubber, results shown as raw Markdown.
5. **A "target" doesn't steer the robot.** Tasks can score a target, but the built-in gaits
   (`sinusoid`, `cpg`) are open-loop and never turn toward it. `CreatureEnv` has the closed-loop
   substrate (observations, actions, target vector) but the normal `run`/editor path bypasses it.

Priorities below are ordered by *how much confusion they remove per unit of work*, which is why
UX and de-confusion come before the controller architecture.

---

## 3. How the three source plans were reconciled

| Question | Final roadmap | Controller roadmap | UI/UX plan | **Decision** |
| --- | --- | --- | --- | --- |
| Product name | "Robot Morphology Workbench" | "Git-native design debugger & qualification lab" | "creature-design workbench" | **Keep "Creature Lab."** Describe it in plain words (§1). No jargon rename. |
| Editor structure | Design/Diagnose/Improve | Build/Movement/Task/Run/Diagnose/Qualify/Export (7 tabs) | Design/Motion/Test (3 phases) | **Design / Motion / Test** (3 Python-owned phases). The extra concepts live *inside* Test. |
| Biggest lever | Adoption + guided mode | Controller architecture | Editor UX | **Editor UX + de-confusion first**, controller architecture second. The user's pain is clarity, not steering. |
| Controller work | "fix offline `ask`", real Gymnasium | Full `ControllerSpec`, target-seek, posture, qualify, autopsy | (mostly out of scope) | **Stage it.** Land the target-seeking controller and a shared runner as a *later* phase, not a big-bang rewrite. |
| Qualification | — | Flagship `qualify` feature | — | **Keep, but later.** Don't advertise "qualification lab" until `qualify` exists. |

Everything all three plans agree on — tabs, basic/advanced modes, undo/redo/snapshots, async
simulation with progress+cancel, playback separated from simulation, actionable diagnosis, run
history, incremental preview, a visual scorecard, and the AgentGymnasium boundary — is adopted
wholesale and is the backbone of Phases 1–2 below.

---

## 4. What already exists (don't rebuild it)

A large amount of the source plans is **already implemented**. Recorded here so no one re-proposes it:

- Portable `CreatureSpec` / `TaskSpec` / `EpisodeTrace` JSON; hashing and run manifests.
- PyBullet **and** MuJoCo backends behind one adapter contract.
- Controllers package: `sinusoid`, `cpg` (coupled oscillators), plus `pid` and `pose_seq`
  building blocks.
- `CreatureEnv`: a step-by-step `reset()/step()` loop with `ObservationSpec` / `ActionSpec`,
  position/velocity/torque modes, and an optional **target-vector observation**.
- Diagnosis, robustness sweeps, sim-to-sim gap, evolution (4 strategies), MAP-Elites archive.
- HTML + Markdown reports, GIF/MP4 export, URDF/MJCF export, best-effort URDF import.
- A Viser build editor with live 3D preview, part selection, body/part/motor editing, validation,
  simulate, robustness, and live project file-sync.
- Curated zoo, benchmarks with per-backend baselines, `doctor`, wheel install-tested in CI.

The gap is **product layer**, not simulation surface area.

---

## 5. Phased roadmap

### Phase 0 — De-confuse the repo ✅ (0.2.0)

- One authoritative roadmap (this file); the three drafts archived under
  `docs/archive/some-plans/`; `ROADMAP.md` reduced to a pointer; `IMPROVEMENT_PLAN_2026.md`
  banner-marked *Completed*.
- README leads with the plain-language "what is this" and the `Design → Move → Test → Understand
  → Improve` loop.

**Done when:** a newcomer reading the README and this file can state what Creature Lab is and
what to do next, and no two docs claim to be "the plan."

### Phase 1 — Editor foundation: safe, reversible, legible ✅

Landed in the pure `EditorSession`/`editor/history.py`/`editor/jobs.py`/`editor/playback.py`
layer first (fully unit-testable, no GUI), then wired into Viser (`editor/controls.py`,
`editor/live.py`).

- **Undo / redo / snapshots**: atomic history entries, named checkpoints, reset-to-template,
  dirty-state tracking (`EditorHistory`, `EditorSession`).
- **Basic / Advanced mode** as session state; Basic shows only the controls needed for a first
  successful experiment.
- **Safe destructive actions:** the session exposes the exact delete impact; the UI requires
  confirmation before delete / reload-with-unsaved-edits.
- **Design / Motion / Test phases** replace the folder wall; Open/Save/Import/Export live in a
  Project section; a persistent History section holds Undo/Redo/Reset/Snapshots.
- **Incremental preview** (`EditorPreview.refresh_overlays`): selecting a part only redraws the
  selection gizmo/CoM/support-width overlay, not the whole scene; picking a motor triggers no
  scene update at all. Structural edits (add/delete/mirror/template/undo/redo) still do a full
  rebuild, since topology can change.
- **Async simulation and robustness** (`EditorJobManager`): both run on a background thread with
  a live progress bar, elapsed time, and a Cancel button; the panel never blocks. `_simulate`
  and `robustness.run_trials` grew optional `on_step`/`should_stop` hooks (backward compatible)
  so a job can report progress and cooperatively cancel between physics steps/trials.
- **Playback separated from simulation** (`EditorPlayback`): a finished run loads into a
  Play/Pause + frame-scrubber + step +1/-1 + restart panel instead of auto-replaying inline.
- **Visual scorecard**: the Result panel leads with a score/displacement/fell/duration headline,
  followed by severity-tagged diagnosis cards (see Phase 2).

**Done when:** a beginner can pick a preset, tune it, simulate, read a visual result, and undo
any mistake — without seeing a file path or a raw phase value, and without the UI freezing. ✅

### Phase 2 — Guided design + actionable diagnosis (shipped subset)

Shipped:

- **First-run onboarding**: a *choose a creature* × *choose a goal* modal on a fresh `build`
  launch (goals: move forward / reach a target / stay balanced — backed by the task presets that
  already exist; climb/step/cross-gap goals are deferred until those task presets are exposed in
  the editor, see below).
- **Human-readable part labels** (`editor/labels.py`) and a part **hierarchy tree** (indented
  markdown, selected part bolded) shown above the part selector. The tree is currently
  display-only; selection still happens via the dropdown or clicking the part in 3D.
- **Actionable diagnosis**: each pattern shows *what happened · why · evidence · severity*, and
  patterns with a safe, bounded, deterministic fix (scale motor amplitude/frequency, reverse
  gait, apply a named gait preset, widen stance) get an **Apply fix** button — one undo step,
  re-simulate manually afterward. Not every pattern has an automatic fix (e.g.
  `no_ground_contact` needs geometry knowledge this can't guess); those still show the
  suggestion text only.
- **Integrated run history**: the Test phase lists recent saved runs (score/task/backend/age) with
  **Restore design** (undoable) and **Replay** (loads the trace into Playback) actions.
- **Simplified robustness**: Basic mode offers Quick/Standard/Thorough (5/10/25 trials); the
  result includes a plain-language verdict ("Robust", "Moderately robust", "Fragile") ahead of
  the raw numbers.

Deferred (real, but lower value per effort than the above, and riskier to get right without a
browser to iterate against): guided limb creation with a ghost preview, a visual phase-circle
gait composer, a kinematic (pre-physics) motion preview, and an explicit before/after comparison
view (run history covers restore/replay; a dedicated score-delta/overlay comparison does not
exist yet — reuse the existing `compare --html` CLI infrastructure in the meantime).

### Phase 3 — Make the target actually steer ✅ (shipped subset)

Staged, not big-bang, and scoped to what actually moves the "Done when" bar rather than a full
`ControllerSpec`/`CreatureEnv`-unification rewrite:

- **`TargetSeekController`** (`creature_lab/controllers/target_seek.py`): wraps the existing CPG
  with deterministic heading-error steering (body-frame target vector, differential left/right
  amplitude modulation by joint-id suffix), distance-based speed scaling, and a stop radius
  (defaults to the target's own radius). No learned model, no LLM — pure trigonometry over the
  previous frame's root pose. Verified with real-physics scenario tests (target ahead/left/right,
  stop radius, determinism) on **both PyBullet and MuJoCo** — see
  `tests/test_controllers.py` and `tests/test_mjcf_mujoco.py`. (MuJoCo's default MJCF actuator
  export makes `generate_quadruped()` a much weaker walker than PyBullet for the same gait — a
  pre-existing backend characteristic, not a controller bug, tracked in `KNOWN_ISSUES.md` — so
  the MuJoCo coverage checks the steering *math* directly plus determinism, rather than a full
  physical scenario.)
- **`--controller target_seek`** works everywhere the existing `--controller sinusoid|cpg` flag
  already did: `run`, `build`, `bench`, `robustness`, `sim2sim`, `qualify` — all route through the
  same `cli._make_controller`/`_simulate`, so this was additive, not a parallel path. (`evolve`
  has no `--controller` flag at all — its `--mutate controller` tunes the body's own `MotorSpec`
  gait parameters, a different, unrelated thing. An earlier version of this doc incorrectly
  listed `evolve` here.) A missing target now reports a clean CLI error (fixed a pre-existing bug
  along the way: raising `typer.BadParameter` from inside `_simulate` rather than a parameter
  callback exited silently with no message — and the *editor's* equivalent case, picking
  `target_seek` with a target-less task, is now caught by `EditorSession.status()` before
  Simulate is even enabled, rather than surfacing as a blank "Failed: " after a round-trip
  through the async job).
- **Editor**: a **Controller** dropdown in the Test phase's Run section
  (`EditorSession.controller`/`set_controller`, not undoable — it's a run setting, not part of
  the saved design) flows through `editor/live.py`'s async simulate/robustness jobs into real
  physics. Validated end-to-end against a live Viser server with real PyBullet.
- **Diagnosis**: a new `target_not_approached` pattern (task has a target, but net progress
  toward it is ~0) with a bounded Apply-fix (switch to `target_seek`).

Deferred: routing everything through one `CreatureEnv`-based shared runner (the CLI's existing
raw-backend-loop path and `CreatureEnv` already produce equivalent traces from the same backend
calls, so this would be an internal architecture cleanup, not a behavior change), posture/balance
PD control, and per-actuator force/torque/velocity limits with saturation recording. None of
these block the steering behavior itself; revisit if/when actuator realism becomes the active
need. (The portable `ControllerSpec` JSON artifact and `controller extract`/`controller scaffold`
commands, listed as deferred here in an earlier version of this doc, shipped in the Phase 4.5
audit pass below.)

**Done when:** a packaged quadruped set to `target_seek` visibly steers to targets ahead / left /
right and stops within the radius, deterministically, on both backends. ✅ — verified via
`run --controller target_seek`, the editor's live Controller dropdown, and real-physics scenario
tests on PyBullet; MuJoCo verified at the controller-math level per the note above.

### Phase 4 — Qualify + release trust (qualify shipped; release/CLI-split deferred)

- **`qualify`** (`creature_lab/qualification.py` + `creature-lab qualify`) combines a baseline
  run, a robustness sweep, and — for the `backend-portable` profile, or `--check-portability` —
  a cross-backend comparison into one pass/fail result with a named **primary blocker** and a
  recommended next test. Built-in profiles: `basic-locomotion`, `target-reach`, `push-recovery`,
  `backend-portable`. `--json` for machine-readable output. Composes `robustness.run_trials` and
  the same `_simulate` path `sim2sim` uses, rather than being a new isolated feature.
  Task-completion-time and actuator-saturation checks from the original sketch are omitted — the
  engine doesn't currently record either signal reliably (no actuator-saturation tracking exists
  yet, and there's no "stop early on success" concept), so a check would be fake precision rather
  than a real signal. Add them if/when Phase 3's deferred actuator-realism work lands.
- **Not done, and not something an agent session can do:** publishing `0.2.0` to PyPI (needs a
  maintainer with real credentials — this was already noted as out of scope in the pre-Phase-0
  `docs/ROADMAP.md`). Multi-OS CI, static versioned docs, and a refreshed demo GIF are real,
  buildable work that simply wasn't the highest-value use of this session relative to `qualify`
  and Phase 3's steering gap — worth a dedicated pass.
- **Not done:** splitting the ~2200-line CLI into command modules, and structured logging. Both
  are mechanical-but-risky refactors of a large, working, well-tested file for a maintainability
  win rather than a user-facing one — better done as their own focused change with nothing else
  in flight, not bundled into a session that already touched `cli.py` extensively for Phase 3/4.

### Phase 4.5 — Audit pass: bugs, gaps, and the ControllerSpec/design-pack extension ✅

A full re-read of Phases 1–4 against the running code (not memory), followed by fixing every real
bug and gap it found, plus the highest-value item from Phase 3/4's deferred lists.

Bugs fixed:

- **`fell` no longer depends on `task.reward.fall_penalty`.** `summarize_episode`'s `fell` used to
  read `trace.meta.score_summary["fall"] < 0`, which is silently `None`/wrong on any task that
  doesn't configure a fall penalty (most of the zoo). It's now orientation-based
  (`diagnosis.is_upright`/`first_fall_time`, root-part quaternion, reward-independent) whenever a
  `creature` is available — `qualify`, `robustness`, the editor, and `inspect` all pass one now.
  This was the most consequential bug found: a robustness/qualify pass could report 0% fail rate
  on a creature that was visibly toppling every trial.
- **Editor: `target_seek` without a target no longer fails with a blank "Failed: " message.**
  `EditorSession.status()` now reports the missing-target error (and a warning when the creature
  has no `l`/`r`-suffixed motored joint for `target_seek` to steer with) *before* Simulate is even
  enabled, instead of surfacing a stripped-empty exception message after a round-trip through the
  async job. `EditorJobManager` also gained a defensive fallback (`type(exc).__name__ ...`) for
  any future exception whose `str()` is empty.
- **`qualify`'s `target-reach`/`push-recovery` profiles now check task compatibility first.**
  Running `target-reach` against a target-less task (or `push-recovery` against a task with no
  damage/impulse event) used to run a full physics baseline and then fail confusingly on "target
  progress" with no target to progress toward. A new "Task setup" check short-circuits before any
  physics runs, with a clear message.
- **`list_recent_runs` no longer fully validates every trace.** The editor's Run History panel
  only needs 5 scalar fields per run; it was constructing full `EpisodeTrace`/`FrameState`/
  `PartPose` pydantic models (every recorded frame) just to list 8 rows. Now reads the same 5
  fields via `json.loads` + dict access.
- Corrected a stale doc claim (this file, `CHANGELOG.md`, `docs/CLI_REFERENCE.md`) that `evolve`
  supports `--controller target_seek` — it doesn't; `evolve --mutate controller` is a different,
  unrelated body-gait mutator.

Shipped, from Phase 3/4's deferred lists:

- **`ControllerSpec`** (`creature_lab/schema/controller.py`): the fourth portable JSON artifact
  alongside creature/task/trace — `type` (`sinusoid`/`cpg`/`target_seek`) plus type-specific
  tuning fields, unset fields falling back to that controller's own built-in defaults.
  `creature_lab/controllers/factory.py`'s `build_controller` turns a spec into a runtime
  controller callable; `extract_sinusoid_spec` migrates a creature's own `MotorSpec` gait into
  one. `--controller` now also accepts a path to a `controller.json` everywhere it already
  accepted a built-in name (`run`, `bench`, `robustness`, `sim2sim`, `qualify` — not `build`,
  whose Controller dropdown only offers the three names), and a new `controller` command group
  (`scaffold`, `extract`, `validate`) authors and checks them.
  `TraceMeta.controller` now records which controller produced a run (name or `.json` path), so a
  saved run is fully self-describing.
- **`creature-lab export-pack`** (`creature_lab/exporting.py`): bundles a run's creature, task,
  controller (reconstructed from `trace.meta.controller`, exact for built-ins and still-present
  `.json` paths, a flagged best-effort sinusoid extraction otherwise), and trace into one portable
  directory plus a `manifest.json` with reproducibility hashes — the "save controller.json /
  trace / manifest" half of this file's §7 definition of done.
- **Qualify in the editor**: a **Qualify** panel in the Test phase (`docs/BUILD_EDITOR.md`) runs the
  same `qualification.qualify()` as the CLI command, as a cancellable background job, against the
  in-editor creature/task without saving a run first.

**Done when:** every bug found in the audit has a regression test proving it's fixed, and the
Phase 3/4 deferred items judged highest-value (a portable controller artifact + design-pack
export) are shipped with the same real-physics verification rigor as the rest of this plan. ✅

### Phase 5 — Capability: gaits and control that actually work (Tiers 1, 2, 3 shipped)

Everything through Phase 4.5 makes the *tooling* around a creature strong — portable specs, two
backends, the editor, diagnosis, robustness, qualify, reports. What stayed thin was the
**creature's actual capability**: every built-in gait is open-loop (it never senses and
corrects), the improve loop's gait search was buried and its output was never saved as a reusable
artifact or shipped as a better default, and the closed-loop substrate (`CreatureEnv`) existed
with nobody driving it. The result at the time was a first run that shuffled ~1 m and a humanoid
that fell over in about a second, regardless of how good the rest of the product was. A follow-up
audit later found that the humanoid measurement was confounded by a PyBullet tree-order bug and
incorrect body/actuator defaults; the corrected result is documented after the tier history. This phase was the direct
answer to that, staged by what a real, working payoff requires:

- **Tier 1 — Optimize the gait (shipped ✅).** `creature-lab optimize <creature> --task <task>`
  runs the existing `evolve --strategy cmaes` search (motor amplitude/frequency/phase; morphology
  untouched) and saves the result as a portable `controller.json`
  (`creature_lab/controllers/factory.extract_sinusoid_spec`) instead of a throwaway evolved
  creature file. Measured, not assumed: **quadruped 0.57 → 1.97 (3.4x)**, **hexapod 0.54 → 1.68
  (3.1x)**, **worm 0.93 → 1.51 (1.6x)**, and **tripod −0.68 → 0.94** (its default gait was
  actually net-negative — worse than standing still — and optimization fixes that outright), all
  in ~100 CMA-ES evaluations (a couple of CPU-minutes). Every zoo locomotion creature (quadruped,
  hexapod, tripod, worm) now ships this as an additive `controller.json` alongside its unchanged
  `creature.json` — `zoo run <name> --controller optimized` opts in; nothing about the existing
  baked-in gait, regression baselines, or default behavior changed, so this is zero-risk to
  existing workflows. `zoo list` shows which creatures have one. At this stage the humanoid did
  not get one; that conclusion was superseded by the correction note below.
- **Tier 2 — Closed-loop balance (shipped ✅).** `PostureController`
  (`creature_lab/controllers/posture.py`, `--controller posture`) reads the previous frame's root
  orientation and applies PD feedback to correct forward/backward lean, instead of blindly playing
  a waveform — the same "read prev_frame, correct this step" pattern `target_seek` already uses
  for steering, now doing balance. This is what actually answers "the humanoid can't walk": Phase
  4.5's audit proved *any* nonzero open-loop gait topples it in under 3.3s regardless of stance or
  CoM tuning — no amount of gait optimization fixes a structural balance problem, only feedback
  does. Measured, not assumed: a static (uncorrected) stance falls at ~2.0s under a 400N forward
  push; with `PostureController`'s default gains it survives forward *and* backward pushes up to
  1200N and 8s of standing with no push at all, with only mild positional drift, never falling.
  Honest scope limit, found the same way: every hip/knee/ankle hinge this codebase generates is
  sagittal-only (`axis=[0,1,0]`) — there is no side-to-side (roll) balance joint anywhere, on any
  creature, so this controller structurally cannot correct sideways tipping. It measurably does
  not need to for the packaged lateral `push_recovery` impulse (passive stance already survives
  it), but a stronger lateral push still topples the creature regardless. See
  `docs/KNOWN_ISSUES.md` for the exact numbers and what a real fix would need (a new hip
  ab/adduction joint).
- **Tier 3 — Learned locomotion (shipped ✅, deliberately scoped honestly).** `creature-lab train
  <creature> --task <task>` (new optional `rl` extra: gymnasium + Stable-Baselines3 + torch)
  trains a real PPO policy and saves it as a `policy`-type `ControllerSpec` (a `controller.json` +
  a sibling `policy.zip` bundle, the same "artifact travels as a small directory" pattern
  `export-pack` already established). `CreatureEnv` itself was **not** changed - its
  `step()`/`reset()` are an older, already-tested 4-tuple/plain-obs API real callers depend on
  (`tests/test_env.py`) - instead a new `CreatureGymEnv` (`creature_lab/rl/gym_env.py`) wraps it
  as a real `gymnasium.Env` (proper `Box` spaces, split `terminated`/`truncated`), verified against
  gymnasium's own `check_env` compliance checker, not just "it runs." `PolicyController`
  (`creature_lab/controllers/policy.py`) then drives a loaded policy through the same
  `(t, prev_frame) -> targets` interface every other controller uses, so a trained policy composes
  with `run`/`qualify`/`robustness`/the editor exactly like `sinusoid`/`posture` do - it reuses
  `CreatureEnv`'s own (pure, backend-untouched) observation/action translation methods rather than
  duplicating that math. Measured, not assumed: a 100,000-timestep PPO run on the quadruped
  (~110s wall-clock) reached a mean episodic return **1.46-2.06x** a random baseline on the same
  env/eval seeds (two independent runs, direct-function and full-CLI). Scoped honestly, stated
  up front in the command's own help text: this is a working training loop with a measured
  positive result, not a promise of a polished walker — genuinely good learned bipedal walking is
  a real research problem, not a short-training-run outcome, and was not attempted with PPO here.

**Done when:** the zoo's default first impression is a well-coordinated gait, not a shuffle
(Tier 1 ✅); the humanoid can stay upright and resist a push instead of falling within a second
(Tier 2 ✅); and at
least one creature has visibly learned locomotion through `CreatureEnv` rather than had it
hand-tuned (Tier 3 ✅ — quadruped, measured 1.46-2.06x over random; bipedal walking remains future
work, not attempted by the RL tier).

#### Follow-up correction — a scoped humanoid walker

A deeper audit found that PyBullet link identities on branched, multi-level bodies had been
recorded in breadth-first order while the engine exposed them depth-first. The supposed humanoid
joint/contact evidence was therefore not trustworthy. After fixing that invariant, adding
horizontal feet, normalizing requested mass, allowing per-motor torque and gait center offsets,
and retuning, the packaged `humanoid_12dof` moves about **0.417 m in 5 s without falling** on
PyBullet and remains upright for a measured 30 s run. It is a slow open-loop stepping/shuffling
experiment with alternating foot contacts—not a polished or learned dynamic walker. The gait is
backend-specific (upright but slightly backward on MuJoCo) and eventually drifts laterally because
the body lacks hip roll DOFs. The editor uses this exact packaged controller when its body matches,
and its Back to Design action now pauses playback and restores the editable pose.

---

### Phase 6 — Sandbox, assistants and reach (started 2026-12-06)

**Why.** The 2026-12-06 review found low visibility for the robot check-up. These figures are the
starting point for Phase 6. [Phase 8](#phase-8--walking-policy-regression-and-launch) has the current
comparison with other tools.

| Measure | 2026-12-06 baseline |
| --- | --- |
| GitHub stars | 0 |
| Repository page, last 14 days | 11 views, 8 unique visitors (3 from GitHub, 1 from Google) |
| Release downloads | about one per file (the owner's own checks) |
| Recommended install (`uvx`/`pip`) | crashed: MuJoCo 4.1 removed `solmix` (fixed in 0.4.3) |
| Neighbours, for scale | microduck_rl ~3.0k stars, mjlab ~3.5k, mjswan ~380, humanoid-policy-viewer ~120 |

Two causes: almost nobody finds it (no launch, no shared link card, no way to try it without an
install), and what they find is a fixed menu: nobody can bring their own disturbance or fix
without editing Creature Lab. Phase 6 opens the menu, meets people where they already work
(notebooks, AI assistants, CI) and then tells one story to one audience.

**Audience.** People who train or test walking policies and the Open Duck Mini / Microduck community.
The notebook and creature workbench give students and hobbyists ways to try the same ideas.

**Measures** (checked weekly from GitHub traffic and PyPI): unique visitors per 14 days, stars,
PyPI downloads (without mirrors), notebook opens (Colab links), and how many people outside the
owner open an issue, a discussion or a plug-in. Targets for the first 90 days: 300 unique
visitors per 14 days, 100 stars, 5 plug-ins or robot packs from other people. These are targets,
not forecasts; they are revisited after the first launch post.

#### 6.0 Make the first install work ✅ (0.5.0)

- MuJoCo 4.1 compatibility (terrain copies only the contact fields the installed MuJoCo has),
  MuJoCo capped below 4.2, uv.lock on 4.1, and a weekly `newest-deps.yml` run against the newest
  releases and the newest MuJoCo past the cap, so a breaking release is caught before users meet
  it.
- README clips as animated WebP (16 MB of GIF to 8 MB), and the repository's social preview set,
  so a shared link shows the robot.

#### 6.1 Plug-ins: the sandbox core ✅ (0.5.0)

Three kinds, each a decorated function or class in an ordinary Python file
([SANDBOX.md](../SANDBOX.md)):

- **Disturbance**: acts on the world every 50 Hz step before physics (`world.push`, MuJoCo's own
  `model`/`data`, a seeded `rng`). Examples shipped: `moon`, `gust`, `random_kicks`.
- **Technique**: wraps the policy (observation in, action out; the policy may be called once per
  step, so recurrent policies stay correct). Examples: `sensor_noise`, `smooth_actions`.
- **Fall rule**: adds evidence to every explanation, and may explain a fall the built-in rules
  call unclear. Example: `fall_direction`.

Plug-ins work everywhere a scenario runs: `robots try` (new: one test in about a second),
`robots checkup --disturb/--technique` (every test, so `robots compare` measures the fix), the
app's What if menu (server-defined, no front-end change), Python (`creature_lab.sandbox`), and
MCP. Scenarios carry them as `disturbances`/`techniques` (left out of the hash while empty, so old
runs keep their hashes); runs record name, settings, source and the file's SHA-256. Sources:
the examples, folders a person adds, `CREATURE_LAB_PLUGINS`, and `creature_lab.plugins` entry
points (shareable with `pip`).

#### 6.2 MCP server ✅ (0.5.0)

`creature-lab mcp` ([MCP.md](../MCP.md)): list robots and plug-ins, download a robot only after
the person accepts its license, run a test, run a check-up, compare check-ups, explain a saved
run, and the template and folders for writing a plug-in. Answers are plain JSON; mistakes come
back as an `error` the assistant can act on. Listed afterwards in the MCP directories (6.8).

#### 6.3 Colab notebook ✅ (0.5.0)

`examples/sandbox.ipynb`: on a free CPU in about ten minutes, shove the example robot, write a
breeze, write a five-line balance reflex that keeps it up at 40 N where the plain policy falls at
20 N, prove it with the full check-up ("never falls" 9.4 N to 19 N, 2 tests better, none worse),
write a fall rule, and optionally the G1 after its license. No download is needed until then.

#### 6.3a The sandbox in the app ✅ (0.5.0, from a user test)

What a user test of the app asked for, in the app rather than the command line: *your own shove*
(strength, side and moment, checked against twice the check-up's strongest), the ⚙ settings of
every plug-in in the What if menu, **Prove a fix** (the whole check-up with a technique, compared
test by test with the plain one, which stays the main view) and **Share this result** (the
robustness card as SVG plus a README line). The designer's sliders show their units.

#### 6.4 Recipes: shareable experiments (moved to Phase 8.2)

A versioned recipe starts with one saved failure and its pass condition. See
[Phase 8.2](#82-save-a-failure-as-a-test) for the format, round trip and CI path.

#### 6.5 The challenge: "keep the G1 up" (after launch)

A fixed recipe on the 29-joint G1 and a score (strongest shove it never falls to, terrain and
damage tests passed). A submission is a technique file in `challenges/keep-the-g1-up/` by pull
request; CI runs the check-up in a container with no secrets and posts the robustness card; a
leaderboard page lists the cards. Submissions are code: CI runs them isolated, and only the owner
merges. The standing baseline is the two shipped policies.

#### 6.6 The online demo ✅ (0.5.0)

`.github/workflows/demo.yml` checks up the Unitree G1, the 29-joint G1 and the H1 on a fresh
Linux machine (their BSD 3-Clause and Apache-2.0 notices accepted with `--yes`), exports them
with `creature-lab app --export-static` and publishes the folder to GitHub Pages
(https://oneyerge.com/Creature-Lab/) on every release; nothing of it is committed. The export
carries `LICENSES.txt` with each robot's credit, notice and license text, linked from the page.
"Try it online" is at the top of the README. The Microduck's meshes are non-commercial and are
never published.

#### 6.7 Live in-browser sandbox (later, large)

MuJoCo's WebAssembly build and ONNX Runtime Web run the policy in the page: drag the robot to
shove it, sliders for grip and gravity, no install and no server. It doubles as an interactive
online demo. The Python analysis stays the reference; the browser shows live play and hands a
recorded run back for the full explanation. Prior art to learn from: mjswan, muwanx,
humanoid-policy-viewer.

#### 6.8 Story and outreach (moved to Phase 8.6)

See [Phase 8.6](#86-release-and-launch) for the public story and launch gates. The GitHub Actions
example ships with the saved-test workflow in [Phase 8.2](#82-save-a-failure-as-a-test).

#### Phase 6 guard rails

- Plug-ins are code: load only from the sources above; the browser app and the MCP server never
  add a folder; a plug-in that fails does not take the others down.
- A license is the person's decision: nothing accepts one on their behalf (CLI `--yes`, the
  notebook's `ACCEPT_LICENSE` and MCP's `accept_license` are the person's explicit choice).
- The Microduck's meshes are never bundled or published; online demos use BSD/Apache robots.
- Every answer says simulation, not hardware.
- Keep the first-run path short: the sandbox, MCP and recipes live below "Try it".
- Measure before claiming; the baseline table above is updated with each release.

**Definition of done for Phase 6:** without installing anything, a newcomer opens the notebook,
shoves a robot, writes a technique and sees a check-up prove or disprove it in ten minutes; an
assistant does the same through MCP; a plug-in or recipe can be shared with `pip` or a file; the
online demo shows a G1 check-up; and the measures are tracked weekly.

### Phase 7 — Your robot, today (started 2026-12-06)

**Why.** A gap review on 2026-12-06 asked what keeps Creature Lab out of a roboticist's day. The
check-up is good at one job: stress-test a trained walking policy and explain each fall. But a
robot only gets in with a trained policy and a hand-written `robot.toml`, only legs are
understood, nothing is live, and a new design has no way to learn to walk. The physics engine is
not the gap: MuJoCo runs the G1 and H1 well, and it is also a solver in Newton (the NVIDIA,
DeepMind and Disney engine). The humanoid creature failed on MuJoCo because of two things Creature
Lab owns: an open-loop gait with no balance feedback, and a crude creature-to-MuJoCo motor model
(see KNOWN_ISSUES). So we keep MuJoCo and build the workflow on top: describe or import a robot,
see it and poke it, check it, teach it to walk.

**Audience.** Roboticists bringing their own robot. The robot is legged (the check-up applies),
an arm (holding and motor sizing apply) or something new on paper (documents first).

#### 7.1 Import any robot, no trained policy needed ✅ (this change)

`creature-lab robots import FILE` takes a URDF or a MuJoCo model (MJCF) and writes a ready robot
pack.
- **What the import does:**
  - It finds the root and decides the base: free for a robot that stands on several feet, fixed
    for an arm. `--base` overrides the guess.
  - It copies the meshes and converts Collada meshes when `trimesh` is installed.
  - It reads torque limits and joint ranges.
  - It writes position servos with gains derived from each joint's torque limit and inertia.
  - It sets the default pose from a keyframe, or the zero pose clipped into each joint's range.
  - It places a free robot on the floor.
  - It lists every value it had to assume.
- **A built-in "Hold its pose" policy** needs no trained file.
- **A legged robot gets the check-up** suited to standing: shoves while standing, a weak motor
  and carried loads. Terrain, late commands and floor grip need a walk.
- **An arm gets a holding check:** loads at its tip, then a weak motor.
- **`robots torques` sizes the motors of any robot:** the torque each joint needs to hold the
  default pose and the worst of many poses, with and without a load, as a share of its limit.
- **Where it works:** the app's *Add your own robot* takes a model file as well as a pack folder,
  and the MCP server gets `import_robot` and `robot_torques`.

#### 7.2 Live play ✅ (this change)

*Play live* runs the robot in MuJoCo, in Python, in real time on one thread, and the app polls its
frame in the replays' pose and marker format. The controls:
- drag any part to push it (the part under the cursor is picked in 3D), or push it from a side;
- a slider per joint, followed at a servo's speed, with a torque bar per motor that turns amber at
  70% and red at its limit; a walking policy steps aside while you pose and comes back on request;
- load, gravity and grip while it runs;
- *Save this pose as its default*, for an imported robot.

Arms come to the app here: an arm's page is live play, with motor sizing following the load. One
robot is live at a time; an unwatched one stops. The online demo stays a recording: in-browser
physics (MuJoCo's WebAssembly build) remains 6.7.

#### 7.3 Documents to robot, through the assistant ✅ (this change)

Shipped as `draft_template`, `draft_robot`, `check_robot` and `show_robot` (MCP), and `robots draft`,
`robots check` and `robots picture` (CLI). A draft (`robots/draft.py`) is parts as shapes with
masses and joints with axes, ranges, torques and speeds, with a source for every number. It is
written as a URDF and imported (7.1), and the sources are kept in `robot.toml`.
`robots/robotcheck.py` finds parts overlapping at rest, motors that cannot hold the default
pose, a total mass far from the documents' and a robot that cannot stand, and draws a picture.
Guide: docs/DRAFT_A_ROBOT.md. What follows is the plan as written:

The assistant reads a person's datasheets and drawings and drafts the robot through new MCP
tools: `draft_robot` (links, masses, joint ranges, motors with torque, speed and gearing),
`check_robot` and `show_robot`. `check_robot` loads the model in MuJoCo and reports what is wrong
in plain words: mass and inertia that do not add up, joints past their range, parts that collide
at rest, a robot that cannot stand. `show_robot` returns a picture. Every number carries where it
came from ("datasheet p. 4" or "assumed"), and the assistant asks about what the documents do not
say. Creature Lab does not ship a language model; it ships the spec and the checks that a model
works against, which research on generating robot models shows are needed.

#### 7.4 Make it walk (after 7.3)

One command trains a walking policy for an imported legged robot on the person's GPU, with mjlab
or MuJoCo Playground on Linux or WSL. It exports the policy as ONNX with its metadata, so
`robots pack init` wires it, and runs the check-up on it. Together that closes the loop: describe
it, simulate it, train it, test it, fix it.

#### Phase 7 guard rails

- A model file is data: it is parsed, never executed, and an import never downloads anything.
- Every assumed value is said out loud: in the import summary, the pack file and the report.
- A robot's license is the person's to state; an import records "check the license of these files
  before sharing" until they do.
- Stay on MuJoCo. Do not build a physics engine or add a second engine for robots.

**Definition of done for Phase 7:** a roboticist with a URDF or a datasheet has their robot
standing in the app within minutes. They push it and move its joints live, see which motor runs
out of torque, and get a walking policy trained and checked up on their own GPU the same day.

### Phase 8 — Walking policy regression and launch

**Status:** final plan 2026-12-06; implemented 2026-12-07 as pull requests #99 to #102 (see
[Built, and not built](#built-and-not-built-2026-12-07)). The first implementation milestone, one G1
case that travels from browser replay to local rerun to a CI result, works: the 400 N case saved
from the existing check-up reruns on both G1 policies in 1.5 s and says *fixed*.

**Product Hunt tagline** · Stress-test robot policies in simulation.

**Product definition.** Creature Lab runs candidate and baseline walking policies through the same
MuJoCo tests, shows where their behavior differs, and turns a failure into a test the team can
rerun locally or in CI. The first engineering user already has a trained policy. Visitors and
enthusiasts start with a recorded case and learn the same workflow. Robot owners with a model
and no policy can use the standing and holding checks from Phase 7.

**Two usability priorities.** Make the first local experiment runnable from a fresh install
with the included example. Then make a saved case easy to reopen when a new checkpoint arrives.
The pilot measures completion of those two tasks separately. Reaching the replay, completing a
local run, and returning with another policy are different milestones. The scorecard below adds
two more: getting one's own policy to run ([8.4](#84-bring-a-real-robots-model-and-policy)) and
coming back with every new training checkpoint ([8.5](#85-follow-a-training-run)).

#### What other tools already cover

| Reference | What exists | Decision for Creature Lab |
| --- | --- | --- |
| [Rerun's MuJoCo policy evaluation](https://rerun.com/examples/experiment-loop/mujoco_policy_eval) | G1 ONNX comparisons, force/direction/seed matching, logged failure evidence and replay of matched episodes. | Make a selected failure an assertion-bearing file a team can rerun on a CPU and keep in its repository. Validate this whole workflow on an external policy. |
| [Berkeley Humanoid Lite Robustness Ladder](https://github.com/joses2017smjh/bhl-robustness-ladder), [Robot Reel](https://github.com/noteflowai/robot-reel) | Checkpoint qualification and portable replay for Berkeley Humanoid Lite. Robot Reel ships paired perturbation studies and inspectable offline evidence for other robot tasks. | Use portable replay and saved evidence as the baseline. Focus on the time and effort to go from a visible locomotion failure to a reusable test. |
| [Scenario Execution for Robotics](https://arxiv.org/abs/2409.07080), [ScenarioNet](https://metadriverse.github.io/scenarionet/) | Declarative and repeatable robot scenarios. ScenarioNet reconstructs scenarios from driving records for simulation. | Keep the test specification separate from the runner. Make one observed failure easy to reconstruct and turn into a targeted test. |
| [mjswan](https://mjswan.readthedocs.io/en/latest/), [Robotics Academy](https://jderobot.github.io/RoboticsAcademy/) | Live MuJoCo policy demos in the browser and guided robotics exercises, respectively. | Launch with a guided recorded example and a local experiment on the same case. |
| [Foxglove Comparison Mode](https://foxglove.dev/blog/compare-robot-recordings-across-runs) | Synchronized comparison of recorded robot runs. | Keep the in-app viewer focused on one test and its evidence. Use run exports to complement established telemetry tools. |

The differentiator to validate is a workflow an unfamiliar user can complete and a robotics
team can adopt: open the comparison, inspect a measured event, save exactly that case, and
rerun it with an explicit pass condition. General-purpose replay, perturbation sweeps and
browser simulation already have strong examples.

#### Where it stands: estimated scores

These are estimates from 2026-12-06, not measurements. They come from the code, the comparison
problems reproduced on the saved G1 results, and the tools above. The pilot replaces each one with
the measure in the last column. Definitions:

- *Ease* is the share of people who get there without help.
- *Benefit* is how much of the job an ideal tool would do.
- *Try* and *still using* are shares of the people who see it.
- A *junior* has 0–3 years of experience and knows Python and some MuJoCo or RL.
- A *senior* owns a walking-policy stack and its CI.

Each cell reads: today → after 8.1–8.3 → after the 8.4 policy doctor and 8.5 run watcher are added.

| Measure | Junior | Senior | Pilot measure |
| --- | --- | --- | --- |
| Ease: first result from the demo or the bundled sample | 60% → 85% → 85% | 70% → 90% → 90% | Finished without help; time to the first comparison |
| Ease: their own policy | 20% → 50% → **70%** | 40% → 75% → **85%** | From a training-run folder to a nominal result without help |
| Benefit to day-to-day work | 35% → 55% → 60% | 25% → 65% → **75%** | Users who save a case or gate a pull request with it |
| Would try it after seeing it | 30% → 45% → 50% | 10% → 25% → **35%** | Visitors who install and run the sample |
| Still using it a month later | 10% → 30% → **40%** | 5% → 30% → **45%** | Users who come back with another checkpoint |
| Novelty against the tools above | 55% → 70% → 75% | (same) | Pilot users name no tool that does the same |

After 8.1–8.3, the two lowest scores are bringing one's own policy and coming back. Both are
places where seniors already spend time. They move a policy from the training simulator into
another one (a routine sim-to-sim check before hardware). They also choose which checkpoint to
keep. The 8.4 policy doctor covers the first; 8.5 follows a training run for the second.

**How the measures are taken.** Creature Lab sends no telemetry, and Phase 8 does not add any.
The measures come from four sources:
- observed pilot sessions, by screen share or written report;
- GitHub traffic: demo visitors, clones and stars;
- PyPI downloads, not counting mirrors;
- public use of the GitHub Action, found by code search.

Ask; don't track.

#### The remaining plan after 0.7.0

Released on 2026-12-07: **0.6.0** (Phase 7: import, live play, documents to robot) and **0.7.0**
(Phase 8.1 to 8.5: the trustworthy comparison, regression tests and checkpoints, the policy doctor,
following a training run, the first minute). Pull requests #95 to #105 are merged; main matches
the tested stack exactly. Checking the release (R1) found three faults, fixed in #107 to #109; the
code fix in them (a model fingerprint that ignores line endings) is in main and ships with R4.

| # | Step | Who | When | Done when |
| --- | --- | --- | --- | --- |
| R1 | **Check the release.** Both release runs pass and publish to PyPI; the release smoke installs 0.7.0 on Linux, macOS and Windows with the same verdicts; the demo is rebuilt and passes its phone and no-WebGL check | Me | Done 2026-12-07 | Both release runs published. The first release smoke failed on all three systems: it raced PyPI's package index (#107); the checked-in G1 test carried a Windows checkout's model hash, and uv picked Python 3.15, which onnxruntime has no packages for (#108: the fingerprint ignores line endings, every `uvx` line asks for `--python 3.12`). The rerun on the published 0.7.0 passes on Linux, macOS and Windows with the same verdicts: the G1 test `fixed` on each, the strong-shove policy 4.155 m on each, install and sample 5 to 6 s. Both demos rebuilt; 0.7.0's passed at desktop width, phone width and without WebGL, and is live (its install line gains `--python 3.12` at the next demo build). #109 makes the same-answer check compare every pair of systems, and a fall by its time (a fallen body slid 2.7 to 3.3 m) |
| R2 | **The G1 training run.** mjlab's recipe for `standard`, trained again (same mjlab and seed, another GPU), every 50th iteration kept; `robots watch` on all 31 | Me | Done 2026-12-07 | None of the 31 matches `standard`, and the last is worse than iteration 1400 (a motor at 30% passes, fails, passes, fails as training goes on). The run is in `examples/watch/mjlab-g1-retrain`, in `docs/FOLLOW_A_RUN.md` and in the demo; the chart was redrawn to read at 31 checkpoints |
| R3 | **Gate A, people.** Two newcomers and two enthusiasts, with the script and record sheet in the launch kit (`gate-a-sessions.md`) | You (recruit, watch); me (fix what they find) | This week | Four sheets, nothing they got stuck on left |
| R4 | **The product gaps that matter before the soft launch**, in this order (below) | Me | Done 2026-12-07 | All six shipped: 1 to 3 in 0.7.1 (#110), 4 to 6 in 0.8.0. On the way: the sample's leaning checkpoint fell over before its shove (now it stands and falls to a 12 N shove), and the app aborted on a Linux computer with no display (now it picks OSMesa or EGL, or skips pictures). Checked in a real browser by `scripts/app_access_smoke.py` (a CI job) and `scripts/demo_smoke.py` |
| R4b | **The way in, and trust** (persona tests, round 3, below) | Me | Built 2026-12-07, not released | A policy trained with unitree_rl_gym, legged_gym, Isaac Lab or mjlab goes in as its own `.pt`; a check-up says what to train next; a comparison says which changes are beyond chance |
| R4c | **Isaac Lab runs and the physics check** (`init --isaaclab`, `robots physics-check`) | Me | Built 2026-12-07, not released | An Isaac Lab policy goes in with nothing written by hand; a verdict that changes with the simulator is marked fragile |
| R4d | **Release 0.9.0**: everything since 0.8.0 (the 0.8.1 fixes, R4b, R4c), a shorter README, a Getting started for roboticists, the docs regrouped (timeline below) | Me prepare; you merge and publish | Tuesday 2026-12-08 | On PyPI; the release smoke gives the same answers on Linux, macOS and Windows; the demo rebuilt |
| R5 | **Soft launch and pilot.** Post the drafts; run comparisons for anyone who sends checkpoints; stop rule after two weeks | You post; me run | Mid-January, 2 to 3 weeks | One outside team compares and reruns a case without help |
| R6 | **Gate B, then Product Hunt** on a Tuesday or Wednesday | You | Late January or early February | |
| R7 | **After launch:** the endurance study (8.7), "Open in Rerun", the push-recovery map, public robustness cards and the challenge (6.5), the in-browser sandbox (6.7) | Me, by pilot demand | | |

R4, the product gaps, in order (each from the plan above):

1. **Plain-word outcome labels** on runs and the replay: *Foot slid*, *Stayed up*, *Stopped moving* (8.3).
2. **Keyboard, reduced-motion and colour-independent use** of the new controls (the regression
   panel, the timeline pin, the sample button, the demo banner), checked by a browser test (8.3).
3. **One walkthrough** linking the three ways in: watch the recorded crash test, try the sample,
   test your robot (8.3).
4. **Ask at import what you have** (a model only, or a model and a policy) and show the check that
   fits (8.4).
5. **Record the rest of the inputs** a fair comparison needs: the initial state, the control
   timing and the pass rule's version, in check-ups and saved tests (8.1).
6. **A shareable view link** inside a saved test, for runs that are in a public demo (8.2).

Released: 0.7.1 (items 1 to 3, the cross-system fingerprint, Python 3.12 install lines, the
headless-Linux fix) and 0.8.0 (items 4 to 6, the followed G1 run). Next: R3, gate A with people.

An exploratory test of 0.8.0 in Chrome (2026-12-07; a first-time visitor, a normal user, one
who does not know what they are doing) found 33 things; 0.8.1 fixes the bugs and most of the
rest. Still open, small: the Microduck card has no picture until downloaded; the license dialog
does not point at its checkbox when the button is pressed early; a robot's run list is below the
robot cards in the sidebar; the report says every shove is sideways; a "what if" sentence omits
the new force; the app takes checkpoints one at a time (a folder of exports is CLI-only, `robots
watch`).

Persona tests, round 3 (2026-12-07; 0.8.1 candidate, real robot files from Unitree's
unitree_rl_gym: the Go2's URDF with Collada meshes, the G1 and its `motion.pt`). Scores, as
judged: easy to use 70%, useful 70%, would keep using about 45%, for someone who trains legged
policies in MuJoCo. The real gap was not the check-up. It was three things around it:

- **The way in.** A policy trained elsewhere had to be converted and its `robot.toml` written by
  hand; the built-in G1 (exactly unitree_rl_gym's robot and policy) could not take a checkpoint;
  a straight ONNX export of Unitree's LSTM passed `validate`'s 2 s trial and fell at 3.4 s.
- **The way forward.** A check-up said why it fell, not what to change in training.
- **Trust.** `compare` called a 3/4 to 2/4 change "worse" beside "p = 1.00", and called one-run
  tests better or worse; a noisy-gyro technique gave "4 worse, 4 better", all noise.

R4b, built in response (branch `agent/way-in-and-trust`, not released): `.pt` read without PyTorch
(TorchScript exports and rsl_rl checkpoints, MLP, LSTM, GRU, normalizer; Unitree's `motion.pt`
matches the shipped policy exactly); checkpoints on the built-in G1; `init --deploy` for
unitree_rl_gym's deploy config, and the robot file a scene includes; frozen-memory ONNX caught and
recurrent ONNX with memory inputs run; a ten-second trial; Train next (report, app, CLI, MCP) with
mjlab, Isaac Lab and legged_gym settings; p-values on every changed row, `--phases`, `--repeats`,
`--alpha`; `watch` on `model_N.pt`. With 16 phases and 5 repeats, two of the noisy gyro's ten
changes were beyond chance.

Next, in order, for the junior and senior roboticist:

1. **Read an Isaac Lab run.** Built (branch `agent/isaac-lab-and-physics`): `robots init FOLDER
   --isaaclab RUN` reads `params/env.yaml` (terms, scales, gains, limits, pose, Isaac Lab's
   breadth-first joint order) and names what a pack cannot run. On two public Isaac Lab Go2 runs
   (felipemohr/IsaacLab-Quadruped-Tasks, MIT) the flat policy walked first time on Unitree's own
   URDF; the rough-ground policy beat it on stairs and ramps (p = 0.01) and lost to it on side
   shoves and 40 ms delays. Not yet: Isaac Lab's `height_scan` (it subtracts an offset and clips),
   term clipping and noise, and doing it from the app.
2. **Is it the simulator?** Built (same branch): `robots physics-check`; 10 of the G1's 41
   verdicts are fragile. Not yet: in the report and the app, and `compare` marking a fragile
   regression.
3. **The push-recovery map** (from R7): survival by direction, strength and moment of the stride,
   one chart instead of a ladder.
4. **From an imported robot to training:** a better default standing pose (zero brought into each
   joint's range, not the middle of it: the Go2 crouched), and an mjlab task config written from
   the pack (actuators, gains, pose, sensors), so a robot imported from its URDF can be trained.
5. **A real robot's log beside the simulation:** the trace comparison extended to a recording
   from hardware (mcap or rosbag).
6. Small: MCP tools reject arguments they do not know (`force_n` ran an unshoved walk); a robot
   that is not downloaded answers four requests with 409 in the browser console.

Waiting for pilot demand, not before the soft launch: several cases in one test file (a folder of
tests already works), training reward beside robustness.

#### Release timeline (from 2026-12-07)

| When | What | Who |
| --- | --- | --- |
| Tuesday 2026-12-08 | Merge #114, #115, #116 and the release preparation in order; publish 0.9.0 from a `v0.9.0` release; the release smoke on three systems; the demo rebuilds | You merge and publish; me watch and fix |
| 2026-12-08 to 12-14 | R3, gate A: four people (two newcomers, two enthusiasts) with the kit; anything they get stuck on fixed in a 0.9.x | You recruit and watch; me fix |
| 2026-12-09 to 12-11 | The launch copy brought up to 0.9.0 in your voice (Product Hunt, soft-launch posts, pilot outreach) and a 40-second video: an Isaac Lab policy in one command, what to train next, real change or chance | Me draft; you approve |
| Tuesday 2026-12-15 | Soft launch, first wave (R5): the mjlab and Isaac Lab communities, robotics forums, and direct invitations to five labs to send a checkpoint (the comparison run for them) | You post; me run comparisons |
| Tuesday 2027-01-05 | Soft launch, second wave, after the holidays; pilot results written up | You post |
| Tuesday 2027-01-26 or Wednesday 01-27 | Gate B, then Product Hunt (R6) | You |

#### R8: what sets it apart (2026-12-08, built on `agent/set-apart`, not released)

The owner asked to build the gaps and the differentiators before the release. Built and tested:

| Item | Built | Checked on |
| --- | --- | --- |
| Command tracking | `tracking.py`, a *Following commands* family in every walking check-up, compare, report, app, Train next, `try --maneuver` | Unitree's G1 and H1 follow turns at 87 to 94%; the 29-joint G1's mjlab policies at 13 to 39%; the H1 never stands still |
| The weakest point and the push map | `weakest.py`, `robots weakest` (`--motors`), MCP `find_weakest_point` | Unitree's G1: 101 N from its left at one moment of the stride; knees need 17 to 20% of their torque |
| Ready for hardware? | `hardware.py`, `robots hardware`, report, app, MCP `hardware_check`; runs record joint facts and the ground's force | Unitree's G1: nothing stands out; the mjlab G1: worth a look (ankle heat and chatter) |
| Policies that see and remember | term `history`, `offset`, `clip`; Isaac Lab height scan and history; mjlab history | A public Isaac Lab Go2 height-scan policy walked first time |
| The app takes a training run | *Add your own robot*: model plus an Isaac Lab run or a deploy config | Server test |
| Robustness where people look | `robots watch --tensorboard`, `actions/robot-test` | Real TensorBoard reads the scalars; zizmor clean |

Then the rest of that list (branch `agent/real-world`, not released):

| Item | Built | Checked on |
| --- | --- | --- |
| Gait quality | `gait.py`, `robots gait`, report, app | Unitree's G1: even alternating steps; the mjlab G1: shuffles and is lopsided; the Isaac Lab Go2: a trot |
| Real sensors and motors | `Scenario.sensor_noise`, `motor_curve`; speed limits for the Unitree robots, URDF imports and Isaac Lab runs; Train next | At 400 N with real motors the small-shove G1 policy fails and the strong-shove one stands |
| Sim versus real | `reallog.py`, `robots real-log` and `export-log`; CSV, NPZ, MCAP (`logs` extra) | A simulated log with 40 ms delay reads as 46 ms behind; **no log from a physical robot yet** |
| The push map in the app | `web/pushmaps.py`, a card with *Find the weakest point* | Chrome, tests |
| A public page of policies | `scoreboard.py`, `robots scoreboard`; the demo build publishes it | Local demo rebuild |
| MCP unknown arguments | refused | test |

Not built: an mjlab training task written from an imported robot, a better assumed standing pose on
import, and the separate world-and-terrain sandbox repository.

#### What would set it apart next (after the launch, by pilot demand)

For junior and senior roboticists, in this repository (checking and comparing policies):

1. **Command tracking**: turning, sidestepping, stopping and changes of speed, scored by tracking
   error. Today every case walks straight ahead at one speed; this is the largest coverage gap.
2. **Find the weakest point**: a search over shove strength, direction, moment, floor and motor for
   the smallest case that topples the policy, saved as a regression test by itself.
3. **Ready for hardware?**: joint-limit hits, torque, speed and power peaks against the motors'
   ratings, foot impact forces, action jitter and a motor-heat estimate, per run and per policy.
4. **Robustness where people already look**: `robots watch` writing robustness per checkpoint to
   TensorBoard and Weights & Biases beside the reward curve, and a GitHub Action in the
   marketplace.
5. **Policies that see and remember**: Isaac Lab's height scan, observation history, and
   recurrent policies exported with their memory.
6. **Gait quality**: foot clearance, slip, symmetry, contact timing and cost of transport.
7. **Hardware profiles**: IMU noise, bias and latency, and motor torque-speed curves, per robot.
8. **A real robot's log beside the simulation** (MCAP or rosbag): the sim-to-real gap, term by term.
9. **The push-recovery map** (from R7), and a public page of published policies' check-ups.

In a separate repository, as discussed: **a world and terrain sandbox**. Procedural terrain
(stairs, gaps, slopes, rubble, soft or moving ground), materials (grass, gravel, ice), obstacles,
scripted events and several robots, built and played in the browser, exported to MuJoCo, mjlab and
Isaac Lab. Creature Lab would read its worlds as course packs (a model fragment, a size rule, a
start pose and a pass rule) through the course and plug-in interfaces it already has, so the two
stay separate products and the check-up gains every new world.

Not mine to decide: the three Dependabot pull requests (#87, #92 a security update, #93).

#### Built, and not built (2026-12-07)

| Step | Built (pull request) | Not built, or not verified |
| --- | --- | --- |
| 8.0 | Phase 7 (#95 to #98), released as 0.6.0; 8.1 to 8.5 released as 0.7.0 | |
| 8.1 | Recorded inputs (schema 2), inconclusive comparisons, three endings (walked, stalled, fell), case-seeded disturbances, one weakened motor for all policies, exact tests, CI exit codes, shoves from any direction, speed recovery (#99) | A pass rule's margin (the same decision on Windows, macOS and Linux is now checked on every release by the release smoke); rates are decided by `--tolerance` and shown with their p-value, not gated by significance |
| 8.2 | `save-test`, `test`, `checkpoint`, the app's panel (save, open, run on a checkpoint), CI example, badge, assistant tools (#100) | Nothing left from the plan: the view link (`--view`, case links that survive a rebuilt demo) shipped in 0.8.0, and the recorded 400 N case is checked in as `examples/regression/g1-shove-400N.test.json` with its link |
| 8.3 | The demo opens on the recorded pair with a sentence, stills and the numbers; `robots sample` (#100); the first-difference pin, measured-versus-reading labels, the in-app sample button, the notebook section, phone width and no-WebGL checked in a real browser (pre-release PR) | Comprehension tests with newcomers (R3); the notebook in real Colab (the commands were run locally). Plain-word labels, keyboard, reduced motion and colour-free reading shipped in 0.7.1 and are checked in CI |
| 8.4 | `robots doctor`, `validate --trace`, `record-trace`, `init --run`, `diagnose_policy` (#101) | Reading an Isaac Lab run's settings; a control period other than 50 Hz; a quaternion order; no external mjlab or Isaac Lab policy tried yet |
| 8.5 | `robots watch` with `history.json`, `report.md`, `history.svg` and a recommendation (#102); the chart and recommendation in the app (pre-release PR) | Training reward beside robustness. A real training run is followed (R2, `examples/watch/mjlab-g1-retrain`). No export hook is needed: mjlab exports at every save, and `copy_exports.py` keeps each version |
| 8.6 | README leads with the workflow; launch drafts in `Creature-Lab-launch-kit/` (outside the repo) | Every launch gate that needs other people or other machines (`gates.md` lists each) |
| 8.7 | Not started, by design: it waits for launch and for hardware data | |

#### Order of work

| Step | What ships | Estimate | Release |
| --- | --- | --- | --- |
| **8.0** | Phase 7 merged (#95 → #96 → #97, then this plan), because Phase 8 builds on its check-up, analysis and import code. The owner merges and publishes. | 1 day | 0.6.0 |
| **8.1** | A trustworthy comparison | about 1 week | |
| **8.2** | Save a failure as a test, reopen it with another checkpoint, the GitHub Action | about 1.5 weeks | 0.7.0 |
| **8.3** | The demo opens on the case, the bundled sample, the phone fallback | about 1 week | |
| **8.4** | Policy doctor, the Isaac Lab path, the trace check | about 1.5 weeks | 0.8.0 |
| **Pilot** | Soft launch at gate A; it recruits the pilot users | 2–3 weeks | |
| **8.5** | Follow a training run, built during the pilot | about 1 week | 0.9.0 |
| **Launch** | Product Hunt at gate B; the owner posts | | |

Estimates are working time for one stream of implementation and are revised after 8.1. Holiday
weeks are avoided: the soft launch lands in mid-January 2027 and Product Hunt in late January or
early February.

**Stop rule.** Two weeks into the soft launch, check whether any pilot user has saved a case and
rerun it on a second checkpoint. If none has, pause before Product Hunt and revisit the
definition with what the pilot showed.

**Start here: the first pull request of 8.1.** It changes `compare.py`, `checkup.py`,
`analysis.py` and `types.py`:

1. **Record what makes check-ups comparable.** Each check-up records:
   - the command;
   - the model and pack fingerprints;
   - the simulator and Creature Lab versions;
   - the tested levels;
   - the weakened joint.

   `checkup.json` moves to schema 2. An older file compares as inconclusive, with "rerun with
   this version".
2. **Check those fields when comparing.** An unintended difference makes the comparison
   **Inconclusive** and gives the reasons. The policy and the techniques are the treatment under
   test.
3. **Seed random disturbances from the case.** The seed comes from the case identity, not the
   policy, technique or title. This applies to new runs only; saved hashes stay.
4. **Weaken the same joint for both policies.** The weakened joint is recorded. Where it
   differs, those tests compare as inconclusive. `--weak-joint` pins it, and a check-up of
   several policies at once uses the first policy's choice.
5. **Report outcomes separately**: fell, got up, stalled and walked, with distance and speed. A
   stall is never reported as "fell" or "walked".
6. **Test every acceptance case below.** That includes a checkpoint compared with itself and the
   saved G1 results.

Speed-recovery checks and shove directions follow in the second pull request.

#### 8.1 Make a comparison trustworthy

- Reuse the saved [`Scenario` and `RobotRun`](../../creature_lab/robots/types.py) and the app's
  [matched-shove logic](../../creature_lab/robots/checkup.py). Give each resolved case a stable
  identity independent of its display title and policy. Store the model and pack fingerprints,
  simulator and control timing, initial state, command, resolved disturbance and seed, and
  pass-rule version. Record the checkpoint and technique as the treatment under test. Pin other
  inputs, including which joint is weakened. Treat a policy-selected weak joint as an exploratory
  result until both policies run against the same joint.
- Make random disturbances independent of which checkpoint is used. The current plug-in seed
  follows `Scenario.digest()`, which includes policy and technique. Use the same seed and reset
  for both arms, and log when and how the perturbation was actually applied. Preserve existing
  run hashes and use saved legacy results for replay. A strict comparison with incompatible or
  missing inputs reports **Inconclusive** alongside the reasons. Execution errors are separate.
- Separate the test result from the observed behavior. Record completion/progress, tracking,
  falls, get-ups and stalls. For walking, start with a nominal progress and tracking check plus
  a sustained return toward the pre-shove forward speed after the push. Declare the measured
  quantity, thresholds and time window in the recipe. Give standing and arm tests their own
  pass conditions. The 30%-strength G1 ankle example is a test of these definitions. The original
  covered 0.96 m and kept moving slowly, while the stronger-shove policy covered 2.45 m and then
  stopped. Show both measurements.
- Use deterministic cases for the fast CI suite. For robustness studies, predeclare a matrix of
  forces, sides, timings or seeds and a practically meaningful change. Compare the same cases
  across policies and retain each outcome, even when only example videos are stored. Repetition
  of an identical case checks reproducibility. The historical G1 side-shove comparison stayed
  up 7/8 versus 3/8 at 400 N and 12/24 versus 3/24 across the selected 400–700 N scenarios. Show
  the per-force counts and label them as results for these checkpoints and scenarios. A study
  of generalization needs held-out cases and, for training claims, independently trained seeds.
- **How "worse" is decided.** In CI every case is deterministic and is decided on its own. A
  regression is a case the baseline passes and the candidate fails, reported with both measured
  values. Rates from robustness studies are reported as counts with an exact test, for example
  12/24 against 3/24 (p = 0.01). As built, a shove strength's verdict follows the change in its
  cost against `--tolerance` (default 0) and the p-value is shown beside it; it does not gate it.
- **Shove from any direction.** Today a shove comes from the left or the right only. Rerun's G1
  example pushes from eight directions. Replace the side with an angle, as a new `Scenario` field
  added to `_ADDED` so old hashes hold. The check-up's fixed suite gains front and back shoves.

**Acceptance.**
- The same checkpoint passes against itself.
- A known bad outcome triggers a regression.
- Each of these produces an inconclusive comparison:
  - a valid speed change;
  - a changed joint;
  - missing required cases;
  - a check-up from before schema 2.
- A random disturbance generates the same scheduled inputs across checkpoints.
- The CLI and app agree on outcomes, including a stall that stays upright.
- The bundled cases give the same decision on Windows, macOS and Linux. Where a measured value
  differs between platforms, the report shows both values and the pass rule's margin.

#### 8.2 Save a failure as a test

- Add **Save as regression test** on the selected replay. Start with one recorded shove. Export
  a small, versioned recipe containing the case settings, required assets by reference and
  fingerprint, and a pass rule. Include a recorded view link where one can be shared and the
  local rerun command. Use the same recipe schema for one test and the suites planned in 6.4.
  Files are portable and inspectable. Bundling models, weights or traces is an explicit export
  choice, subject to their licenses. Recipes resolve plug-ins already trusted by the user.
- Give the recipe one runner for the browser and CLI. Reuse [`robots try`](../../creature_lab/robots/cli.py)
  for the single-case path and feed the result into `robots compare` with explicit policy selection.
  First demonstrate exporting the 400 N case with a no-fall rule and rerunning it against both
  checkpoints. Add the speed-recovery assertion once the baseline and recovery thresholds have
  been tested. The report points to the test, the failure timestamp and the evidence used to
  decide the result.
- Supply a CPU-only GitHub Actions example with a read-only job summary, downloadable result and
  distinct outcomes for pass, regression, inconclusive inputs and execution failure. Start
  with trusted example assets. Reuse the existing CLI comparison for machine-readable output.
  Set a runtime budget from measurements of the single-case path. Offer a README badge showing
  "pass" or the number of regressions. It links to the result and to Creature Lab, so every
  repository that uses the Action points new users here.
- Add **Open saved test** and **Run with another checkpoint** to the local app. Reopen a recipe
  from a file picker or the user's most recent test. Restore the case and its verified baseline
  reference. The user selects a candidate and can inspect what will stay fixed before running.
  If an asset is missing or the candidate is incompatible, explain the field or file to fix and
  keep the test open. Store only the recipe and local references, reusing the existing runner
  and results storage. Accept validated recipe contents through the browser, and resolve assets
  through the local robot library. The same recipe remains usable in the CLI and CI.

**Return-use check.** After restarting the app, a pilot user reopens the case, supplies a second
checkpoint and gets a comparison without reentering the shove or the pass rule. The same case
and inputs give the same decision in the app and headless runner. Observe this at least once on
an external policy and measure how long the return run takes to start.

#### 8.3 Give visitors a useful first minute

Open the public demo on the recorded 400 N side-by-side replay. Keep a single prominent action
to play it and reuse the existing URL-fragment support to link to the case. Show a sentence in
ordinary language about what changed. Pin the shove and the first observable difference on the
shared timeline. Let a click reveal the measurement, units and assumptions. Use labels such as
*Foot slid*, *Stayed up* and *Stopped moving*. Distinguish what the run measured from an
interpretation. A [robot fault-diagnosis study](https://link.springer.com/article/10.1007/s12369-025-01219-4)
compared interfaces and replay presentations, with mixed results for replay. Test comprehension
on the actual Creature Lab demo.

| Entry | First useful result | Next action |
| --- | --- | --- |
| **Watch the crash test** | Anyone can tell which robot recovered and what the recorded evidence shows. | Open the exact replay at the shove or inspect the measurements. |
| **Try an experiment** | An enthusiast runs a bundled balance test locally and changes the shove strength. | Compare against the original, save the case, or choose the full G1 sample. |
| **Test my robot** | A trained policy gets a nominal validation result and an initial check-up. A model alone can get a standing or holding check through Phase 7. | Add a second checkpoint, or inspect the model assumptions and save a check. |

One walkthrough links the three entry points. The recorded comparison and its verdict remain
readable on a phone and without WebGL through a video or still image and text. Verify keyboard
playback and timeline controls, reduced-motion behavior, and labels that convey outcomes without
color. Show the license and expected download before first local run. Keep results accessible
after a download or simulation failure, with a specific retry or fix.

On a fresh local install, **Run the sample test** should use the repo's Apache-2.0
[stick biped](../../examples/robot-pack/README.md). Package the existing model and policy with
the app and use a pinned standing-shove comparison from the
[sandbox notebook](../../examples/sandbox.ipynb) as the starting point. Label it as a simulated
standing-balance exercise. Leave the recorded G1 walking comparison as the public demo and
provide a separate setup step for running it locally. The bundled example uses the same recipe,
comparison and replay workflow. Start by showing one result and a single control for shove
strength. A new user can explain the result, change the setting, and save the rerun in the app.
Target two minutes from opening the installed app to the first completed comparison. Verify it
with robot downloads unavailable, and time installation separately on clean machines. Move the
[Colab notebook](../../examples/sandbox.ipynb) to the same recipe workflow, so *Try an
experiment* also works with no install.

#### 8.4 Bring a real robot's model and policy

Pilot one supported mjlab export path and two checkpoints from one external project while the
single-case workflow is being built. Add Isaac Lab as the second path: it has the larger user
base. Publish the exact pack and dependency versions used in the walkthrough, and make the sample
available without training a policy.

**Policy doctor: from a training run to a policy that walks, or the reason it does not.** The
weakest estimated score is getting one's own policy running: 20% of juniors and 40% of seniors
manage it without help today. The usual failure is silent. The policy runs, the robot falls,
and nothing says why.

- **Read the training run, not a hand-written file.** `robots init RUN_FOLDER` reads what the run
  already saved. For mjlab that is its ONNX metadata, which `init` reads today. For Isaac Lab it
  is the run's saved environment and agent settings. Together they give the observation terms and
  scales, action scale, joint names, default pose, gains and control period. Every value it
  cannot read is assumed out loud, as Phase 7 does for models.
- **When the policy does not walk, try the known mistakes.** `robots doctor ROBOT` runs a short
  nominal walk. If the robot falls, drifts or stops, the doctor reruns the walk with one suspected
  mistake corrected at a time:
  - joint order; Isaac Lab's documentation warns that
    [physics backends order joints differently](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/joint_and_body_ordering.html)
    and that mixing the two orders fails silently;
  - quaternion order, where the policy observes one;
  - the sign of projected gravity;
  - action scale and the default pose;
  - control period and PD gains;
  - command order and scales;
  - a missing last-action term.

  It reports the one change that makes the robot walk, with the distance before and after and the
  `robot.toml` line to edit. When no single change helps, it reports what each attempt measured.
  It suggests; it never edits the pack. Budget: under two minutes on a laptop CPU, measured.
- **A reference trace pins it down.** Optionally, the user records a short trace in the training
  environment: observations, actions and joint targets, with names. A small recorder for mjlab
  and Isaac Lab ships with the docs. [`robots validate --trace`](../ROBOT_PACKS.md) compares the
  two runtimes field by field. It names the first joint or field that disagrees, with the
  expected and measured values and the likely setting to check. OpenHorizon provides one
  concrete [ONNX parity example](https://github.com/openhorizon-labs/asimov-v1-policies).

**Acceptance.** Start from a correct G1 pack and inject one mistake at a time: swapped joint
order, flipped gravity, a wrong joint-velocity scale, a large action scale. For each, the doctor
names that mistake as the change that restores walking. (As built: a quaternion order and a control
period cannot be tried, and a doubled action scale does not stop the G1 policy walking, so there is
nothing for the doctor to find; the tests use six times.) The correct pack gets a
clean result. One external mjlab policy and one Isaac Lab policy go from their run folders to a
nominal result. The only hand edits allowed are ones the doctor named.

For a model-only import, use the Phase 7 guide and show the source or assumption for scale,
mass, joint limits, torque and default pose next to the result. Ask at import which input the
user has, then show the relevant check. A [survey of URDF users](https://arxiv.org/abs/2302.13442)
identified documentation, model coverage and tooling gaps. Validate this path once with a
model provided by a robot owner. Name uncalibrated parameters and scope every verdict to the
simulation. Use a pinned, permissively licensed sample for the public walkthrough.

#### 8.5 Follow a training run

After 8.1–8.4, the lowest estimated score is coming back: about 30% of users would still use
Creature Lab a month later. 8.2's **Run with another checkpoint** makes a return possible. This
step makes it automatic, at the moment a team chooses which checkpoint to keep.

- **Watch the run.** `robots watch RUN_FOLDER --against BASELINE` notices each new exported
  checkpoint. It runs the team's saved tests (8.2) and a short fixed suite: a nominal walk, a few
  matched shoves, one weakened motor and one low-grip floor. Each checkpoint adds a row to the run's
  history. It runs on the CPU beside GPU training, with a measured budget of under two minutes per
  checkpoint. mjlab writes its ONNX file when training ends, so ship a small hook for mjlab and
  Isaac Lab that also exports at every save. The watcher only reads the run folder. Results go
  to Creature Lab's own results folder.
- **Robustness over training.** The app and the report chart each test across checkpoints. The
  training reward sits alongside when the run's logs provide it. The chart marks the checkpoint
  where a test first got worse, and one click saves that case as a test (8.2).
- **Which checkpoint to keep, with reasons.** Recommend the latest checkpoint that passes
  everything the baseline passes. When a different checkpoint is more robust, show both, for
  example "1200 stays up at 550 N; 1500 does not; both pass everything else". Reward is a poor
  basis for choosing, and in practice the choice is often made by
  [trial and error](https://arxiv.org/abs/2504.15414). [RoboGauge](https://robogauge.github.io/complete)
  (RSS 2026) chooses among one quadruped's policies with sim-to-sim tests. Creature Lab makes the
  same check a routine step for any robot pack.
- **A launch asset.** If the intermediate checkpoints of the G1 run (`scripts/mjlab_g1`) are still
  on disk, export them and show the public demo's robustness-over-training chart from them.
  Otherwise, use the next training run.

**Acceptance.** Use a run with at least five exported checkpoints:
- The history shows every test for every checkpoint.
- The recommended checkpoint matches a manual `robots compare`.
- A test that got worse is saved, then rerun headless, with the same decision.
- One pilot user leaves the watcher running through a real training run and opens the result.

#### 8.6 Release and launch

- Lead the README with the exact recorded comparison and a path from the fresh package to the
  first result. Link the robot-pack guide, advanced tools and model-only import from that path.
  Update the G1 evaluation notes when the metric and paired reporting are ready. Publish the
  versions and measured first-run download size and time for supported platforms.
- **Launch gates, in three stages.** Record where people get stuck at every stage.
  - **Gate A: soft launch.** Posts go to the mjlab and Open Duck communities, r/robotics and
    Show HN. Before posting:
    - The published package installs and reaches a useful result on clean Windows, macOS and
      Linux.
    - The packaged app, its replay and a headless recipe rerun all work.
    - Two non-robotics newcomers explain the recorded result correctly without help.
    - Two enthusiasts run a local variation from the repo instructions.
    - The first replay takes under a minute. The bundled sample comparison finishes within two
      minutes of opening the installed app. Setup and the optional G1 download are timed
      separately.
  - **Gate B: Product Hunt.** Gate A, plus:
    - At least one external robotics user compares two of their own checkpoints without help,
      then reruns a saved case on a third.
    - 8.1's acceptance holds on all three platforms.
    - No open issue makes a verdict wrong.
  - **Gate C: 1.0.**
    - Three external robotics users compare their own checkpoints.
    - One robot owner gets through model import and an assumptions review.
- **Finding pilot users.** The soft launch is how the pilot is recruited. Offer to compare two
  checkpoints for anyone who shares them, and send back the result. The owner contacts people;
  drafts are prepared. Start with:
  - the Open Duck Mini and Microduck community, who use Pollen's published policies;
  - mjlab users, through its GitHub discussions;
  - authors of public G1, H1 and Berkeley Humanoid Lite policies.
- **Targets for Product Hunt day**, revised after the soft launch: five people outside the
  project have compared policies of their own, and the repository has 100 stars.
- **During the pilot, measure:**
  - completion and time from the replay to the first local result;
  - from a saved test to a new checkpoint;
  - from a training-run folder to a nominal result (8.4);
  - how many pilot runs keep `robots watch` running to the end (8.5);
  - where people leave the flow.

  Use these observations to choose follow-up work.
- **The Product Hunt page.** The gallery is the matched replay, the evidence at the failure
  timestamp, the CI result and the robustness-over-training chart. A short walkthrough video
  uses the same case. Drafts are prepared; the owner posts.
  [Product Hunt page guide](https://help.producthunt.com/en/articles/17834537-4-build-your-product-page)

#### 8.7 Physics research after launch

Use MuJoCo and the same saved tests to build a **push-recovery map with model uncertainty**.
The question is where a policy recovers, and how much the answer changes across plausible robot
and floor parameters. A force sweep is a starting point. The harder work is matching measured
behavior on real hardware and publishing the evidence, parameter bounds and held-out cases so
others can reproduce the comparison.

1. **Simulate one robot and two checkpoints.** Start with lateral pushes on flat ground. Record
   the application point, duration and force history. Compare the applied impulse per unit mass
   (N·s/kg) at measured foot-contact events, with the same triggering rule across checkpoints.
   Report recovery, stall and fall, and show time to regain forward motion. Refine around changes
   in outcome while retaining disconnected failure regions. Every sampled case opens a replay
   and can be saved as a regression test. Published work shows recovery can depend strongly on
   when a push lands within the gait cycle. [Legged recovery study](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full)
2. **Show what the physics evidence supports.** Use the existing extrapolated center-of-mass
   balance estimate on flat, approximately constant-height sections, alongside foot contacts,
   slip and actuator saturation. Label its assumptions. Test a proposed explanation by changing
   one model parameter at a time, such as floor friction or command delay, and replay matched
   cases. Show whether the outcome persists across the declared bounds. [Dynamic stability model](https://pubmed.ncbi.nlm.nih.gov/15519333/)
3. **Check against physical data with one partner.** Start with read-only logs of normal walking
   or a public dataset with the necessary signals. Document time alignment, measurement quality
   and which parameters can actually be identified. Fit one bounded parameter, such as the
   effective command-to-motion delay when timestamps support it. Compare the fitted and default models
   on held-out runs using a predeclared signal and error metric. A recovery map earns a hardware
   comparison only where measured perturbation inputs and outcomes are available. Keep
   unobserved cells and uncalibrated quantities explicit. Prior work already uses systematic
   parameter identification across actuators and full robots. [Bjelonic et al.](https://arxiv.org/abs/2509.06342)

**Second study: will it last a whole session?** A 10-second test cannot see a motor that
overheats or a battery that sags after minutes of walking. A more aggressive checkpoint can pass
every short test and still fail this way. Published robots hit this limit:
- Without a thermal reward, Disney's Olaf drove a neck actuator to 100 °C within
  [40 seconds](https://arxiv.org/abs/2512.16705).
- [FALCON](https://arxiv.org/abs/2505.06776) reports humanoid wrists overheating under sustained
  torque, and a sim-to-real gap in actuator endurance.
- Recent work on [temperature-limited and battery-limited legged locomotion](https://arxiv.org/abs/2611.22231)
  plans around the temperature each motor heads for.

1. **Estimate from runs already saved.** Work out each motor's heat from the recorded torque and
   speed: copper losses from the current, which is torque over the torque constant, plus
   friction. Feed it into a two-node thermal model, winding and housing, as in
   [online motor-temperature estimation](https://arxiv.org/abs/2407.08055). Add the battery's sag
   under the summed current. Report the temperature each motor heads for and the minutes until it
   reaches its limit, without simulating those minutes. Parameters come from datasheets with
   their sources, or are assumed out loud.
2. **Simulate the consequence.** Reduce a motor's torque as it heats and run a long walk. Compare
   checkpoints on minutes to the limit, and on whether the policy keeps walking once a motor
   loses torque. This also gives Phase 7's motor sizing a continuous rating beside the peak.
3. **Calibrate from logs the robot already writes.** Many robots log motor temperature with
   current or estimated torque, including Unitree's SDK and Dynamixel servos. Fit the thermal parameters to one
   session and check them against another, then keep the fitted model with its source. The
   friction side builds on [BAM](https://github.com/Rhoban/bam) (Apache-2.0), which Creature Lab
   already uses for the Microduck's XL330 servos ([`actuator.py`](../../creature_lab/robots/actuator.py)).

**Which physics is the moat.** Equations in an open repository are easy to copy; measured data
and its validation are not. Both studies earn a lasting advantage only through hardware data.
The endurance study is the better first bet, for three reasons:
- It finds a kind of failure that no short test or competing tool checks.
- It scores every checkpoint (8.5) and every motor choice (Phase 7).
- Each partner's log adds a calibrated motor that the next user reuses.

Do not build a physics engine. MuJoCo, Newton and Genesis have large teams, and the product's
trust rests on a standard engine.

Keep both studies in Creature Lab, as optional analyses of existing test artifacts. The product
benefits directly from any validated case, and the models plug into the same rollout. Measured
motor parameters belong in a separate data repository with a shared format, as MuJoCo Menagerie
is for models. Create it once two or more partners contribute logs. A separate repository also
fits once the hardware data, calibration dependencies or publication workflow need an
independent lifecycle. Share scenario and result formats between them.

**Other follow-ups.**
- Revisit public robustness cards, a shared challenge, broader robot discovery, arm payload maps,
  training and ROS 2 integration according to pilot demand.
- Add an **Open in Rerun** export of a case (`.rrd`), so Rerun's users can open Creature Lab's
  cases in a viewer they already know. Do this first if pilot users work in Rerun.
- The model-only launch path depends on shipping Phase 7.1. Live play and document drafting can
  go out in their own release sequence.

#### Phase 8 guard rails

- **No telemetry.** The app stays local and listens on loopback only.
- **Recipes are data and plug-ins are code.** A recipe never brings code. It names plug-ins the
  user already trusts.
- **The Action is read-only.** The example runs with read-only permissions, never on
  `pull_request_target`, and never runs a fork's plug-ins. It is checked by zizmor like the
  other workflows.
- **Every verdict is honest about itself.** It names its inputs and says it comes from
  simulation. It says *inconclusive* rather than guess.
- **The assistant keeps up.** Each new command gets an assistant tool with the same answers:
  saving and running a recipe, the doctor and the watcher.
- **Licenses decide what is bundled.** Bundling models, weights or traces is an explicit choice
  subject to their licenses. Public demos use BSD- and Apache-licensed robots only.
- **The front door stays narrow.** The README and the app lead with the comparison. The creature
  editor, live play, import and drafting come further down.

#### Risks

| Risk | Answer |
| --- | --- |
| Rerun or mjlab add pass/fail checks to their examples | Ship 8.1–8.2 first. A Rerun export brings their users here. The lasting advantage is measured data (8.7). |
| A decision near a threshold differs between platforms | Cross-platform acceptance in 8.1, margins in pass rules, versions recorded |
| No pilot users | Offer to run comparisons during the soft launch; the stop rule |
| One maintainer | Keep scope narrow: 6.5, 6.7 and 8.7 wait until after launch |
| The GPU is busy (shared with other projects) | Nothing before launch needs training. 8.5's chart uses saved checkpoints or waits. |

#### Open decisions (the owner's)

- Merge #95, #96 and #97 in order, then this plan, and publish 0.6.0.
- Choose the Product Hunt tagline: "Stress-test robot policies in simulation" or "Turn a robot's
  fall into a regression test". The second names the differentiator.
- Keep the name Creature Lab? Recommended: yes. The tagline does the explaining, and the name
  suits the Open Duck community.
- Set the soft-launch and Product Hunt dates, and choose whom to contact for the pilot. The owner
  posts everywhere.

---

## 6. Explicitly deferred / out of scope for now

Real but later, and never at the cost of the core loop: waypoint & contact-adaptive controllers
beyond Phase 5's balance/posture and RL work, external (non-`CreatureEnv`) learned-policy
adapters, hardware-feasibility packs, the Failure Zoo teaching set. The GitHub Actions example
is in Phase 8.2. MJCF and URDF import are in Phase 7.1.

---

## 7. Definition of done for the classic workbench

A new user can: install the package → open the editor → pick a creature preset → choose *Move to
target* → drag a target → run → watch it steer → get a body/controller-specific failure
explanation → preview/apply a bounded fix → run robustness + sim-to-sim → get a qualification
pass/fail → save `creature.json` / `task.json` / `controller.json` / trace / manifest / HTML
report → and reproduce it with one command. At that point Creature Lab is a coherent
design-diagnose-improve tool, not a body editor bolted to an oscillator.
