import type { GroundBox } from "./geometry";

// Shapes of what creature_lab/web/server.py returns. Keep in step with that file.

export type Outcome = "walked" | "fell_and_got_up" | "fell";
export type RunKind = "baseline" | "shove" | "grip" | "battery" | "payload" | "whatif" | "other";

export interface PolicyInfo {
  key: string;
  title: string;
  summary: string;
  getsUp: boolean;
  /** False for a policy that only stands: its tests are judged by staying up, not distance. */
  walks?: boolean;
}

export interface ShoveRow {
  force: number;
  total: number;
  stayedUp: number;
  gotUp: number;
  stayedDown: number;
  fallRun: string | null;
  okRun: string | null;
}

export interface ConditionRow {
  label: string;
  passed: boolean;
  /** Did not pass without falling: it stayed up but stopped making headway. */
  stalled?: boolean;
  relativeDistance: number;
  /** For a change of command (turn, step sideways, stop and go): the share of it the robot did. */
  followed?: number | null;
  /** For a change of command: whether it fell doing it. */
  fell?: boolean;
  verdict: string;
  run: string | null;
}

export interface PolicySummary {
  policy: string;
  title: string;
  summary: string;
  getsUp: boolean;
  baseline: string;
  baselineRun: string | null;
  neverFallsUpTo: number | null;
  neverStaysDownUpTo: number | null;
  shoves: ShoveRow[];
  conditions: ConditionRow[];
  /** What its failures suggest changing in training (advice.py); absent in older exports. */
  trainNext?: TrainAdvice[];
  /** Ready for hardware? (hardware.py); absent in older exports. */
  hardware?: HardwareReport | null;
  /** How its feet walk (gait.py); absent in older exports. */
  gait?: GaitReport | null;
}

/** How the feet walk in the plain walk (gait.py). */
export interface GaitReport {
  summary: string;
  pattern: string;
  feet: {
    name: string;
    duty: number;
    steps_per_s: number;
    clearance_cm: number | null;
    slip_mps: number;
  }[];
}

/** The push map of a policy: the smallest toppling shove by direction (weakest.py). */
export interface PushMapStatus {
  state: "none" | "running" | "done" | "failed" | "busy";
  progress?: number;
  message?: string;
  summary?: string;
  svg?: string | null;
  tests?: number;
  folder?: string;
}

/** What a policy's normal walking would ask of the real joints, motors and feet. */
export interface HardwareReport {
  verdict: string;
  missing: string;
  items: { key: string; title: string; status: string; value: string; where: string; rule: string }[];
}

/** One change to try in training, with the setting per framework. */
export interface TrainAdvice {
  key: string;
  title: string;
  evidence: string;
  change: string;
  settings: Record<string, string>;
}

export interface CheckupSummary {
  robot: string;
  folder: string;
  policies: PolicySummary[];
}

export interface RobotInfo {
  key: string;
  title: string;
  maker: string;
  summary: string;
  heightCm: number;
  credit: string;
  licenseNotice: string;
  nonCommercial: boolean;
  installed: boolean;
  hasResults: boolean;
  /** Rough time from nothing on disk to a finished first check-up; 0 when unknown. */
  firstRunSeconds: number;
  /** True for a robot the person added from their own folder. */
  custom: boolean;
  /** The folder an added robot lives in; null for the built-in robots. */
  folder: string | null;
  /** A shove of this many newtons draws a mid-length arrow. */
  shoveReferenceN: number;
  /** A short looping clip bundled with the app, shown before the robot is downloaded. */
  introClip: string | null;
  /** A picture of the robot to show before it is downloaded, when one ships with the app. */
  preview?: string | null;
  policies: PolicyInfo[];
  checkup: CheckupSummary | null;
  /** "free" (stands on the floor) or "fixed" (bolted down, like an arm). */
  base?: "free" | "fixed";
  /** True for a robot pack: a policy file of the person's can be added to it. */
  acceptsCheckpoints?: boolean;
}

/** A joint of a live robot: its range, default angle and torque limit. */
export interface LiveJoint {
  name: string;
  min: number;
  max: number;
  default: number;
  torqueLimit: number;
  slide: boolean;
}

/** A robot simulated live (`POST /api/live/start`). */
export interface LiveDescription {
  id: string;
  robot: string;
  policy: string;
  policyTitle: string;
  /** True for a trained walking policy; false for one that holds the pose. */
  walks: boolean;
  base: "free" | "fixed";
  massKg: number;
  /** Where a load goes: the trunk, or an arm's tip. */
  loadBody: string;
  maxPushN: number;
  joints: LiveJoint[];
  controlHz: number;
  /** True when the pose can be saved as the default (a robot imported from its model file). */
  canSavePose: boolean;
}

/** The live robot now (`GET /api/live/{id}/frame`). */
export interface LiveFrame {
  t: number;
  /** bodies x 7 (position, then quaternion w x y z), as the replays' pose stream. */
  poses: (number | null)[];
  /** The balance markers, as one frame of the replays' overlay stream (null for NaN). */
  overlay: (number | null)[];
  /** Each motor's torque as a share of its limit, signed. */
  loads: number[];
  upright: number;
  fallen: boolean;
  paused: boolean;
  /** True while the joints follow the sliders rather than a policy. */
  manual: boolean;
  push: number[] | null;
  pushBody: number | null;
  running: boolean;
}

export interface LiveCommand {
  targets?: Record<string, number>;
  release?: boolean;
  push?: number[];
  pushBody?: number;
  pushSeconds?: number;
  loadKg?: number;
  gravity?: number;
  grip?: number;
  paused?: boolean;
  reset?: boolean;
}

/** Motor sizing (`GET /api/robots/{key}/torques`). */
export interface TorqueRow {
  joint: string;
  limit: number;
  holding: number;
  loaded: number | null;
  worst: number | null;
  max_load_kg: number | null;
}

export interface TorqueReport {
  robot: string;
  base: "free" | "fixed";
  load_kg: number;
  load_body: string;
  samples: number;
  summary: string;
  max_load_kg: number | null;
  joints: TorqueRow[];
  notes: string[];
}

/** What checking a robot folder found (`POST /api/robots/validate` and `/add`). */
export interface PackReport {
  ok: boolean;
  errors: string[];
  warnings: string[];
  facts: { name: string; value: string }[];
  title: string | null;
  key: string | null;
  /** Only in the answer to adding: whether the robot is now in the list. */
  added?: boolean;
}

export interface RobotsResponse {
  robots: RobotInfo[];
  missingPackages: string[];
}

export interface RunCard {
  id: string;
  robot: string;
  policy: string;
  policyTitle: string;
  title: string;
  kind: RunKind;
  outcome: Outcome;
  outcomeText: string;
  /** Why it fell in a few plain words ("Foot slid"); null when it did not fall or no one cause
   * shows. */
  causeWords?: string | null;
  verdict: string;
  /** For a change of command: whether it did at least half of what it was asked, and how much. */
  tracking?: { passed: boolean; share: number } | null;
  fallAt: number | null;
  recoveredAt: number | null;
  distance: number;
  pushN: number;
  /** Stayed on its feet but stopped making headway (a robot stuck at the foot of a ramp). */
  stalled?: boolean;
  /**
   * The same test under the robot's other policy, when there is one. For a "what if" run, the
   * run it was made from.
   */
  pair: string | null;
  /** The same test under every other policy, in the robot's policy order (`pair` is one). */
  pairs?: string[];
  /** For a "what if" run: what was changed, as a button label ("A harder shove"). */
  whatIf: string | null;
  /** The same change inside a sentence ("shoved harder (4.5 N)"). */
  whatIfShort: string | null;
}

export interface WhatIfOption {
  key: string;
  label: string;
  /** A sandbox plug-in: its kind, its settings (they can be changed) and what it does. */
  kind?: "disturbance" | "technique";
  params?: Record<string, PluginValue>;
  summary?: string;
}

export type PluginValue = number | string | boolean;

/** What "your own shove" allows on a run, and where its controls start. */
export interface ShoveRange {
  maxN: number;
  defaultN: number;
  maxAtS: number;
  defaultAtS: number;
  side: "left" | "right";
}

export interface OwnShove {
  push_n: number;
  push_side: "left" | "right";
  push_at_s: number;
}

export interface PluginInfo {
  kind: "disturbance" | "technique" | "fall_rule";
  name: string;
  label: string;
  summary: string;
  params: Record<string, PluginValue>;
  source: string;
  menu: boolean;
}

export interface PluginsResponse {
  plugins: PluginInfo[];
  failed: { file: string; error: string }[];
  folders: string[];
}

/** A check-up run with sandbox plug-ins, compared with the plain one. */
export interface SandboxCheckup {
  folder: string;
  policy: string;
  policyTitle: string;
  with: string;
  neverFallsUpTo: number | null;
  comparison: {
    summary: string;
    better: string[];
    worse: string[];
    inconclusive: string[];
    status: "pass" | "regression" | "inconclusive";
    neverFallsUpToBefore: number | null;
  } | null;
}

/** The case an exported demo opens on: two recorded runs of the same shove, and what they show. */
export interface Featured {
  robot: string;
  robotTitle: string;
  /** The run that fell, and the same shove under the policy that walked on. */
  run: string;
  pair: string;
  force: number;
  headline: string;
  evidence: string[];
  fellPolicy: string;
  walkedPolicy: string;
}

/** A training run followed by `robots watch`: its checkpoints and which to keep. */
export interface FollowedRun {
  name: string;
  checkpoints: string[];
  cases: number;
  baseline: string | null;
  recommendation: string;
  recommended: string | null;
  /** For each case that got worse, the first checkpoint where it did. */
  firstWorse: Record<string, string>;
  updated: number;
}

/** A saved regression test, as the app lists it. */
export interface TestCard {
  file: string;
  name: string;
  robot: string;
  rule: string;
  ruleKind: "stays_up" | "walks" | "recovers_speed";
  created: string;
  referencePolicy: string | null;
  referencePassed: boolean | null;
  /** Where anyone can watch the case (a link into a public demo), when the test has one. */
  view?: string | null;
}

export type TestStatus = "pass" | "fixed" | "fail" | "regression" | "still_failing" | "inconclusive";

export interface TestAttempt {
  policy: string;
  passed: boolean;
  why: string;
}

/** What rerunning a saved test on a policy found. */
export interface TestResult {
  status: TestStatus;
  exit_code: number;
  test: string;
  rule: string;
  candidate: TestAttempt | null;
  reference: TestAttempt | null;
  reference_rerun: boolean;
  reasons: string[];
  /** Run ids by policy, to replay them. */
  runs: Record<string, string>;
  markdown: string;
}

export interface ShareCard {
  claim: string;
  markdown: string;
  svg: string;
}

/** Stairs, a ramp, rough ground or stepping stones under a run (``null`` for a flat floor). */
export interface TerrainDescription {
  kind: "stairs" | "ramp" | "rough" | "stones";
  label: string;
  /** Height of the floor plane: below 0 when the course is stones over a pit. */
  floorZ: number;
  boxes: GroundBox[];
}

export interface Evidence {
  label: string;
  value: string;
  detail: string;
}

export interface RunEvents {
  pushAt: number | null;
  pushFor: number;
  pushN: number;
  pushSide: "left" | "right";
  fallAt: number | null;
  recoveredAt: number | null;
}

export interface RunDetail extends RunCard {
  fps: number;
  frames: number;
  duration: number;
  /** Where playback starts and loops back (a designed creature drops onto the floor first). */
  startAt?: number;
  scenario: Record<string, unknown>;
  cause: string | null;
  causeText: string | null;
  evidence: Evidence[];
  peakTiltDeg: number;
  events: RunEvents;
  tilt: number[];
  credit: string;
  /** One-click changes offered for this run (none for a "what if" run). */
  whatIfs: WhatIfOption[];
  /** Limits for "your own shove" (none for a what-if run). */
  shoveRange?: ShoveRange | null;
  /** The ground the robot walked on, when it was not a flat floor. */
  terrain?: TerrainDescription | null;
}

export interface SceneGeom {
  id: number;
  body: number;
  mesh: number;
  pos: [number, number, number];
  quat: [number, number, number, number];
  rgba: [number, number, number, number];
}

export interface SceneDescription {
  robot: string;
  bodyCount: number;
  poseStride: number;
  geoms: SceneGeom[];
  meshes: { id: number; vertices: number; faces: number }[];
}

export interface Job {
  id: string;
  kind: "download" | "checkup" | string;
  robot: string;
  state: "running" | "cancelling" | "done" | "failed" | "cancelled" | "interrupted";
  progress: number;
  message: string;
  error: string | null;
  output: string | null;
  cancel_requested: boolean;
  process_pid: number | null;
  outcome_unknown: boolean;
  cancel_signal_failed: boolean;
  cancel_signal_sent: boolean;
  /** A check-up with sandbox plug-ins: its --technique/--disturb arguments. */
  sandbox?: string[];
}

export interface BuilderInfo {
  url: string;
}

export interface CreatureParam {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  initial: number;
  integer: boolean;
  /** Shown beside the value: m, kg, rad, Hz (none for counts and percentages). */
  unit?: string;
}

export interface CreaturePresetInfo {
  key: string;
  label: string;
  params: CreatureParam[];
}

export interface CreatureCatalog {
  presets: CreaturePresetInfo[];
  goals: { key: string; label: string }[];
}

/** A designed creature's run, shaped like a robot's so the same 3D view and timeline play it. */
export interface CreatureRun extends RunDetail {
  sizeCm: number;
  score: number;
  simulated: boolean;
  backend?: string;
}

/** One shove strength: the speed it gives the body, and whether each side left it standing. */
export interface ShoveLevel {
  speed: number;
  /** The force that gives that speed in 0.2 s, the length of a robot check-up shove. */
  newtons: number;
  left: boolean;
  right: boolean;
}

/** `POST /api/creatures/{id}/shove`: how hard a sideways shove a designed creature stays up through. */
export interface ShoveResult {
  massKg: number;
  /** True when it topples with no shove at all (then no levels are tried). */
  baselineFell: boolean;
  /** How far it walked, and its score, with no shove. */
  score: number;
  forward: number;
  levels: ShoveLevel[];
  /** The last strength of an unbroken run of passes from the gentlest, in m/s; null when none. */
  survivesUpTo: number | null;
  survivesUpToN: number | null;
}

export interface DesignChange {
  key: string;
  label: string;
  from: number;
  to: number;
}

/** `POST /api/creatures/{id}/improve`: a clearly better design with the numbers to prove it, or not. */
export interface ImproveResponse {
  improved: boolean;
  tried: number;
  before: ShoveResult;
  after: ShoveResult | null;
  changes: DesignChange[];
  /** Only when improved: the new design's run, shaped like a build response. */
  id?: string;
  scene?: SceneDescription;
  run?: CreatureRun;
  creature?: BuildResponse["creature"];
}

export interface BuildResponse {
  scene: SceneDescription;
  run: CreatureRun;
  creature: { preset: string; params: Record<string, number>; goal: string; backend: string };
}
