import type {
  PushMapStatus,
  BuildResponse,
  BuilderInfo,
  CreatureCatalog,
  ImproveResponse,
  Job,
  LiveCommand,
  LiveDescription,
  LiveFrame,
  OwnShove,
  PackReport,
  PluginValue,
  PluginsResponse,
  RobotsResponse,
  RunCard,
  RunDetail,
  SandboxCheckup,
  SceneDescription,
  Featured,
  FollowedRun,
  ShareCard,
  TestCard,
  TestResult,
  ShoveResult,
  TorqueReport,
} from "./types";

declare global {
  interface Window {
    /** Set by an exported copy of the app (`creature-lab app --export-static`): no server behind it. */
    CREATURE_LAB_STATIC?: boolean;
  }
}

/** True in an exported copy, which reads recorded files and cannot run anything new. */
/** Sent when tests were added outside the tests panel (a weakest-point search), so it lists them. */
export const TESTS_CHANGED = "creature-lab:tests-changed";

export const STATIC = typeof window !== "undefined" && window.CREATURE_LAB_STATIC === true;

/**
 * Where an exported copy keeps what the live app serves at `path`: files under `data/`, next to
 * the page (so the copy works from any folder). Paths the export does not hold map to themselves.
 */
export function staticUrl(path: string): string {
  const robots = path.match(/^\/api\/robots\/([a-z0-9_]+)\/(runs|scene|thumbnail|watch)$/);
  if (robots) return `data/robots/${robots[1]}/${robots[2] === "thumbnail" ? "thumbnail.jpg" : `${robots[2]}.json`}`;
  const mesh = path.match(/^\/api\/robots\/([a-z0-9_]+)\/mesh\/(\d+)$/);
  if (mesh) return `data/robots/${mesh[1]}/mesh/${mesh[2]}.bin`;
  const run = path.match(/^\/api\/runs\/([0-9a-f]+)(?:\/(poses|overlay|thumbnail))?$/);
  if (run) {
    const part = run[2];
    if (!part) return `data/runs/${run[1]}/detail.json`;
    return `data/runs/${run[1]}/${part === "thumbnail" ? "thumbnail.jpg" : `${part}.bin`}`;
  }
  const push = path.match(/^\/api\/robots\/([a-z0-9_]+)\/weakest\/([A-Za-z0-9_.-]+)$/);
  if (push) return `data/robots/${push[1]}/weakest-${push[2]}.json`;
  if (path === "/api/robots") return "data/robots.json";
  if (path === "/api/featured") return "data/featured.json";
  const chart = path.match(/^\/api\/watch\/([A-Za-z0-9._-]+)\/history\.svg$/);
  if (chart) return `data/watch/${chart[1]}/history.svg`;
  return path;
}

/** The address to fetch: the live app's, or the recorded file in an exported copy. */
const at = (path: string): string => (STATIC ? staticUrl(path) : path);

// Changing requests carry this header; the server refuses them without it, so a page on
// another site cannot trigger a download or a check-up on this computer.
const GUARD = { "X-Creature-Lab": "1" };

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function check(response: Response): Promise<Response> {
  if (response.ok) return response;
  let message = `${response.status} ${response.statusText}`;
  try {
    const body = (await response.json()) as { detail?: string; error?: string };
    message = body.detail ?? body.error ?? message;
  } catch {
    /* not JSON: keep the status line */
  }
  throw new ApiError(message, response.status);
}

async function getJSON<T>(path: string): Promise<T> {
  return (await (await check(await fetch(at(path)))).json()) as T;
}

async function postJSON<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { ...GUARD, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return (await (await check(response)).json()) as T;
}

async function deleteJSON<T>(path: string): Promise<T> {
  const response = await fetch(path, { method: "DELETE", headers: GUARD });
  return (await (await check(response)).json()) as T;
}

async function getBuffer(path: string): Promise<ArrayBuffer> {
  return await (await check(await fetch(at(path)))).arrayBuffer();
}

export const api = {
  robots: () => getJSON<RobotsResponse>("/api/robots"),
  /** The recorded case an exported demo opens on; null for the live app or an export without one. */
  featured: async (): Promise<Featured | null> => {
    if (!STATIC) return null;
    try {
      return await getJSON<Featured>("/api/featured");
    } catch {
      return null;
    }
  },
  runs: async (robot: string) => (await getJSON<{ runs: RunCard[] }>(`/api/robots/${robot}/runs`)).runs,
  run: (id: string) => getJSON<RunDetail>(`/api/runs/${id}`),
  weakest: (robot: string, policy: string) =>
    getJSON<PushMapStatus>(`/api/robots/${robot}/weakest/${policy}`),
  findWeakest: (robot: string, policy: string) =>
    postJSON<PushMapStatus>(`/api/robots/${robot}/weakest/${policy}`, {}),
  checkRobotFolder: (path: string, run?: string) =>
    postJSON<PackReport>("/api/robots/validate", run ? { path, run } : { path }),
  addRobotFolder: (path: string, run?: string) =>
    postJSON<PackReport>("/api/robots/add", run ? { path, run } : { path }),
  removeRobot: (robot: string) => deleteJSON<{ removed: string }>(`/api/robots/${robot}`),
  scene: (robot: string) => getJSON<SceneDescription>(`/api/robots/${robot}/scene`),
  mesh: (robot: string, id: number) => getBuffer(`/api/robots/${robot}/mesh/${id}`),
  poses: (id: string) => getBuffer(`/api/runs/${id}/poses`),
  overlay: (id: string) => getBuffer(`/api/runs/${id}/overlay`),
  robotThumbnail: (robot: string) => at(`/api/robots/${robot}/thumbnail`),
  runThumbnail: (id: string) => at(`/api/runs/${id}/thumbnail`),
  reportUrl: (robot: string) => `/api/robots/${robot}/report/`,
  download: (robot: string) => postJSON<Job>(`/api/robots/${robot}/download`, { accept_license: true }),
  /** A check-up; with `techniques`, every test runs with them (to prove a fix). */
  startCheckup: (robot: string, techniques?: { name: string; params?: Record<string, PluginValue> }[]) =>
    postJSON<Job>(`/api/robots/${robot}/checkup`, techniques ? { techniques } : undefined),
  plugins: () => getJSON<PluginsResponse>("/api/plugins"),
  reloadPlugins: () => postJSON<PluginsResponse>("/api/plugins/reload"),
  sandboxCheckups: async (robot: string) =>
    (await getJSON<{ checkups: SandboxCheckup[] }>(`/api/robots/${robot}/sandbox-checkups`)).checkups,
  shareCard: (robot: string, policy?: string) =>
    getJSON<ShareCard>(`/api/robots/${robot}/card${policy ? `?policy=${encodeURIComponent(policy)}` : ""}`),
  cardUrl: (robot: string, policy?: string) =>
    `/api/robots/${robot}/card.svg${policy ? `?policy=${encodeURIComponent(policy)}` : ""}`,
  /** "What if": a menu change, your own shove, or a plug-in with other settings. */
  whatIf: async (runId: string, change: string, extra: { shove?: OwnShove; params?: Record<string, PluginValue> } = {}) =>
    (await postJSON<{ run: RunCard }>(`/api/runs/${runId}/whatif`, { change, ...extra })).run,
  /** Save the replay as a regression test; `content` is the file to keep in a repository. */
  saveTest: (runId: string, rule: string, withinS: number) =>
    postJSON<{ test: TestCard; content: unknown }>(`/api/runs/${runId}/save-test`, { rule, within_s: withinS }),
  tests: async (robot: string) =>
    (await getJSON<{ tests: TestCard[] }>(`/api/tests?robot=${encodeURIComponent(robot)}`)).tests,
  openTest: async (text: string) => (await postJSON<{ test: TestCard }>("/api/tests/open", { text })).test,
  testFileUrl: (file: string) => `/api/tests/${encodeURIComponent(file)}`,
  /** The sample workflow on the robot that ships in the package; about fifteen seconds once. */
  sample: () => postJSON<TestResult & { robot: string; file: string }>("/api/sample"),
  followedRuns: async (robot: string) =>
    (await getJSON<{ runs: FollowedRun[] }>(`/api/robots/${robot}/watch`)).runs,
  followedChartUrl: (name: string) => at(`/api/watch/${encodeURIComponent(name)}/history.svg`),
  deleteTest: (file: string) => deleteJSON<{ removed: string }>(`/api/tests/${encodeURIComponent(file)}`),
  runTest: (file: string, policy: string, against: string | null) =>
    postJSON<TestResult>(`/api/tests/${encodeURIComponent(file)}/run`, { policy, against }),
  addCheckpoint: (robot: string, path: string, key: string) =>
    postJSON<{ policy: string; title: string; source?: string; notes?: string[] }>(`/api/robots/${robot}/checkpoints`, { path, key: key || null }),
  job: (id: string) => getJSON<Job>(`/api/jobs/${id}`),
  cancelJob: (id: string) => postJSON<Job>(`/api/jobs/${id}/cancel`),
  acknowledgeInterruption: (id: string) =>
    postJSON<Job>(`/api/jobs/${id}/acknowledge-interruption`, { confirmed_stopped: true }),
  // A recorded copy has no jobs to resume.
  runningJobs: async () => (STATIC ? [] : (await getJSON<{ jobs: Job[] }>("/api/jobs")).jobs),
  builder: (preset: string) => postJSON<BuilderInfo>("/api/builder", { preset }),
  creaturePresets: () => getJSON<CreatureCatalog>("/api/creatures/presets"),
  buildCreature: (body: { preset: string; params: Record<string, number>; goal: string; simulate: boolean }) =>
    postJSON<BuildResponse>("/api/creatures/build", body),
  shoveCreature: (id: string) => postJSON<ShoveResult>(`/api/creatures/${id}/shove`),
  improveCreature: (id: string, tries = 30) => postJSON<ImproveResponse>(`/api/creatures/${id}/improve`, { tries }),
  creatureExport: (id: string, format: "json" | "mjcf" | "urdf") => `/api/creatures/${id}/export/${format}`,
  creatureMesh: (id: string, mesh: number) => getBuffer(`/api/creatures/${id}/mesh/${mesh}`),
  creaturePoses: (id: string) => getBuffer(`/api/creatures/${id}/poses`),
  creatureOverlay: (id: string) => getBuffer(`/api/creatures/${id}/overlay`),
  liveStart: (robot: string, policy?: string) => postJSON<LiveDescription>("/api/live/start", { robot, policy }),
  liveFrame: (id: string) => getJSON<LiveFrame>(`/api/live/${id}/frame`),
  liveCommand: (id: string, command: LiveCommand) => postJSON<{ ok: boolean }>(`/api/live/${id}/command`, command),
  liveStop: (id: string) => postJSON<{ stopped: string }>(`/api/live/${id}/stop`),
  liveSavePose: (id: string) => postJSON<{ saved: string }>(`/api/live/${id}/save-pose`),
  torques: (robot: string, loadKg = 0) => getJSON<TorqueReport>(`/api/robots/${robot}/torques?load_kg=${loadKg}`),
};
