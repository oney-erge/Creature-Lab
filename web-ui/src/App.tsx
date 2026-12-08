import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { STATIC, api } from "./api";
import { Editor } from "./components/Editor";
import { DemoBanner } from "./components/DemoBanner";
import { StageGuard } from "./components/StageGuard";
import { Inspector, type WhatIfExtra } from "./components/Inspector";
import { AddRobotDialog } from "./components/AddRobotDialog";
import { LicenseDialog } from "./components/LicenseDialog";
import { LivePlay } from "./components/LivePlay";
import { Library } from "./components/Library";
import { Stage, robotSource } from "./components/Stage";
import { Timeline } from "./components/Timeline";
import { featuredRun, pairName, quickestStart, roughDuration, runForShove } from "./format";
import { Playback } from "./playback";
import { prefersReducedMotion } from "./prefs";
import { hashFor, parseHash } from "./url";
import { errorText } from "./errors";

/** The place in the address bar. An exported copy has no designer, so it always opens robots. */
function placeFromHash(hash: string) {
  const place = parseHash(hash);
  return STATIC && place.view === "build" ? { ...place, view: "robots" as const } : place;
}
import type { Featured, Job, TestResult, PluginsResponse, RobotInfo, RunCard, RunDetail, SandboxCheckup } from "./types";


/** Polls a job until it finishes, reporting each state; resolves with the final one. */
async function follow(job: Job, onUpdate: (job: Job) => void): Promise<Job> {
  let current = job;
  onUpdate(current);
  while (current.state === "running" || current.state === "cancelling") {
    await new Promise((resolve) => setTimeout(resolve, 700));
    current = await api.job(current.id);
    onUpdate(current);
  }
  return current;
}

function Hero({
  robot,
  job,
  jobRobot,
  missing,
  firstVisit,
  sampling,
  onSample,
  onDownload,
  onCheckup,
  onRemove,
  onCancel,
  onConfirmStopped,
}: {
  robot: RobotInfo;
  job: Job | null;
  /** The title of the robot the job is for (it may be another robot). */
  jobRobot: string | null;
  missing: string[];
  /** No robot has results yet: lead with what Creature Lab is and the sample. */
  firstVisit: boolean;
  sampling: boolean;
  onSample?: () => void;
  onDownload: () => void;
  onCheckup: () => void;
  onRemove: () => void;
  onCancel: () => void;
  onConfirmStopped: () => void;
}) {
  const busy = job?.state === "running" || job?.state === "cancelling" || job?.outcome_unknown;
  // A job for another robot is not this robot's progress: say which robot is busy instead.
  const ours = !!job && job.robot === robot.key;
  return (
    <div className="hero" data-testid="hero">
      <div className="hero-text">
        {firstVisit && onSample && (
          <div className="hero-first" data-testid="first-visit">
            <p className="hero-tagline">Turn a robot&apos;s fall into a regression test.</p>
            <p className="muted small">
              New here? The sample shoves a small robot, saves that as a test and reruns it on a second
              checkpoint. About fifteen seconds, nothing to download.
            </p>
            <button type="button" className="primary" disabled={sampling} onClick={onSample}>
              {sampling ? "Running the sample…" : "▶ Try the sample test"}
            </button>
            {sampling && (
              <p className="muted small" role="status" aria-live="polite">
                Unpacking the sample robot, saving a 12 N shove as a test, rerunning it on a leaning checkpoint and
                giving the robot a check-up. The first time takes about fifteen seconds.
              </p>
            )}
          </div>
        )}
        <p className="eyebrow">{robot.maker}</p>
        <h1>
          {robot.custom
            ? robot.installed
              ? /^my\s/i.test(robot.title)
                ? `Check up ${robot.title}`
                : `Check up your ${robot.title}`
              : `${robot.title} cannot be found`
            : robot.installed
              ? `Check up the ${robot.title}`
              : `Meet the ${robot.title}`}
        </h1>
        <p className="lede">{robot.summary}</p>
        {busy && job && !ours ? (
          <p className="muted" role="status">
            A {job.kind === "download" ? "download" : "check-up"} of {jobRobot ?? "another robot"} is running. This
            one can start when it ends (its progress is at the top of the page).
          </p>
        ) : busy && job ? (
          <div className="hero-progress" role="status" aria-live="polite">
            <progress max={1} value={job.progress} aria-label="Progress" />
            <p>
              {job.kind === "download" ? "Downloading" : "Running the check-up"} ·{" "}
              {job.message || "working…"}
            </p>
            <p className="muted">
              {job.kind === "download"
                ? "This takes a few seconds."
                : "This takes a minute or two. You can leave this tab open."}
            </p>
            {job.kind === "checkup" && !job.outcome_unknown && (
              <button type="button" className="ghost" disabled={job.cancel_requested && !job.cancel_signal_failed} onClick={onCancel}>
                {job.cancel_signal_failed ? "Try stopping again" : job.cancel_requested ? "Stopping…" : "Stop check-up"}
              </button>
            )}
            {job.outcome_unknown && (
              <>
                <p>Check that the previous check-up process{job.process_pid ? ` (PID ${job.process_pid})` : ""} has stopped. Its outcome is unknown.</p>
                <button type="button" className="ghost" onClick={onConfirmStopped}>I confirmed it stopped</button>
              </>
            )}
          </div>
        ) : robot.custom && !robot.installed ? (
          <>
            <p className="muted">
              Its files are not in <code>{robot.folder}</code> any more. Put the folder back, or take the robot off
              the list.
            </p>
            <button type="button" className="ghost" onClick={onRemove}>
              Remove from the list
            </button>
          </>
        ) : !robot.installed ? (
          <>
            <p className="muted">
              Creature Lab runs the real robot model with its real trained policy, shoves it, and
              explains every fall. The model is about 25 MB and comes from its authors; you will see
              the license first.
            </p>
            <button
              type="button"
              className={firstVisit && onSample ? "ghost big" : "primary big"}
              disabled={busy}
              onClick={onDownload}
            >
              Download and check up
            </button>
            {robot.firstRunSeconds > 0 && (
              <p className="muted small">
                The first time takes {roughDuration(robot.firstRunSeconds)} on a laptop; the physics
                runs on your CPU. You can leave this tab open.
              </p>
            )}
          </>
        ) : (
          <>
            <p className="muted">
              {robot.custom ? (
                <>
                  Your robot is read from <code>{robot.folder}</code>. A check-up shoves it at several strengths and
                  moments,{" "}
                  {robot.policies[0]?.walks === false
                    ? "weakens a motor and adds loads while it stands,"
                    : "tries slippery floors and carried loads,"}{" "}
                  and writes down why each fall happened. It takes a minute or two.
                </>
              ) : (
                <>
                  The robot is on this computer. A check-up shoves it at several strengths and moments, tries slippery
                  floors and weak batteries, and writes down why each fall happened. It takes a minute or two.
                </>
              )}
            </p>
            <button
              type="button"
              className="primary big"
              disabled={busy || missing.length > 0}
              onClick={onCheckup}
            >
              Run the check-up
            </button>
            {robot.custom && (
              <button type="button" className="link" onClick={onRemove}>
                Remove from the list
              </button>
            )}
          </>
        )}
        {missing.length > 0 && (
          <p className="warn" role="alert">
            Missing packages: {missing.join(", ")}. Install them with{" "}
            <code>uv sync --inexact --extra robots</code> and restart.
          </p>
        )}
      </div>
      {robot.installed ? (
        <img
          className="hero-photo"
          src={api.robotThumbnail(robot.key)}
          alt={`${robot.title} standing in the studio (simulation)`}
        />
      ) : robot.introClip && !prefersReducedMotion() ? (
        <figure className="hero-clip">
          <img
            className="hero-photo"
            src={robot.introClip}
            alt={`A recorded check-up of the ${robot.title}: a shove, shown in slow motion (simulation)`}
          />
          <figcaption className="muted small">Simulation. {robot.credit}</figcaption>
        </figure>
      ) : robot.preview ? (
        <figure className="hero-clip">
          <img
            className="hero-photo"
            src={robot.preview}
            alt={`${robot.title} standing in the studio (simulation)`}
          />
          <figcaption className="muted small">Simulation. {robot.credit}</figcaption>
        </figure>
      ) : (
        <svg className="hero-art" viewBox="0 0 220 220" aria-hidden="true">
          <ellipse cx="110" cy="196" rx="70" ry="9" fill="rgba(0,0,0,.35)" />
          <rect x="62" y="70" width="96" height="58" rx="22" fill="none" stroke="currentColor" strokeWidth="5" />
          <path d="M84 128 74 182M136 128l10 54M110 70V34" stroke="currentColor" strokeWidth="5" strokeLinecap="round" fill="none" />
          <circle cx="90" cy="98" r="7" fill="currentColor" />
          <circle cx="130" cy="98" r="7" fill="currentColor" />
        </svg>
      )}
    </div>
  );
}

export default function App() {
  const playback = useMemo(() => new Playback(), []);
  const [robots, setRobots] = useState<RobotInfo[]>([]);
  const [missing, setMissing] = useState<string[]>([]);
  const [robotKey, setRobotKey] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunCard[]>([]);
  const [runId, setRunId] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [policyKey, setPolicyKey] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [licenseFor, setLicenseFor] = useState<RobotInfo | null>(null);
  const [adding, setAdding] = useState(false);
  /** The sample workflow is running, or has just finished with this result for its saved test. */
  const [sampling, setSampling] = useState(false);
  /** The note that says what the sample just did, until dismissed. */
  const [sampleNote, setSampleNote] = useState(false);
  const [sampleResult, setSampleResult] = useState<{ file: string; result: TestResult } | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  /** A shove a case link named, waiting for the robot's runs to arrive. */
  const [wantedShove, setWantedShove] = useState<{ policy: string; newtons: number } | null>(null);
  const [buildNote, setBuildNote] = useState<string | null>(null);
  // The change being run for a "what if", and the run to open side by side once it has loaded.
  const [asking, setAsking] = useState<string | null>(null);
  // The sandbox: loaded plug-ins, and check-ups run with a technique (compared with the plain one).
  const [plugins, setPlugins] = useState<PluginsResponse | null>(null);
  const [sandboxResults, setSandboxResults] = useState<SandboxCheckup[]>([]);
  const wantCompare = useRef<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [canRetry, setCanRetry] = useState(false);
  const [compare, setCompare] = useState(false);
  // Live play of the robot on show; it ends when another robot is picked.
  const [playing, setPlaying] = useState(false);
  useEffect(() => setPlaying(false), [robotKey]);
  const [other, setOther] = useState<RunDetail | null>(null);
  const [ready, setReady] = useState<string | null>(null);
  /** An exported demo's opening case: the recorded pair of runs it explains in a sentence. */
  const [featured, setFeatured] = useState<Featured | null>(null);
  const [view, setView] = useState<"robots" | "build">(() => placeFromHash(window.location.hash).view);
  const [buildPreset, setBuildPreset] = useState<string>(() => placeFromHash(window.location.hash).preset ?? "quadruped");
  const jobRunning = useRef(false);
  /** Set by anything the person does, so the address bar gets a new entry (the back button). */
  const userNav = useRef(false);
  /** What async callbacks need to know about the screen right now. */
  const live = useRef<{ robotKey: string | null; hasStage: boolean; robots: RobotInfo[] }>({
    robotKey: null,
    hasStage: false,
    robots: [],
  });

  const robot = robots.find((r) => r.key === robotKey) ?? null;
  const source = useMemo(() => (robot ? robotSource(robot) : null), [robot?.key, robot?.heightCm, robot?.title, robot?.credit]);

  // On narrow screens the library sits below the 3D view: bring the view back after a pick.
  const showPlayer = useCallback(() => {
    document
      .getElementById("player")
      ?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  }, []);
  const watch = useCallback(
    (id: string) => {
      userNav.current = true;
      setRunId(id);
      showPlayer();
    },
    [showPlayer],
  );

  const refresh = useCallback(async (): Promise<RobotInfo[]> => {
    const data = await api.robots();
    setRobots(data.robots);
    setMissing(data.missingPackages);
    return data.robots;
  }, []);

  const openRobot = useCallback(async (key: string, list: RobotInfo[], preferRun: string | null = null) => {
    setRobotKey(key);
    const info = list.find((r) => r.key === key);
    if (!info?.hasResults) {
      setRuns([]);
      setRunId(null);
      setDetail(null);
      return;
    }
    const cards = await api.runs(key);
    setRuns(cards);
    setRunId(cards.find((c) => c.id === preferRun)?.id ?? featuredRun(cards)?.id ?? null);
  }, []);

  // First load: open the first robot that already has results, else the first one.
  useEffect(() => {
    (async () => {
      try {
        const list = await refresh();
        // A link or a reload names a robot and a run; otherwise open the first robot with results.
        const asked = placeFromHash(window.location.hash);
        // An exported demo with no place in the address opens on its recorded crash test.
        const featuredCase = await api.featured();
        setFeatured(featuredCase);
        const opening = asked.robot ? null : featuredCase;
        const wanted = list.find((r) => r.key === (asked.robot ?? opening?.robot));
        if (asked.robot && !wanted) {
          setBanner(`There is no robot called "${asked.robot}" here; the link may be from another computer.`);
        }
        const first =
          wanted ?? list.find((r) => r.hasResults) ?? list.find((r) => r.installed) ?? quickestStart(list);
        if (first) {
          await openRobot(first.key, list, opening && wanted ? opening.run : wanted ? asked.run : null);
          setCompare(opening && wanted ? true : !!wanted && asked.compare);
          if (wanted && asked.shove) setWantedShove(asked.shove);
        }
      } catch (e) {
        setBanner(`Could not reach the Creature Lab server (${errorText(e)}). Is it still running?`);
        setCanRetry(true);
      } finally {
        setLoaded(true);
      }
    })();
  }, [refresh, openRobot, attempt]);

  // The address bar follows what is on screen (a new entry when the person chose it).
  useEffect(() => {
    if (!loaded) return;
    const desired =
      view === "build"
        ? hashFor({ view: "build", robot: null, run: null, compare: false, preset: buildPreset })
        : hashFor({ view: "robots", robot: robotKey, run: runId, compare, preset: null });
    if (window.location.hash === desired) return;
    if (userNav.current) window.history.pushState(null, "", desired);
    else window.history.replaceState(null, "", desired);
    userNav.current = false;
  }, [loaded, view, buildPreset, robotKey, runId, compare]);

  // Back and forward move between what was on screen.
  useEffect(() => {
    const onPop = () => {
      const place = placeFromHash(window.location.hash);
      setView(place.view);
      if (place.view === "build") {
        if (place.preset) setBuildPreset(place.preset);
        return;
      }
      const { robotKey: current, robots: list } = live.current;
      if (place.robot && place.robot !== current && list.some((r) => r.key === place.robot)) {
        void openRobot(place.robot, list, place.run);
      } else if (place.run) {
        setRunId(place.run);
      }
      if (place.shove) setWantedShove(place.shove);
      setCompare(place.compare);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [openRobot]);

  // A case link names a shove, not a run id (ids change when a demo is rebuilt): open the run
  // that matches once the robot's runs are in.
  useEffect(() => {
    if (!wantedShove || runs.length === 0) return;
    const match = runForShove(runs, wantedShove);
    setWantedShove(null);
    if (match) setRunId(match.id);
    else
      setBanner(
        `${STATIC ? "This recording" : "This robot's check-up"} has no ${wantedShove.newtons} N shove for ${wantedShove.policy}.`,
      );
  }, [wantedShove, runs]);

  // The selected run's story.
  useEffect(() => {
    if (!runId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    api
      .run(runId)
      .then((d) => {
        if (cancelled) return;
        setDetail(d);
        setPolicyKey(d.policy);
        if (wantCompare.current === d.id) {
          wantCompare.current = null;
          setCompare(true);
        }
      })
      .catch((e) => !cancelled && setBanner(errorText(e)));
    return () => {
      cancelled = true;
    };
  }, [runId]);

  // Another policy's run of the same test, while the two are shown together. With three or more
  // policies the person can pick which one; the server's choice (the outcome that differs most)
  // comes first.
  const [twinPick, setTwinPick] = useState<string | null>(null);
  useEffect(() => setTwinPick(null), [runId]);
  // A saved test's runs are kept out of the robot's list: the test's other run is fetched by id.
  const [outsideTwin, setOutsideTwin] = useState<RunCard | null>(null);
  const pairId = detail?.pair ?? null;
  const pairListed = !!pairId && runs.some((r) => r.id === pairId);
  useEffect(() => {
    if (!pairId || pairListed) {
      setOutsideTwin(null);
      return;
    }
    let cancelled = false;
    api
      .run(pairId)
      .then((d) => !cancelled && setOutsideTwin(d))
      .catch(() => !cancelled && setOutsideTwin(null));
    return () => {
      cancelled = true;
    };
  }, [pairId, pairListed]);
  const known = (id: string | null | undefined): RunCard | undefined =>
    runs.find((r) => r.id === id) ?? (outsideTwin && outsideTwin.id === id ? outsideTwin : undefined);
  const twins = (detail?.pairs ?? []).map(known).filter((r): r is RunCard => r !== undefined);
  const twin = known(twinPick && detail?.pairs?.includes(twinPick) ? twinPick : detail?.pair) ?? null;
  useEffect(() => {
    if (!compare) {
      setOther(null);
      return;
    }
    if (!twin) {
      // A run with no twin (a different robot, or a one-policy robot) cannot be compared.
      if (detail) setCompare(false);
      return;
    }
    let cancelled = false;
    api
      .run(twin.id)
      .then((d) => !cancelled && setOther(d))
      .catch((e) => !cancelled && setBanner(errorText(e)));
    return () => {
      cancelled = true;
    };
  }, [compare, twin?.id, detail]);

  const track = useCallback(
    async (start: () => Promise<Job>, then: (finished: Job) => Promise<void>): Promise<boolean> => {
      if (jobRunning.current) return false;
      jobRunning.current = true;
      setBanner(null);
      let succeeded = false;
      try {
        const finished = await follow(await start(), setJob);
        if (finished.outcome_unknown) {
          setBanner(finished.message);
        } else if (finished.state === "failed") {
          setBanner(finished.error ?? "The job failed.");
        } else if (finished.state === "cancelled" || finished.state === "interrupted") {
          setBanner(finished.message || "The check-up stopped.");
        } else if (finished.state === "done") {
          await then(finished);
          succeeded = true;
        }
      } catch (e) {
        setBanner(errorText(e));
      } finally {
        jobRunning.current = false;
        setTimeout(() => setJob((j) => (j && !j.outcome_unknown && j.state !== "running" && j.state !== "cancelling" ? null : j)), 2500);
      }
      return succeeded;
    },
    [],
  );

  // The first run is one click: download, then straight into the check-up, so a robot is shoved
  // and moving as soon as it can be.
  const download = (target: RobotInfo) => {
    setLicenseFor(null);
    void (async () => {
      const downloaded = await track(
        () => api.download(target.key),
        async () => {
          const list = await refresh();
          await openRobot(target.key, list);
        },
      );
      if (downloaded) checkup(target);
    })();
  };

  // A robot the person added is only forgotten; its folder is never touched.
  /** Run the sample on the robot that ships in the package, then open its failing replay. */
  const trySample = async () => {
    setSampling(true);
    setBanner(null);
    try {
      const done = await api.sample();
      const list = await refresh();
      await openRobot(done.robot, list, null);
      setSampleResult({ file: done.file, result: done });
      setSampleNote(true);
      const leaning = done.runs["leaning"];
      if (leaning) watch(leaning);
    } catch (e) {
      setBanner(`The sample did not run: ${errorText(e)}`);
    } finally {
      setSampling(false);
    }
  };

  const removeRobot = (target: RobotInfo) => {
    if (!window.confirm(`Remove ${target.title} from the list? Its files stay where they are.`)) return;
    void (async () => {
      try {
        await api.removeRobot(target.key);
        userNav.current = true;
        const list = await refresh();
        const next = list[0];
        if (next) await openRobot(next.key, list);
      } catch (e) {
        setBanner(errorText(e));
      }
    })();
  };

  const checkup = (target: RobotInfo) =>
    void track(
      () => api.startCheckup(target.key),
      async () => {
        // Someone watching a run is not moved to a different one: they are told, and choose.
        if (live.current.hasStage && live.current.robotKey === target.key) {
          setReady(target.key);
          return;
        }
        const list = await refresh();
        await openRobot(target.key, list);
      },
    );

  const cancelJob = async () => {
    if (!job || job.kind !== "checkup") return;
    try { setJob(await api.cancelJob(job.id)); }
    catch (e) { setBanner(errorText(e)); }
  };

  const confirmStopped = async () => {
    if (!job?.outcome_unknown) return;
    try {
      setJob(await api.acknowledgeInterruption(job.id));
      setBanner("The interrupted check-up remains an unknown outcome. You can start a new check-up.");
    } catch (e) { setBanner(errorText(e)); }
  };

  useEffect(() => {
    if (STATIC) return;
    api.plugins().then(setPlugins).catch(() => setPlugins(null));
  }, []);

  useEffect(() => {
    if (STATIC || !robotKey) {
      setSandboxResults([]);
      return;
    }
    let cancelled = false;
    api
      .sandboxCheckups(robotKey)
      .then((found) => !cancelled && setSandboxResults(found))
      .catch(() => !cancelled && setSandboxResults([]));
    return () => {
      cancelled = true;
    };
  }, [robotKey]);

  const reloadPlugins = () =>
    void api
      .reloadPlugins()
      .then(setPlugins)
      .catch((e) => setBanner(errorText(e)));

  // "Prove a fix": the whole check-up again with a technique; the plain one stays the main view.
  const checkupWith = (technique: string) => {
    if (!robotKey) return;
    const key = robotKey;
    void track(
      () => api.startCheckup(key, [{ name: technique }]),
      async () => setSandboxResults(await api.sandboxCheckups(key)),
    );
  };

  // "What if…": run the same test with one thing changed, then show it next to the original.
  const askWhatIf = async (key: string, extra?: WhatIfExtra) => {
    if (!detail || !robotKey) return;
    setAsking(key);
    setBanner(null);
    try {
      const made = await api.whatIf(detail.id, key, extra ?? {});
      setRuns(await api.runs(robotKey));
      userNav.current = true;
      wantCompare.current = made.id;
      setRunId(made.id);
      showPlayer();
    } catch (e) {
      setBanner(errorText(e));
    } finally {
      setAsking(null);
    }
  };

  const showNewCheckup = async () => {
    const key = ready;
    setReady(null);
    if (!key) return;
    userNav.current = true;
    const list = await refresh();
    await openRobot(key, list);
  };

  // A page reloaded during a download or check-up follows the running job again.
  useEffect(() => {
    if (!loaded) return;
    api
      .runningJobs()
      .then((active) => {
        const resumed = active[0];
        if (!resumed) return;
        void track(
          async () => resumed,
          async () => {
            const list = await refresh();
            await openRobot(resumed.robot, list);
          },
        );
      })
      .catch(() => undefined);
  }, [loaded, track, refresh, openRobot]);

  const openEditor = (preset: string) => {
    userNav.current = true;
    setBanner(null); // an old message belongs to where it was said
    setBuildPreset(preset);
    setView("build");
  };
  const showRobots = () => {
    userNav.current = true;
    setBanner(null);
    setView("robots");
  };

  const build = async (preset: string) => {
    setBuildNote("Opening the classic builder…");
    try {
      const { url } = await api.builder(preset);
      window.open(url, "_blank", "noopener");
      setBuildNote("The classic builder opened in a new tab.");
    } catch (e) {
      setBuildNote(errorText(e));
    }
  };

  // An arm has no shoves to replay: playing it live is its page.
  const isArm = robot?.base === "fixed";
  const livePlay = !STATIC && !!robot && robot.installed && (playing || isArm);
  const hasStage = !!robot && robot.installed && robot.hasResults && !livePlay;
  const busy = job?.state === "running" || job?.state === "cancelling" || job?.outcome_unknown;
  live.current = { robotKey, hasStage, robots };

  const setCompareOn = (on: boolean) => {
    userNav.current = true;
    setCompare(on);
    if (on) showPlayer();
  };
  // Side by side: the walk-only policy (before) on the left, the one that gets up (after) on the right.
  const getsUp = (policy: string) => !!robot?.policies.find((p) => p.key === policy)?.getsUp;
  const pairShown = compare && !!detail && !!other;
  // The original goes on the left of its "what if"; of two policies, the walk-only one goes left.
  const sameRobot = pairShown && detail.policy === other.policy;
  const mirrored = pairShown && (sameRobot ? !!detail.whatIf && !other.whatIf : getsUp(detail.policy) && !getsUp(other.policy));

  return (
    <div className="app">
      <a className="skip" href="#player">
        Skip to the 3D view
      </a>
      <header className="top">
        <div className="brand">
          <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
            <rect x="3" y="7" width="22" height="12" rx="4" />
            <path d="M8 19 6 25M20 19l2 6M14 7V3" />
            <circle cx="10" cy="13" r="1.6" className="solid" />
            <circle cx="18" cy="13" r="1.6" className="solid" />
          </svg>
          <span>Creature Lab</span>
        </div>
        <nav aria-label="Sections" className="tabs">
          <button
            type="button"
            className={view === "robots" ? "on" : ""}
            aria-current={view === "robots" ? "page" : undefined}
            onClick={showRobots}
          >
            Real robots
          </button>
          {!STATIC && (
            <button
              type="button"
              className={view === "build" ? "on" : ""}
              aria-current={view === "build" ? "page" : undefined}
              onClick={() => openEditor(buildPreset)}
            >
              Build your own
            </button>
          )}
        </nav>
        {view === "robots" && (
          <nav aria-label="Breadcrumb" className="crumbs">
            <strong>{robot?.title ?? "…"}</strong>
          </nav>
        )}
        {job && !(robot && !hasStage && job.robot === robot.key) && (
          <div className={`jobbar ${job.state}`} role="status" aria-live="polite">
            <span>
              {job.kind === "download" ? "Downloading" : "Check-up"} of{" "}
              {robots.find((r) => r.key === job.robot)?.title ?? job.robot} · {job.message || "working…"}
            </span>
            <progress max={1} value={job.progress} aria-label="Progress" />
            {job.kind === "checkup" && busy && !job.outcome_unknown && (
              <button type="button" className="ghost" disabled={job.cancel_requested && !job.cancel_signal_failed} onClick={() => void cancelJob()}>
                {job.cancel_signal_failed ? "Try stopping again" : job.cancel_requested ? "Stopping…" : "Stop check-up"}
              </button>
            )}
            {job.outcome_unknown && (
              <button type="button" className="ghost" onClick={() => void confirmStopped()}>
                I confirmed the previous process{job.process_pid ? ` (PID ${job.process_pid})` : ""} stopped
              </button>
            )}
          </div>
        )}
        <div className="spacer" />
        {view === "robots" && !STATIC && robot?.hasResults && (
          <a className="ghost button" href={api.reportUrl(robot.key)} target="_blank" rel="noopener">
            Open report
          </a>
        )}
        {view === "robots" && !STATIC && robot?.installed && !isArm && (
          <button type="button" className="ghost" aria-pressed={playing} onClick={() => setPlaying(!playing)}>
            {playing ? "Back to the check-up" : "Play live"}
          </button>
        )}
        {view === "robots" && !STATIC && !isArm && robot?.installed && (
          <button
            type="button"
            className="primary"
            disabled={busy || missing.length > 0}
            title={busy ? "A check-up or download is running; this one can start when it ends." : undefined}
            onClick={() => robot && checkup(robot)}
          >
            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M4 3 13 8 4 13Z" />
            </svg>
            Run check-up
          </button>
        )}
      </header>

      {STATIC && (
        <div className="static-note" role="note" data-testid="static-note">
          <span>
            A recorded demo: every shove here was run on a laptop and saved. To shove a robot yourself,
            run <code>uvx --python 3.12 --from "creature-lab[app]" creature-lab</code>.
          </span>
          <span className="static-links">
            <a
              href="https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md"
              target="_blank"
              rel="noopener noreferrer"
            >
              Walkthrough
            </a>
            <a href="https://github.com/oney-erge/Creature-Lab" target="_blank" rel="noopener noreferrer">
              Creature Lab on GitHub
            </a>
            <a href="./scoreboard.html" target="_blank" rel="noopener">
              Policy scoreboard
            </a>
            <a href="./LICENSES.txt" target="_blank" rel="noopener">
              Robot licenses
            </a>
          </span>
        </div>
      )}

      {banner && (
        <div className="banner" role="alert">
          <span>{banner}</span>
          <span className="banner-actions">
            {canRetry && (
              <button
                type="button"
                className="link"
                onClick={() => {
                  setBanner(null);
                  setCanRetry(false);
                  setLoaded(false);
                  setAttempt((n) => n + 1);
                }}
              >
                Try again
              </button>
            )}
            <button type="button" className="link" onClick={() => setBanner(null)}>
              Dismiss
            </button>
          </span>
        </div>
      )}

      {view === "build" && (
        <Editor
          preset={buildPreset}
          onPreset={(p) => {
            userNav.current = true;
            setBuildPreset(p);
          }}
          onClassic={(p) => void build(p)}
          classicNote={buildNote}
        />
      )}

      {view === "robots" && (
      <div className={`shell${hasStage || livePlay ? "" : " solo"}`}>
        <Library
          robots={robots}
          selected={robotKey ?? ""}
          onSelect={(key) => {
            userNav.current = true;
            setBanner(null);
            setCompare(false);
            void openRobot(key, robots);
            showPlayer();
          }}
          runs={runs}
          runId={runId}
          onRun={watch}
          onBuild={openEditor}
          buildNote={buildNote}
          onAddRobot={() => setAdding(true)}
          onSample={STATIC ? undefined : () => void trySample()}
          sampling={sampling}
        />

        {livePlay && robot && (
          <StageGuard>
            <LivePlay key={robot.key} robot={robot} onClose={isArm ? undefined : () => setPlaying(false)} />
          </StageGuard>
        )}
        {!livePlay && (
          <main className="center" id="player" tabIndex={-1}>
            {!loaded && <div className="stage-note">Loading…</div>}
            {loaded &&
              featured &&
              robot?.key === featured.robot &&
              (runId === featured.run || runId === featured.pair) && (
                <DemoBanner
                  featured={featured}
                  onPlay={() => playback.play()}
                  onEvidence={() =>
                    document
                      .querySelector('aside[aria-label="Inspector"]')
                      ?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" })
                  }
                />
              )}
            {loaded && sampleNote && sampleResult && runId && Object.values(sampleResult.result.runs).includes(runId) && (
              <div className="sample-note" role="note" data-testid="sample-note">
                <p>
                  <strong>The sample is done.</strong> It shoved the stand-still policy with 12 N and saved that as a
                  regression test (it stays up), then reran the test on a leaning checkpoint:{" "}
                  <strong>{sampleResult.result.status === "regression" ? "a regression" : sampleResult.result.status.replace("_", " ")}</strong>.{" "}
                  {sampleResult.result.candidate?.why} This replay is that run; the test is under <em>Regression tests</em>.
                </p>
                <div className="sample-note-actions">
                  {!pairShown && (
                    <button type="button" className="primary" onClick={() => setCompare(true)}>
                      See both side by side
                    </button>
                  )}
                  <button type="button" className="ghost" onClick={() => setSampleNote(false)}>
                    Dismiss
                  </button>
                </div>
              </div>
            )}
            {loaded && robot && source && hasStage && !pairShown && (
              <StageGuard>
                <Stage source={source} run={detail} playback={playback} />
              </StageGuard>
            )}
            {loaded && robot && source && hasStage && pairShown && detail && other && (
              <StageGuard>
                <div className="pair" data-testid="pair">
                  {(mirrored ? [other, detail] : [detail, other]).map((r) => (
                    <Stage
                      key={r.id}
                      source={source}
                      run={r}
                      playback={playback}
                      follower={r.id !== detail.id}
                      label={pairName(r, r.id === detail.id ? other : detail)}
                    />
                  ))}
                </div>
              </StageGuard>
            )}
            {loaded && robot && !hasStage && (
              <Hero
                robot={robot}
                job={job}
                jobRobot={job ? (robots.find((r) => r.key === job.robot)?.title ?? job.robot) : null}
                missing={missing}
                firstVisit={!robots.some((r) => r.hasResults)}
                sampling={sampling}
                onSample={STATIC ? undefined : () => void trySample()}
                onDownload={() => setLicenseFor(robot)}
                onCheckup={() => checkup(robot)}
                onRemove={() => removeRobot(robot)}
                onCancel={() => void cancelJob()}
                onConfirmStopped={() => void confirmStopped()}
              />
            )}
            {hasStage && <Timeline playback={playback} run={detail} other={pairShown ? other : null} />}
          </main>
        )}

        {robot && hasStage && (
          <Inspector
            robot={robot}
            checkup={robot.checkup}
            policyKey={policyKey}
            onPolicy={setPolicyKey}
            run={detail}
            onRun={watch}
            twin={twin}
            twins={twins}
            onTwin={setTwinPick}
            compare={pairShown}
            onCompare={setCompareOn}
            onWhatIf={(key, extra) => void askWhatIf(key, extra)}
            asking={asking}
            sandbox={
              STATIC
                ? undefined
                : {
                    plugins,
                    results: sandboxResults,
                    busy: !!job && (job.state === "running" || job.state === "cancelling"),
                    onCheckupWith: checkupWith,
                    onReload: reloadPlugins,
                    onRobotsChanged: () => void refresh(),
                    sampleResult,
                  }
            }
          />
        )}
      </div>
      )}

      {ready && (
        <div className="jobbar ready" role="status">
          <span>New check-up ready.</span>
          <button type="button" className="link" onClick={() => void showNewCheckup()}>
            Show it
          </button>
          <button type="button" className="link" onClick={() => setReady(null)}>
            Not now
          </button>
        </div>
      )}

      {adding && (
        <AddRobotDialog
          onCancel={() => setAdding(false)}
          onAdded={(key) => {
            setAdding(false);
            userNav.current = true;
            setCompare(false);
            void (async () => {
              const list = await refresh();
              await openRobot(key, list);
              showPlayer();
            })();
          }}
        />
      )}

      {licenseFor && (
        <LicenseDialog
          robot={licenseFor}
          action="Download and run the check-up"
          onAccept={() => download(licenseFor)}
          onCancel={() => setLicenseFor(null)}
        />
      )}
    </div>
  );
}
