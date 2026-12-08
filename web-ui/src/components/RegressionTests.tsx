import { useCallback, useEffect, useState } from "react";

import { api, TESTS_CHANGED } from "../api";
import { errorText } from "../errors";
import type { RobotInfo, RunDetail, TestCard, TestResult, TestStatus } from "../types";


const STATUS_WORDS: Record<TestStatus, { label: string; tone: string }> = {
  pass: { label: "Passed", tone: "pass" },
  fixed: { label: "Fixed", tone: "pass" },
  fail: { label: "Failed", tone: "fail" },
  regression: { label: "Regression", tone: "fail" },
  still_failing: { label: "Still failing", tone: "fail" },
  inconclusive: { label: "Inconclusive", tone: "warn" },
};

type Rule = "stays_up" | "walks" | "recovers_speed";

/** One saved test: run it on a policy (or a checkpoint you added), optionally against another. */
function SavedTest({
  card,
  robot,
  onWatch,
  onRemoved,
  preset,
}: {
  card: TestCard;
  robot: RobotInfo;
  onWatch: (runId: string) => void;
  onRemoved: () => void;
  preset: TestResult | null;
}) {
  // A policy by its title, as everywhere else in the app (a checkpoint's key when it has none).
  const titleOf = (key: string) => robot.policies.find((p) => p.key === key)?.title ?? key;
  // The next run worth making is on another policy than the one the test was saved from.
  const [policy, setPolicy] = useState(
    robot.policies.find((p) => p.key !== card.referencePolicy)?.key ?? card.referencePolicy ?? "",
  );
  const [against, setAgainst] = useState("");
  const [copied, setCopied] = useState(false);
  // A checkpoint added after the card was drawn is the run to make next: move to it, unless the
  // person already chose another policy.
  const keys = robot.policies.map((p) => p.key).join(",");
  const [seen, setSeen] = useState(keys);
  if (keys !== seen) {
    setSeen(keys);
    const before = new Set(seen.split(","));
    const added = robot.policies.find((p) => !before.has(p.key));
    if (added && policy === card.referencePolicy) setPolicy(added.key);
  }
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<TestResult | null>(preset);
  const [error, setError] = useState<string | null>(null);
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.runTest(card.file, policy, against || null));
    } catch (e) {
      setResult(null);
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const words = result ? STATUS_WORDS[result.status] : null;
  return (
    <li className="saved-test" data-testid="saved-test">
      <p className="small">
        <strong>{card.name}</strong>
      </p>
      <p className="muted small">
        The robot {card.rule}.
        {card.referencePolicy &&
          ` Saved from the ${titleOf(card.referencePolicy)}, which ${card.referencePassed ? "passes" : "fails"} it.`}
        {card.view?.startsWith("https://") && (
          <>
            {" "}
            <a href={card.view} target="_blank" rel="noopener noreferrer">
              Watch the case
            </a>
          </>
        )}
      </p>
      <div className="prove-row">
        <label className="small">
          Run on{" "}
          <select value={policy} onChange={(e) => setPolicy(e.target.value)} aria-label="Policy to test">
            {robot.policies.map((p) => (
              <option key={p.key} value={p.key}>
                {p.title}
              </option>
            ))}
          </select>
        </label>
        <label className="small">
          against{" "}
          <select value={against} onChange={(e) => setAgainst(e.target.value)} aria-label="Policy to compare with">
            <option value="">the saved result</option>
            {robot.policies
              .filter((p) => p.key !== policy)
              .map((p) => (
                <option key={p.key} value={p.key}>
                  {p.title}
                </option>
              ))}
          </select>
        </label>
        <button type="button" className="primary" disabled={busy || !policy} onClick={() => void run()}>
          {busy ? "Running…" : "Run"}
        </button>
        <button
          type="button"
          className="link"
          onClick={() => void api.deleteTest(card.file).then(onRemoved, (e) => setError(errorText(e)))}
        >
          Remove this test
        </button>
      </div>
      {error && (
        <p className="small tone-bad" role="alert">
          {error}{" "}
          <button type="button" className="link" onClick={() => setError(null)}>
            Dismiss
          </button>
        </p>
      )}
      {result && words && (
        <div className="sandbox-result" data-testid="test-result">
          <p className="small">
            <span className={`status ${words.tone}`}>{words.label}</span>{" "}
            {result.candidate && (
              <>
                {titleOf(result.candidate.policy)}: {result.candidate.why}
              </>
            )}
          </p>
          {result.reference && (
            <p className="muted small">
              {titleOf(result.reference.policy)} ({result.reference_rerun ? "rerun now" : "when the test was saved"}):{" "}
              {result.reference.why}
            </p>
          )}
          {result.reasons.map((reason) => (
            <p key={reason} className="small tone-bad">
              {reason}
            </p>
          ))}
          <p className="small">
            {Object.entries(result.runs).map(([key, id]) => (
              <button key={key} type="button" className="link" onClick={() => onWatch(id)}>
                Watch {titleOf(key)}
              </button>
            ))}{" "}
            <button
              type="button"
              className="link"
              onClick={() =>
                void navigator.clipboard?.writeText(result.markdown).then(() => {
                  setCopied(true);
                  window.setTimeout(() => setCopied(false), 2000);
                })
              }
            >
              {copied ? "Copied" : "Copy for a pull request"}
            </button>
          </p>
        </div>
      )}
    </li>
  );
}

/**
 * Regression tests: save the replay you are watching as a file a team can rerun, open one that
 * someone sent, run it on another policy, and add a checkpoint of your own to run it on.
 */
export function RegressionPanel({
  robot,
  run,
  onWatch,
  onRobotsChanged,
  preset = null,
}: {
  robot: RobotInfo;
  run: RunDetail | null;
  onWatch: (runId: string) => void;
  onRobotsChanged: () => void;
  /** A result already in hand for one saved test (the sample's), shown without running again. */
  preset?: { file: string; result: TestResult } | null;
}) {
  const [tests, setTests] = useState<TestCard[]>([]);
  const [rule, setRule] = useState<Rule>("stays_up");
  const [within, setWithin] = useState(2);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<TestCard | null>(null);
  const [path, setPath] = useState("");
  const [name, setName] = useState("");

  const reload = useCallback(async () => {
    try {
      setTests(await api.tests(robot.key));
    } catch {
      setTests([]);
    }
  }, [robot.key]);
  useEffect(() => {
    void reload();
    const again = () => void reload();
    window.addEventListener(TESTS_CHANGED, again);
    return () => window.removeEventListener(TESTS_CHANGED, again);
  }, [reload]);

  const fail = (e: unknown) => {
    setNote(null);
    setError(errorText(e));
  };

  const save = async () => {
    if (!run) return;
    setError(null);
    try {
      const made = await api.saveTest(run.id, rule, within);
      setSaved(made.test);
      setNote("Saved. Keep the file in your repository to rerun it on any checkpoint.");
      await reload();
    } catch (e) {
      setSaved(null);
      fail(e);
    }
  };

  const open = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const card = await api.openTest(await file.text());
      setNote(`Opened “${card.name}”.`);
      await reload();
    } catch (e) {
      fail(e);
    }
  };

  const addCheckpoint = async () => {
    setError(null);
    try {
      const made = await api.addCheckpoint(robot.key, path, name);
      const from = made.source ? ` (${made.source})` : "";
      const warn = (made.notes ?? []).join(" ");
      setNote(`Added ${made.policy}${from}: choose it under “Run on”.${warn ? ` Note: ${warn}` : ""}`);
      setPath("");
      setName("");
      onRobotsChanged();
    } catch (e) {
      fail(e);
    }
  };

  // The rules about walking fit a policy that walks: not an arm, not a robot that only stands.
  const walks = robot.base !== "fixed" && robot.policies.find((p) => p.key === run?.policy)?.walks !== false;
  return (
    <section className="panel" data-testid="regression-tests">
      <h2 className="eyebrow">Regression tests</h2>
      {run && (
        <>
          <p className="body">
            Keep this replay as a test: the same case, a rule for passing, to rerun on any new checkpoint.
          </p>
          <div className="prove-row">
            <select value={rule} onChange={(e) => setRule(e.target.value as Rule)} aria-label="Rule for passing">
              <option value="stays_up">Stays on its feet</option>
              {walks && <option value="walks">Keeps walking</option>}
              {walks && run.events.pushAt !== null && <option value="recovers_speed">Speed back within…</option>}
            </select>
            {rule === "recovers_speed" && (
              <label className="small">
                <input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  value={within}
                  onChange={(e) => setWithin(Number(e.target.value))}
                  aria-label="Seconds allowed"
                  style={{ width: "4.5em" }}
                />{" "}
                s
              </label>
            )}
            <button type="button" className="primary" onClick={() => void save()}>
              Save as regression test
            </button>
          </div>
          {saved && (
            <p className="small">
              <a href={api.testFileUrl(saved.file)} download={saved.file}>
                Download {saved.file}
              </a>
            </p>
          )}
        </>
      )}

      {tests.length > 0 && (
        <>
          <h3 className="eyebrow sub">Saved tests</h3>
          <ul className="saved-tests">
            {tests.map((card) => (
              <SavedTest
                key={card.file}
                card={card}
                robot={robot}
                onWatch={onWatch} onRemoved={() => void reload()}
                preset={preset && preset.file === card.file ? preset.result : null}
              />
            ))}
          </ul>
        </>
      )}

      <div className="prove-row">
        <label className="small">
          <span className="ghost file-button">Open a saved test…</span>
          <input
            type="file"
            accept=".json,application/json"
            style={{ display: "none" }}
            aria-label="Open a saved test"
            onChange={(e) => {
              void open(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      </div>

      {robot.acceptsCheckpoints !== false && (
      <details className="plugins-list">
        <summary>Add a checkpoint of your own</summary>
        <p className="muted small">
          A policy file for {robot.title}: .onnx, .pt (a TorchScript export, or a training checkpoint such as
          model_1500.pt from legged_gym, Isaac Lab or mjlab; no PyTorch needed) or .npz. Nothing is copied; it is
          listed beside the robot&apos;s own policies.
        </p>
        <div className="prove-row">
          <input
            type="text"
            value={path}
            placeholder="Path to the policy file (.onnx or .pt)"
            onChange={(e) => setPath(e.target.value)}
            aria-label="Path to the checkpoint file"
          />
          <input
            type="text"
            value={name}
            placeholder="Name (optional)"
            onChange={(e) => setName(e.target.value)}
            aria-label="Name for the checkpoint"
            style={{ width: "10em" }}
          />
          <button type="button" className="ghost" disabled={!path.trim()} onClick={() => void addCheckpoint()}>
            Add
          </button>
        </div>
      </details>
      )}

      {note && (
        <p className="muted small" role="status">
          {note}
        </p>
      )}
      {error && (
        <p className="small tone-bad" role="alert">
          {error}{" "}
          <button type="button" className="link" onClick={() => setError(null)}>
            Dismiss
          </button>
        </p>
      )}
    </section>
  );
}
