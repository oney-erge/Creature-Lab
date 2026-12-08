import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { errorText } from "../errors";
import type { PackReport } from "../types";

const GUIDE = "https://github.com/oney-erge/Creature-Lab/blob/main/docs/ROBOT_PACKS.md";
const IMPORT_GUIDE = "https://github.com/oney-erge/Creature-Lab/blob/main/docs/IMPORT.md";

/** What the person has, which decides the check that fits. */
type Have = "model" | "policy" | "checkpoint";

const HAVE: { key: Have; label: string }[] = [
  { key: "model", label: "A model, no policy yet" },
  { key: "policy", label: "A model and a trained policy" },
  { key: "checkpoint", label: "A new policy for a robot in the list" },
];

interface Props {
  /** Called with the new robot's key once it is in the list. */
  onAdded: (key: string) => void;
  onCancel: () => void;
}

/** Asks for a robot's URDF or MuJoCo model (or a robot pack's folder), shows what is wrong with it in plain
 * words and what had to be assumed, and adds it. */
export function AddRobotDialog({ onAdded, onCancel }: Props) {
  const [have, setHave] = useState<Have>("model");
  const [path, setPath] = useState("");
  const [trainedIn, setTrainedIn] = useState("");
  const [busy, setBusy] = useState<"check" | "add" | null>(null);
  const [report, setReport] = useState<PackReport | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    input.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onCancel();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onCancel]);

  const edit = (value: string) => {
    setPath(value);
    setReport(null); // what was found belongs to the old path
    setProblem(null);
  };

  const run = async (kind: "check" | "add") => {
    setBusy(kind);
    setProblem(null);
    try {
      const run = have === "policy" && trainedIn.trim() ? trainedIn.trim() : undefined;
      const found = kind === "check" ? await api.checkRobotFolder(path, run) : await api.addRobotFolder(path, run);
      if (kind === "add" && found.added && found.key) {
        onAdded(found.key);
        return;
      }
      setReport(found);
    } catch (e) {
      setReport(null);
      setProblem(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (busy || (!path.trim() && !trainedIn.trim())) return;
    void run(report?.ok ? "add" : "check");
  };

  const ready = report?.ok === true;
  return (
    <div className="scrim" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <form className="dialog" role="dialog" aria-modal="true" aria-labelledby="add-robot-title" onSubmit={submit}>
        <h2 id="add-robot-title">Add your own robot</h2>
        <fieldset className="have">
          <legend>What do you have?</legend>
          <div className="seg" role="group" aria-label="What do you have?">
            {HAVE.map((option) => (
              <button
                key={option.key}
                type="button"
                aria-pressed={have === option.key}
                onClick={() => {
                  setHave(option.key);
                  edit("");
                }}
              >
                {option.label}
              </button>
            ))}
          </div>
        </fieldset>
        {have === "model" && (
          <p className="lede" data-testid="have-model">
            Point Creature Lab at your robot&apos;s URDF, xacro or MuJoCo model. With no policy it holds its pose, so
            its check-up is a <strong>standing check</strong>: shoves, loads and weak motors while it stands (an arm
            gets a <strong>holding check</strong> with loads at its tip). It says what it had to assume, such as a
            torque limit the file does not give.{" "}
            <a href={IMPORT_GUIDE} target="_blank" rel="noopener noreferrer">
              What import assumes
            </a>
          </p>
        )}
        {have === "policy" && (
          <p className="lede" data-testid="have-policy">
            Give your robot&apos;s URDF or MuJoCo model and <strong>where its policy was trained</strong>: an Isaac
            Lab run folder (it reads <code>params/env.yaml</code> and the exported policy), or a unitree_rl_gym
            deploy config (<code>.yaml</code>, which names its own model). Creature Lab writes the{" "}
            <code>robot.toml</code> from them: the observations, gains, default pose and joint order. Or give a
            robot pack you already have (a folder with <code>robot.toml</code>). Its check-up shoves it{" "}
            <strong>while it walks</strong>; if it will not walk, <code>creature-lab robots doctor</code> finds the
            setting that stops it.{" "}
            <a href={GUIDE} target="_blank" rel="noopener noreferrer">
              How to set one up
            </a>
          </p>
        )}
        {have === "checkpoint" && (
          <p className="lede" data-testid="have-checkpoint">
            Open that robot in the list, then <strong>Add a checkpoint of your own</strong> under{" "}
            <em>Regression tests</em>: your saved tests run on it beside the robot&apos;s own policy. An{" "}
            <code>.onnx</code> or a PyTorch <code>.pt</code> works (a TorchScript export, or a training checkpoint
            such as <code>model_1500.pt</code>), so a policy you trained for the Unitree G1, H1 or H1-2 with
            unitree_rl_gym goes straight in. A training run that is still going can be followed with{" "}
            <code>creature-lab robots watch</code>.
          </p>
        )}
        {have !== "checkpoint" && (
          <>
            <label className="field">
              <span>
                {have === "model" ? "Model file on this computer" : "Model file, or a robot pack's folder"}
              </span>
              <input
                ref={input}
                type="text"
                value={path}
                onChange={(e) => edit(e.target.value)}
                placeholder={have === "model" ? "C:\\robots\\my-robot\\robot.urdf" : "C:\\robots\\my_pack"}
                spellCheck={false}
                autoComplete="off"
                aria-describedby="add-robot-note"
              />
            </label>
            {have === "policy" && (
              <label className="field">
                <span>Where it was trained (optional)</span>
                <input
                  type="text"
                  value={trainedIn}
                  onChange={(e) => {
                    setTrainedIn(e.target.value);
                    setReport(null);
                    setProblem(null);
                  }}
                  placeholder="logs/rsl_rl/go2_flat/2026-12-01_10-00-00  or  deploy_mujoco/configs/g1.yaml"
                  spellCheck={false}
                  autoComplete="off"
                  aria-label="Where it was trained: an Isaac Lab run folder or a unitree_rl_gym deploy config"
                />
              </label>
            )}
            <p id="add-robot-note" className="muted small">
              Only add files you trust: Creature Lab opens the model, its meshes and any policy files.
            </p>
          </>
        )}

        {busy && (
          <p className="muted" role="status">
            {busy === "check" ? "Checking, and standing or walking the robot for a few seconds…" : "Adding…"}
          </p>
        )}
        {problem && (
          <p className="warn" role="alert">
            {problem}
          </p>
        )}
        {report && (
          <div className="pack-report" role="status">
            {report.errors.length > 0 && (
              <>
                <h3 className="tone-bad">Fix this first</h3>
                <ul className="pack-problems bad">
                  {report.errors.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </>
            )}
            {report.warnings.length > 0 && (
              <>
                <h3>Worth a look</h3>
                <ul className="pack-problems">
                  {report.warnings.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </>
            )}
            {ready && (
              <p className="pack-ok">
                {report.title ? `${report.title} is ready to add.` : "Ready to add."}
              </p>
            )}
            {report.facts.length > 0 && (
              <dl className="pack-facts">
                {report.facts.map((fact) => (
                  <div key={fact.name}>
                    <dt>{fact.name}</dt>
                    <dd>{fact.value}</dd>
                  </div>
                ))}
              </dl>
            )}
          </div>
        )}

        <div className="dialog-actions">
          <button type="button" className="ghost" onClick={onCancel}>
            Cancel
          </button>
          {have === "checkpoint" ? null : ready ? (
            <button type="submit" className="primary" disabled={busy !== null}>
              {report?.title ? `Add ${report.title}` : "Add this robot"}
            </button>
          ) : (
            <button type="submit" className="primary" disabled={busy !== null || (!path.trim() && !trainedIn.trim())}>
              Check it
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
