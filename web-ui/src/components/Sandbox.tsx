import { useState } from "react";

import { api } from "../api";
import type { OwnShove, PluginsResponse, PluginValue, SandboxCheckup, ShoveRange, WhatIfOption } from "../types";

/** A step that suits the range: half newtons for a desk robot, tens for a humanoid. */
function forceStep(max: number): number {
  if (max <= 20) return 0.5;
  if (max <= 200) return 5;
  return 10;
}

/** "Your own shove": how hard, which way and when; it runs in a second or two. */
export function OwnShoveControls({
  range,
  asking,
  onShove,
}: {
  range: ShoveRange;
  asking: string | null;
  onShove: (shove: OwnShove) => void;
}) {
  const step = forceStep(range.maxN);
  const [force, setForce] = useState(Math.min(range.defaultN, range.maxN));
  const [side, setSide] = useState<"left" | "right">(range.side);
  const [at, setAt] = useState(range.defaultAtS);
  return (
    <div className="own-shove" data-testid="own-shove">
      <h3 className="eyebrow">Your own shove</h3>
      <div className="sliders">
        <label className="slider">
          <span className="slider-head">
            <span>Strength</span>
            <output className="mono">{force.toFixed(step < 1 ? 1 : 0)} N</output>
          </span>
          <input
            type="range"
            min={step}
            max={range.maxN}
            step={step}
            value={force}
            onChange={(e) => setForce(Number(e.target.value))}
            aria-label="Shove strength in newtons"
          />
        </label>
        <label className="slider">
          <span className="slider-head">
            <span>When</span>
            <output className="mono">{at.toFixed(1)} s</output>
          </span>
          <input
            type="range"
            min={0}
            max={range.maxAtS}
            step={0.1}
            value={at}
            onChange={(e) => setAt(Number(e.target.value))}
            aria-label="When the shove starts, in seconds"
          />
        </label>
      </div>
      <div className="seg small" role="group" aria-label="Which way the shove pushes it">
        <button type="button" aria-pressed={side === "left"} onClick={() => setSide("left")}>
          To its left
        </button>
        <button type="button" aria-pressed={side === "right"} onClick={() => setSide("right")}>
          To its right
        </button>
      </div>
      <button
        type="button"
        className="primary"
        disabled={asking !== null}
        aria-busy={asking === "own_shove"}
        onClick={() => onShove({ push_n: force, push_side: side, push_at_s: Math.round(at * 10) / 10 })}
      >
        {asking === "own_shove" ? "Running…" : "Shove it"}
      </button>
    </div>
  );
}

function SettingInput({
  name,
  value,
  onChange,
}: {
  name: string;
  value: PluginValue;
  onChange: (value: PluginValue) => void;
}) {
  // "start_s" reads "start (s)", "force_n" reads "force (N)".
  const label = name
    .replace(/_s$/, " (s)")
    .replace(/_n$/, " (N)")
    .replace(/_/g, " ");
  if (typeof value === "boolean") {
    return (
      <label className="setting check">
        <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /> {label}
      </label>
    );
  }
  return (
    <label className="setting">
      <span>{label}</span>
      <input
        type={typeof value === "number" ? "number" : "text"}
        step="any"
        value={String(value)}
        onChange={(e) => {
          const raw = e.target.value;
          const number = Number(raw);
          onChange(typeof value === "number" && raw.trim() !== "" && Number.isFinite(number) ? number : raw);
        }}
      />
    </label>
  );
}

/** A plug-in in the "what if" menu: one click with its settings, or change them first. */
export function PluginOption({
  option,
  asking,
  onRun,
}: {
  option: WhatIfOption;
  asking: string | null;
  onRun: (key: string, params?: Record<string, PluginValue>) => void;
}) {
  const [open, setOpen] = useState(false);
  const [values, setValues] = useState<Record<string, PluginValue>>(option.params ?? {});
  const hasSettings = Object.keys(values).length > 0;
  return (
    <div className={`plugin-option${open ? " open" : ""}`}>
      <span className="plugin-buttons">
        <button
          type="button"
          className="ghost"
          disabled={asking !== null}
          aria-busy={asking === option.key}
          title={option.summary}
          onClick={() => onRun(option.key)}
        >
          {asking === option.key ? "Running…" : option.label}
        </button>
        {hasSettings && (
          <button
            type="button"
            className="ghost gear"
            aria-expanded={open}
            aria-label={`Settings of ${option.label}`}
            title="Change its settings"
            onClick={() => setOpen(!open)}
          >
            ⚙
          </button>
        )}
      </span>
      {open && (
        <div className="plugin-settings">
          {option.summary && <p className="muted small">{option.summary}</p>}
          {Object.entries(values).map(([name, value]) => (
            <SettingInput key={name} name={name} value={value} onChange={(v) => setValues({ ...values, [name]: v })} />
          ))}
          <button
            type="button"
            className="ghost"
            disabled={asking !== null}
            onClick={() => onRun(option.key, values)}
          >
            Run with these settings
          </button>
        </div>
      )}
    </div>
  );
}

function ComparisonResult({ item }: { item: SandboxCheckup }) {
  const c = item.comparison;
  const tone = !c ? "" : c.worse.length && !c.better.length ? "tone-bad" : c.better.length && !c.worse.length ? "tone-good" : "";
  return (
    <div className="sandbox-result">
      <p className="small">
        <strong>With {item.with}</strong> · {item.policyTitle}
      </p>
      {c ? (
        <>
          <p className={`verdict small-verdict ${tone}`}>{c.summary}</p>
          {c.better.length > 0 && (
            <p className="small">
              <span className="status pass">Better</span> {c.better.join(", ")}
            </p>
          )}
          {c.worse.length > 0 && (
            <p className="small">
              <span className="status fail">Worse</span> {c.worse.join(", ")}
            </p>
          )}
          <p className="muted small">
            Never falls up to {c.neverFallsUpToBefore ?? "none"} N before,{" "}
            {item.neverFallsUpTo ?? "none"} N with it.
          </p>
        </>
      ) : (
        <p className="muted small">No plain check-up of this policy to compare with.</p>
      )}
    </div>
  );
}

/** "Prove a fix": the whole check-up again with a technique, compared with the plain one. */
export function ProveAFixPanel({
  plugins,
  results,
  busy,
  onCheckupWith,
  onReload,
}: {
  plugins: PluginsResponse | null;
  results: SandboxCheckup[];
  busy: boolean;
  onCheckupWith: (technique: string) => void;
  onReload: () => void;
}) {
  const techniques = (plugins?.plugins ?? []).filter((p) => p.kind === "technique");
  const [choice, setChoice] = useState<string>("");
  const chosen = choice || techniques[0]?.name || "";
  return (
    <section className="panel" data-testid="prove-a-fix">
      <h2 className="eyebrow">Prove a fix</h2>
      <p className="body">
        Run the whole check-up again with a technique wrapped around the policy, and see which tests
        got better or worse. It takes as long as a check-up.
      </p>
      {techniques.length > 0 ? (
        <div className="prove-row">
          <select value={chosen} onChange={(e) => setChoice(e.target.value)} aria-label="Technique">
            {techniques.map((t) => (
              <option key={t.name} value={t.name}>
                {t.label}
              </option>
            ))}
          </select>
          <button type="button" className="primary" disabled={busy || !chosen} onClick={() => onCheckupWith(chosen)}>
            Run the check-up with it
          </button>
        </div>
      ) : (
        <p className="muted small">No technique is loaded.</p>
      )}
      {results.map((item) => (
        <ComparisonResult key={`${item.folder}-${item.policy}`} item={item} />
      ))}
      {plugins && (
        <details className="plugins-list">
          <summary>Sandbox plug-ins ({plugins.plugins.length})</summary>
          <ul>
            {plugins.plugins.map((p) => (
              <li key={`${p.kind}-${p.name}`}>
                <span className="mono small">{p.name}</span> <span className="muted small">{p.kind.replace("_", " ")}</span>
                {p.summary && <span className="small"> · {p.summary}</span>}
              </li>
            ))}
          </ul>
          {plugins.failed.map((f) => (
            <p key={f.file} className="small tone-bad">
              Not loaded: {f.file}: {f.error}
            </p>
          ))}
          <p className="muted small">
            Write your own in a few lines of Python: <code>creature-lab robots plugins new mine/my_plugins.py</code>,
            then <code>creature-lab robots plugins add mine</code>. Saved changes are picked up on the next run.
          </p>
          <button type="button" className="link" onClick={onReload}>
            Reload plug-ins
          </button>
        </details>
      )}
    </section>
  );
}

/** "Share this result": the robustness card in a new tab, and a line for a README copied. */
export function ShareButton({ robot, policy }: { robot: string; policy?: string }) {
  const [note, setNote] = useState<string | null>(null);
  const share = () => {
    // Opened inside the click, so a pop-up blocker lets it through.
    window.open(api.cardUrl(robot, policy), "_blank", "noopener");
    void (async () => {
      try {
        const card = await api.shareCard(robot, policy);
        await navigator.clipboard.writeText(`${card.claim}\n\n${card.markdown}`);
        setNote("Card opened in a new tab; a line for your README is copied.");
      } catch {
        setNote("Card opened in a new tab (save it from there).");
      }
    })();
  };
  return (
    <div className="share">
      <button type="button" className="ghost" onClick={share}>
        Share this result
      </button>
      {note && (
        <p className="muted small" role="status">
          {note}
        </p>
      )}
    </div>
  );
}
