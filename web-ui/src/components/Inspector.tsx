import { compareSentence, conditionStatus, did, dotLabel, dotsFor, limitText, outcomeLabel, outcomeTone, severity, totals, whatIfSentence } from "../format";
import { Gait } from "./Gait";
import { HardwareCheck } from "./HardwareCheck";
import { WeakestPoint } from "./WeakestPoint";
import { TrainNext } from "./TrainNext";
import type {
  CheckupSummary,
  OwnShove,
  PluginValue,
  PluginsResponse,
  PolicySummary,
  RobotInfo,
  RunCard,
  RunDetail,
  SandboxCheckup,
  TestResult,
} from "../types";
import { FollowedRuns } from "./FollowedRuns";
import { RegressionPanel } from "./RegressionTests";
import { OwnShoveControls, PluginOption, ProveAFixPanel, ShareButton } from "./Sandbox";

export type WhatIfExtra = { shove?: OwnShove; params?: Record<string, PluginValue> };

interface Props {
  robot: RobotInfo;
  checkup: CheckupSummary | null;
  policyKey: string | null;
  onPolicy: (key: string) => void;
  run: RunDetail | null;
  onRun: (id: string) => void;
  /** The same test under another policy, if the check-up has one. */
  twin: RunCard | null;
  /** The same test under every other policy (a choice when there are two or more). */
  twins?: RunCard[];
  onTwin?: (id: string) => void;
  compare: boolean;
  onCompare: (on: boolean) => void;
  /** Ask for the same run with one thing changed (a key from `run.whatIfs`, or your own shove). */
  onWhatIf: (key: string, extra?: WhatIfExtra) => void;
  /** The change being run right now, if any. */
  asking: string | null;
  /** The sandbox (not in an exported copy): loaded plug-ins and check-ups run with a technique. */
  sandbox?: {
    plugins: PluginsResponse | null;
    results: SandboxCheckup[];
    busy: boolean;
    onCheckupWith: (technique: string) => void;
    onReload: () => void;
    /** A checkpoint was added: the robot list has a new policy. */
    onRobotsChanged: () => void;
    /** The result of the sample just run, shown under its saved test. */
    sampleResult?: { file: string; result: TestResult } | null;
  };
}

/** A pair is a "what if" when both runs are the same policy: the same robot with one change. */
const isWhatIf = (a: RunCard, b: RunCard) => a.policy === b.policy;

/** Which other policy to compare with, when the robot has more than one other. */
function TwinChoice({ twin, twins, onTwin }: { twin: RunCard; twins: RunCard[]; onTwin: (id: string) => void }) {
  if (twins.length < 2) return null;
  return (
    <div className="seg small twin-choice" role="group" aria-label="Compare with">
      {twins.map((t) => (
        <button
          key={t.id}
          type="button"
          aria-pressed={t.id === twin.id}
          onClick={() => onTwin(t.id)}
        >
          {t.policyTitle}
        </button>
      ))}
    </div>
  );
}

/** "Can it be fixed?": the same shove under another policy, one click away. */
function FixPanel({
  run,
  twin,
  twins,
  onTwin,
  onCompare,
}: {
  run: RunDetail;
  twin: RunCard;
  twins: RunCard[];
  onTwin: (id: string) => void;
  onCompare: (on: boolean) => void;
}) {
  if (isWhatIf(run, twin)) {
    return (
      <section className="panel fix" data-testid="fix">
        <h2 className="eyebrow">Against the original</h2>
        <p className="body">
          The original run {did(twin)}.
        </p>
        <button type="button" className="primary" onClick={() => onCompare(true)}>
          See both side by side
        </button>
      </section>
    );
  }
  const better = severity(twin.outcome) < severity(run.outcome);
  return (
    <section className="panel fix" data-testid="fix">
      <h2 className="eyebrow">{better ? "Can it be fixed?" : "Another policy"}</h2>
      <TwinChoice twin={twin} twins={twins} onTwin={onTwin} />
      <p className="body">
        {better
          ? `Yes, for this ${run.kind === "shove" ? "shove" : "test"}. The ${twin.policyTitle.toLowerCase()} met the same ${run.kind === "shove" ? "push" : "test"} and `
          : `The ${twin.policyTitle.toLowerCase()} met the same test and `}
        <strong className={`tone-${outcomeTone(twin.outcome, twin.stalled)}`}>{twin.outcomeText.toLowerCase()}</strong>.
      </p>
      <button type="button" className={better ? "primary" : "ghost"} onClick={() => onCompare(true)}>
        See both side by side
      </button>
    </section>
  );
}

/** The result of the comparison, in words, with the way back. */
function CompareVerdict({ run, twin, onCompare }: { run: RunDetail; twin: RunCard; onCompare: (on: boolean) => void }) {
  const same = isWhatIf(run, twin);
  const [original, changed] = run.whatIf ? [twin, run] : [run, twin];
  return (
    <section className="panel" data-testid="verdict">
      <h2 className="eyebrow">{same ? "Same run, one change" : "Same test, two policies"}</h2>
      <ul className="versus">
        {(same ? [original, changed] : [run, twin]).map((r) => (
          <li key={r.id}>
            <span className="versus-name">{same ? (r.whatIf ?? "The original run") : r.policyTitle}</span>
            <span className={`chip ${outcomeTone(r.outcome, r.stalled)}`}>{outcomeLabel(r)}</span>
          </li>
        ))}
      </ul>
      <p className="verdict tone-good">{same ? whatIfSentence(original, changed) : compareSentence(run, twin)}</p>
      <button type="button" className="ghost" onClick={() => onCompare(false)}>
        Back to one view
      </button>
    </section>
  );
}

/** "What if…": the same run with one thing changed, one click each. */
function WhatIfPanel({
  run,
  asking,
  onWhatIf,
}: {
  run: RunDetail;
  asking: string | null;
  onWhatIf: (key: string, extra?: WhatIfExtra) => void;
}) {
  const builtIn = run.whatIfs.filter((o) => !o.kind);
  const sandbox = run.whatIfs.filter((o) => o.kind);
  return (
    <section className="panel" data-testid="whatif">
      <h2 className="eyebrow">What if…</h2>
      <p className="body">
        Change one thing and run it again. It takes a second or two and is saved with this check-up.
      </p>
      <div className="whatifs">
        {builtIn.map((option) => (
          <button
            key={option.key}
            type="button"
            className="ghost"
            disabled={asking !== null}
            aria-busy={asking === option.key}
            onClick={() => onWhatIf(option.key)}
          >
            {asking === option.key ? "Running…" : option.label}
          </button>
        ))}
      </div>
      {sandbox.length > 0 && (
        <>
          <h3 className="eyebrow sub">Sandbox plug-ins</h3>
          <div className="whatifs">
            {sandbox.map((option) => (
              <PluginOption
                key={option.key}
                option={option}
                asking={asking}
                onRun={(key, params) => onWhatIf(key, params ? { params } : undefined)}
              />
            ))}
          </div>
        </>
      )}
      {run.shoveRange && (
        <OwnShoveControls
          key={run.id}
          range={run.shoveRange}
          asking={asking}
          onShove={(shove) => onWhatIf("own_shove", { shove })}
        />
      )}
    </section>
  );
}

function Evidence({ run }: { run: RunDetail }) {
  const blamed = (label: string) =>
    (run.cause === "pushed" && label === "Balance point vs feet") ||
    (run.cause === "slipped" && label === "Feet slide on the floor") ||
    (run.cause === "servos_saturated" && label === "Servos at their torque limit") ||
    (run.cause === "tripped" && label.startsWith("Foot against the side of")) ||
    (run.cause === "missed_footing" && label === "Foot below the stones") ||
    (run.cause === "weak_motor" && label === "Weak motor at its limit");
  const rows = run.evidence.filter((e) => !e.label.startsWith("Tilt passed"));
  return (
    <ul className="evidence">
      {rows.map((e) => (
        <li key={e.label} title={e.detail}>
          <span className={`bar ${blamed(e.label) ? "bad" : "ok"}`} />
          <span className="ev-text">
            <span className="ev-label">{e.label}</span>
            <span className="ev-value">{e.value}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

function ShoveMatrix({ policy, onRun }: { policy: PolicySummary; onRun: (id: string) => void }) {
  const { down, falls, total } = totals(policy);
  return (
    <section className="panel">
      <h2 className="eyebrow">Shoves that leave it on the floor</h2>
      <p className="big-number">
        <span className="mono">{down}</span>
        <span className="muted"> of {total} shoves · {falls} falls in all</span>
      </p>
      <div className="matrix">
        {policy.shoves.map((row) => {
          const target = row.fallRun ?? row.okRun;
          return (
            <div className="matrix-row" key={row.force}>
              <span className="mono force">{row.force} N</span>
              <span className="dots" role="img" aria-label={dotLabel(row)}>
                {dotsFor(row).map((kind, i) => (
                  <span key={i} className={`dot ${kind}`} />
                ))}
              </span>
              <button
                type="button"
                className="link"
                disabled={!target}
                onClick={() => target && onRun(target)}
                aria-label={`Watch a ${row.force} N shove`}
              >
                Watch
              </button>
            </div>
          );
        })}
      </div>
      <div className="legend">
        <span>
          <i className="dot up" /> Stayed up
        </span>
        <span>
          <i className="dot got" /> Fell, got up
        </span>
        <span>
          <i className="dot down" /> Stayed down
        </span>
      </div>
      <dl className="limits">
        <dt>Never falls</dt>
        <dd>{limitText(policy.neverFallsUpTo, policy)}</dd>
        <dt>Always ends up standing</dt>
        <dd>{limitText(policy.neverStaysDownUpTo, policy)}</dd>
      </dl>
    </section>
  );
}

export function Inspector({
  robot,
  checkup,
  policyKey,
  onPolicy,
  run,
  onRun,
  twin,
  twins = [],
  onTwin = () => undefined,
  compare,
  onCompare,
  onWhatIf,
  asking,
  sandbox,
}: Props) {
  const policy = checkup?.policies.find((p) => p.policy === policyKey) ?? checkup?.policies[0] ?? null;
  return (
    <aside className="side-col" aria-label="Inspector">
      {run && twin && compare && <CompareVerdict run={run} twin={twin} onCompare={onCompare} />}
      {checkup && checkup.policies.length > 0 && policy && (
        <section className="panel">
          <h2 className="eyebrow">Check-up · {robot.title}</h2>
          {checkup.policies.length > 1 && (
            <div className="seg" role="group" aria-label="Policy">
              {checkup.policies.map((p) => (
                <button
                  key={p.policy}
                  type="button"
                  aria-pressed={p.policy === policy.policy}
                  onClick={() => onPolicy(p.policy)}
                >
                  {p.title}
                </button>
              ))}
            </div>
          )}
          <p className="body">{policy.summary}</p>
          <p className="muted small">{policy.baseline}</p>
          {sandbox && <ShareButton robot={robot.key} policy={policy.policy} />}
        </section>
      )}
      {policy?.trainNext && policy.trainNext.length > 0 && (
        <TrainNext advice={policy.trainNext} policyTitle={policy.title} />
      )}
      {policy?.hardware && policy.hardware.items.length > 0 && (
        <HardwareCheck report={policy.hardware} policyTitle={policy.title} />
      )}
      {policy?.gait && <Gait gait={policy.gait} policyTitle={policy.title} />}
      {policy && robot.base !== "fixed" && (
        <WeakestPoint robot={robot.key} policy={policy.policy} policyTitle={policy.title} />
      )}

      {run && (
        <section className="panel" data-testid="explanation">
          <h2 className="eyebrow">What happened · {run.title}</h2>
          <p className={`verdict tone-${outcomeTone(run.outcome, run.stalled)}`}>{run.verdict}</p>
          {run.evidence.length > 0 && (
            <h3 className="eyebrow sub">Measured in this run</h3>
          )}
          {run.evidence.length > 0 && <Evidence run={run} />}
          {run.causeText && (
            <>
              <h3 className="eyebrow sub">Our reading of it{run.causeWords ? `: ${run.causeWords}` : ""}</h3>
              <p className="body">{run.causeText}</p>
            </>
          )}
          {run.outcome === "walked" && run.events.pushAt !== null && (
            <p className="muted small">Peak lean {run.peakTiltDeg}° (a fall is past 60°).</p>
          )}
        </section>
      )}

      {run && twin && !compare && (
        <FixPanel run={run} twin={twin} twins={twins} onTwin={onTwin} onCompare={onCompare} />
      )}

      {run && (run.whatIfs.length > 0 || run.shoveRange) && (
        <WhatIfPanel run={run} asking={asking} onWhatIf={onWhatIf} />
      )}

      {policy && policy.shoves.length > 0 && <ShoveMatrix policy={policy} onRun={onRun} />}

      {policy && policy.conditions.length > 0 && (
        <section className="panel">
          <h2 className="eyebrow">Floors, batteries and loads</h2>
          <ul className="conditions">
            {policy.conditions.map((c) => (
              <li key={c.label}>
                <button type="button" className="cond" disabled={!c.run} onClick={() => c.run && onRun(c.run)}>
                  <span className={`status ${conditionStatus(c).tone}`}>{conditionStatus(c).label}</span>
                  <span className="cond-text">
                    <span>{c.label}</span>
                    <span className="muted small">
                      {robot.policies.find((p) => p.key === policy.policy)?.walks === false
                        ? c.passed
                          ? "Stayed on its feet"
                          : "Fell over"
                        : `${Math.round(c.relativeDistance * 100)}% of normal distance`}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      <FollowedRuns robot={robot.key} />
      {sandbox && (
        <RegressionPanel
          robot={robot}
          run={run}
          onWatch={onRun}
          onRobotsChanged={sandbox.onRobotsChanged}
          preset={sandbox.sampleResult ?? null}
        />
      )}
      {sandbox && (
        <ProveAFixPanel
          plugins={sandbox.plugins}
          results={sandbox.results}
          busy={sandbox.busy}
          onCheckupWith={sandbox.onCheckupWith}
          onReload={sandbox.onReload}
        />
      )}
    </aside>
  );
}
