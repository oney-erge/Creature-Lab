import { useState } from "react";
import type { TrainAdvice } from "../types";

const FRAMEWORKS = ["mjlab", "Isaac Lab", "legged_gym"] as const;
const STORE = "creature-lab.framework";

function storedFramework(): string {
  try {
    const saved = window.localStorage.getItem(STORE);
    return saved && (FRAMEWORKS as readonly string[]).includes(saved) ? saved : "mjlab";
  } catch {
    return "mjlab";
  }
}

/** What a policy's check-up failures suggest changing in training, with the setting to change in
 * the framework the person trains with. */
export function TrainNext({ advice, policyTitle }: { advice: TrainAdvice[]; policyTitle: string }) {
  const [framework, setFramework] = useState(storedFramework);
  if (advice.length === 0) return null;
  const pick = (name: string) => {
    setFramework(name);
    try {
      window.localStorage.setItem(STORE, name);
    } catch {
      /* private mode: the choice lasts this visit */
    }
  };
  return (
    <section className="panel" data-testid="train-next">
      <h2 className="eyebrow">Train next · {policyTitle}</h2>
      <p className="muted small">
        What its failures suggest changing in training. Starting points, not answers: train, check up the new
        policy, compare.
      </p>
      <div className="seg" role="group" aria-label="Training framework">
        {FRAMEWORKS.map((name) => (
          <button key={name} type="button" aria-pressed={name === framework} onClick={() => pick(name)}>
            {name}
          </button>
        ))}
      </div>
      <ol className="train-next">
        {advice.map((item) => (
          <li key={item.key}>
            <strong>{item.title}.</strong> <span className="muted">{item.evidence}</span>
            <p className="small">{item.change}</p>
            {item.settings[framework] && (
              <p className="small">
                <code>{item.settings[framework]}</code>
              </p>
            )}
          </li>
        ))}
      </ol>
    </section>
  );
}
