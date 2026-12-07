import { useEffect, useState } from "react";

import { api } from "../api";
import type { FollowedRun } from "../types";

/** Training runs followed with `creature-lab robots watch`: which checkpoint to keep, and the chart. */
export function FollowedRuns({ robot }: { robot: string }) {
  const [runs, setRuns] = useState<FollowedRun[]>([]);
  useEffect(() => {
    let live = true;
    api
      .followedRuns(robot)
      .then((found) => live && setRuns(found))
      .catch(() => live && setRuns([]));
    return () => {
      live = false;
    };
  }, [robot]);
  if (runs.length === 0) return null;
  return (
    <section className="panel" data-testid="followed-runs">
      <h2 className="eyebrow">Checkpoints over training</h2>
      {runs.map((run) => {
        const worse = Object.entries(run.firstWorse);
        return (
          <div key={run.name} className="sandbox-result">
            <p className="small">
              <strong>{run.name}</strong> · {run.checkpoints.length} checkpoints, {run.cases} cases
              {run.baseline ? `, compared with ${run.baseline}` : ""}
            </p>
            <p className="verdict small-verdict">{run.recommendation}</p>
            <a href={api.followedChartUrl(run.name)} target="_blank" rel="noopener noreferrer">
              <img
                src={api.followedChartUrl(run.name)}
                alt={`Each of ${run.cases} cases across ${run.checkpoints.length} checkpoints: ok where it passed, x where it failed`}
                style={{ maxWidth: "100%", height: "auto" }}
              />
            </a>
            <p className="small">
              <a href={api.followedChartUrl(run.name)} target="_blank" rel="noopener noreferrer">
                Open the chart full size
              </a>
            </p>
            {worse.length > 0 && (
              <ul className="small">
                {worse.map(([name, label]) => (
                  <li key={name}>
                    {name} first got worse at {label}
                  </li>
                ))}
              </ul>
            )}
          </div>
        );
      })}
      <p className="muted small">
        From <code>creature-lab robots watch</code>. Simulation, not hardware.
      </p>
    </section>
  );
}
