import { useEffect, useState } from "react";
import { api, STATIC, TESTS_CHANGED } from "../api";
import { errorText } from "../errors";
import type { PushMapStatus } from "../types";

/** The smallest shove that topples the policy, by direction (weakest.py): shows the push map when
 * there is one, and searches for it on request (a couple of minutes). */
export function WeakestPoint({ robot, policy, policyTitle }: { robot: string; policy: string; policyTitle: string }) {
  const [status, setStatus] = useState<PushMapStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setStatus(null);
    setError(null);
    api
      .weakest(robot, policy)
      .then((s) => live && setStatus(s))
      .catch(() => live && setStatus({ state: "none" }));
    return () => {
      live = false;
    };
  }, [robot, policy]);

  useEffect(() => {
    if (status?.state !== "running") return;
    const timer = window.setTimeout(() => {
      api
        .weakest(robot, policy)
        .then((next) => {
          setStatus(next);
          // The weakest case was just added to the saved tests: the tests panel lists it.
          if (next.state === "done") window.dispatchEvent(new Event(TESTS_CHANGED));
        })
        .catch((e) => setError(errorText(e)));
    }, 1500);
    return () => window.clearTimeout(timer);
  }, [status, robot, policy]);

  const search = () => {
    setError(null);
    api
      .findWeakest(robot, policy)
      .then(setStatus)
      .catch((e) => setError(errorText(e)));
  };

  // A recorded demo cannot search; it shows only the maps made when it was built.
  if (!status || (STATIC && status.state !== "done")) return null;
  return (
    <section className="panel" data-testid="weakest-point">
      <h2 className="eyebrow">Weakest point · {policyTitle}</h2>
      {status.state === "done" && (
        <>
          <p className="body">{status.summary}</p>
          {status.svg && (
            <img
              className="push-map"
              src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(status.svg)}`}
              alt={`Push map: the smallest shove that topples it from each direction. ${status.summary}`}
            />
          )}
          {!!status.tests && !STATIC && (
            <p className="muted small">
              The weakest case is under Saved tests as {status.tests} regression tests: 10% under its
              limit (it stands) and 10% over (it falls). Files: outputs/weakest/{status.folder}.
            </p>
          )}
          {!STATIC && (
            <button type="button" className="ghost" onClick={search}>
              Search again
            </button>
          )}
        </>
      )}
      {status.state === "none" && (
        <>
          <p className="muted small">
            The smallest shove that topples it, from eight directions at several moments of its stride. A couple of
            minutes.
          </p>
          <button type="button" className="ghost" onClick={search}>
            Find the weakest point
          </button>
        </>
      )}
      {status.state === "running" && (
        <p className="muted small" role="status">
          Searching… {Math.round((status.progress ?? 0) * 100)}% ({status.message})
        </p>
      )}
      {(status.state === "failed" || status.state === "busy") && (
        <>
          <p className="small tone-bad" role="alert">
            {status.message}
          </p>
          <button type="button" className="ghost" onClick={search}>
            Try again
          </button>
        </>
      )}
      {error && (
        <p className="small tone-bad" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
