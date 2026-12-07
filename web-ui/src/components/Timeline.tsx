import { useEffect, useSyncExternalStore } from "react";
import { firstDifference, pairName } from "../format";
import { formatTime, type Playback } from "../playback";
import type { RunDetail } from "../types";

const W = 600;
const H = 72;
const FALL_DEG = 60;

function pathFor(tilt: number[]): string {
  if (tilt.length < 2) return "";
  return tilt
    .map((deg, i) => {
      const x = (W * i) / (tilt.length - 1);
      const y = H - (H * Math.min(deg, 100)) / 100;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function isReplayKey(key: string): boolean {
  return key === " " || key === "k" || key === "K" || key === "ArrowLeft" || key === "ArrowRight";
}

/** True when the focused element uses these keys itself (a field, a slider, a button, a link). */
export function ownsKeys(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return !!target.closest("input, textarea, select, button, a[href], [role='slider'], [role='tab']");
}

interface Props {
  playback: Playback;
  run: RunDetail | null;
  /** The same shove under the other policy: drawn as a second line, in its own colour. */
  other?: RunDetail | null;
}

/** Lean angle over the run, with the shove, the fall, the get-up, and a draggable playhead. */
export function Timeline({ playback, run, other = null }: Props) {
  const state = useSyncExternalStore(playback.subscribe, playback.getSnapshot);
  const duration = run?.duration ?? 0;
  // A finished replay holds its last frame for a moment past the end before looping; the clock
  // and the playhead stay at the end meanwhile ("5.0 s / 5.0 s", not "5.7 s / 5.0 s").
  const shown = duration > 0 ? Math.min(state.time, duration) : state.time;
  const x = (t: number) => (duration > 0 ? (W * t) / duration : 0);
  const events = run?.events;
  const slow = state.rate < 0.99;
  // Where the two policies first part ways after the shove: pinned on the shared timeline.
  const diffAt =
    run && other && events?.pushAt != null
      ? firstDifference(run.tilt, other.tilt, duration, events.pushAt)
      : null;

  // The replay from the keyboard, wherever the focus is not already using the key: Space or K
  // plays and pauses, the arrow keys move a second (the position slider steps finer when focused).
  useEffect(() => {
    if (!run) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      if (!isReplayKey(event.key) || ownsKeys(event.target)) return;
      if (document.querySelector('[aria-modal="true"]')) return;
      event.preventDefault();
      if (event.key === " " || event.key === "k" || event.key === "K") playback.toggle();
      else {
        const now = playback.getSnapshot().time;
        playback.seek(Math.max(0, Math.min(duration, now + (event.key === "ArrowLeft" ? -1 : 1))));
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [run, playback, duration]);

  return (
    <section className="timeline" aria-label="Timeline">
      <div className="timeline-bar">
        <button
          type="button"
          className="play"
          onClick={() => playback.toggle()}
          aria-label={state.playing ? "Pause" : "Play"}
          aria-keyshortcuts="Space K"
          title={state.playing ? "Pause (Space)" : "Play (Space)"}
          disabled={!run}
        >
          {state.playing ? (
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <rect x="2" y="1" width="3.5" height="12" rx="1" />
              <rect x="8.5" y="1" width="3.5" height="12" rx="1" />
            </svg>
          ) : (
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <path d="M3 1.5 12.5 7 3 12.5Z" />
            </svg>
          )}
        </button>
        <span className="mono clock" data-testid="clock">
          {formatTime(shown)} / {formatTime(duration)}
        </span>
        <span className={`slow-pill${slow ? " on" : ""}`} aria-live="polite">
          {slow ? `${state.rate.toFixed(2).replace(/0$/, "")}× slow motion` : "Normal speed"}
        </span>
        <div className="spacer" />
        <div className="seg small" role="group" aria-label="Playback speed">
          {[0.25, 0.5, 1].map((s) => (
            <button
              key={s}
              type="button"
              aria-pressed={state.speed === s}
              onClick={() => playback.setSpeed(s)}
            >
              {s}×
            </button>
          ))}
        </div>
        <label className="check">
          <input
            type="checkbox"
            checked={state.auto}
            onChange={(e) => playback.setAuto(e.target.checked)}
          />
          Slow down at the fall
        </label>
      </div>

      <div className="chart-wrap">
        <svg
          viewBox={`0 0 ${W} ${H + 8}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={run ? `Lean angle over the run. ${run.verdict}` : "Lean angle chart"}
        >
          <rect x="0" y="0" width={W} height={H} className="chart-bg" />
          <line
            x1="0"
            x2={W}
            y1={H - (H * FALL_DEG) / 100}
            y2={H - (H * FALL_DEG) / 100}
            className="fall-line"
          />
          {events?.pushAt != null && (
            <rect
              x={x(events.pushAt)}
              y="0"
              width={Math.max(x(events.pushFor), 5)}
              height={H}
              className="push-band"
            />
          )}
          {events?.recoveredAt != null && (
            <line x1={x(events.recoveredAt)} x2={x(events.recoveredAt)} y1="0" y2={H} className="up-line" />
          )}
          {events?.fallAt != null && (
            <line x1={x(events.fallAt)} x2={x(events.fallAt)} y1="0" y2={H} className="fall-mark" />
          )}
          {diffAt != null && (
            <line x1={x(diffAt)} x2={x(diffAt)} y1="0" y2={H} className="diff-mark" />
          )}
          {other && <polyline points={pathFor(other.tilt)} className="tilt b" />}
          {run && <polyline points={pathFor(run.tilt)} className="tilt" />}
          <rect x="0" y={H + 2} width={W} height="5" rx="2.5" className="rail" />
          <rect x="0" y={H + 2} width={x(shown)} height="5" rx="2.5" className="rail-fill" />
          <line x1={x(shown)} x2={x(shown)} y1="0" y2={H} className="playhead" />
        </svg>
        <input
          className="scrub"
          type="range"
          min={0}
          max={duration || 1}
          step={0.02}
          value={Math.min(state.time, duration || 1)}
          disabled={!run}
          aria-label="Playback position"
          aria-valuetext={formatTime(shown)}
          onChange={(e) => playback.seek(Number(e.target.value))}
        />
      </div>

      <div className="axis" aria-hidden="true">
        {Array.from({ length: Math.floor(duration / 2) + 1 }, (_, i) => i * 2).map((t) => (
          <span key={t} style={{ left: `${duration > 0 ? (100 * t) / duration : 0}%` }}>
            {t} s
          </span>
        ))}
      </div>

      <div className="legend">
        {events?.pushAt != null && (
          <span>
            <i className="swatch push" /> Shove at {formatTime(events.pushAt)}
          </span>
        )}
        {diffAt != null && (
          <span>
            <i className="swatch diff" /> The runs part at{" "}
            <button type="button" className="link" onClick={() => playback.seek(diffAt)}>
              {formatTime(diffAt)}
            </button>
          </span>
        )}
        <span>
          <i className="swatch fall" /> Fall line (60°)
        </span>
        {other && run ? (
          <>
            <span>
              <i className="swatch tilt" /> {pairName(run, other)}
            </span>
            <span>
              <i className="swatch tilt-b" /> {pairName(other, run)}
            </span>
          </>
        ) : (
          <span>
            <i className="swatch tilt" /> Lean angle
          </span>
        )}
        {events?.recoveredAt != null && (
          <span>
            <i className="swatch up" /> Back on its feet
          </span>
        )}
      </div>
    </section>
  );
}
