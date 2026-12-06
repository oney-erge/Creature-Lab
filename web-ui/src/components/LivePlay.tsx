import { useEffect, useRef, useState } from "react";
import type * as THREE from "three";

import { api } from "../api";
import { RobotView } from "../robotView";
import type { LiveDescription, LiveFrame, LiveJoint, RobotInfo, TorqueReport } from "../types";

/** How often the browser asks for the live frame, and how often a held drag renews its push. */
const POLL_MS = 40;
const DRAG_MS = 80;
const GRAVITIES: [string, number][] = [
  ["Moon", 0.165],
  ["Mars", 0.38],
  ["Earth", 1],
];

function floats(values: (number | null)[]): Float32Array {
  const out = new Float32Array(values.length);
  values.forEach((value, index) => {
    out[index] = value ?? Number.NaN;
  });
  return out;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** A joint's angle as people read it: degrees, or centimetres for a sliding joint. */
function angleText(joint: LiveJoint, value: number): string {
  return joint.slide ? `${(value * 100).toFixed(1)} cm` : `${((value * 180) / Math.PI).toFixed(0)}°`;
}

function loadTone(share: number): string {
  const load = Math.abs(share);
  return load >= 0.98 ? "bad" : load >= 0.7 ? "warn" : "ok";
}

interface Props {
  robot: RobotInfo;
  /** Back to the check-up; absent when live play is the robot's only view (an arm). */
  onClose?: () => void;
}

/** Live play: the robot simulated as you watch. Drag a part to push it, pose it with a slider per
 * joint, and change its load, gravity and floor while it runs. */
export function LivePlay({ robot, onClose }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<RobotView | null>(null);
  const session = useRef<LiveDescription | null>(null);
  const drag = useRef<{ body: number; local: THREE.Vector3; x: number; y: number; timer: number } | null>(null);
  const [desc, setDesc] = useState<LiveDescription | null>(null);
  const [frame, setFrame] = useState<LiveFrame | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [goal, setGoal] = useState<Record<string, number>>({});
  const [pushN, setPushN] = useState(0);
  const [loadKg, setLoadKg] = useState(0);
  const [gravity, setGravity] = useState(1);
  const [grip, setGrip] = useState(1);
  const [note, setNote] = useState<string | null>(null);
  const [sizing, setSizing] = useState<TorqueReport | null>(null);

  useEffect(() => {
    if (!host.current) return;
    let stopped = false;
    const v = new RobotView(host.current);
    view.current = v;
    void (async () => {
      try {
        const d = await api.liveStart(robot.key);
        if (stopped) {
          void api.liveStop(d.id);
          return;
        }
        session.current = d;
        setDesc(d);
        setGoal(Object.fromEntries(d.joints.map((j) => [j.name, j.default])));
        setPushN(Math.round(d.massKg * 9.81 * 0.3));
        const scene = await api.scene(robot.key);
        await v.loadRobot(robot.key, robot.heightCm, scene, (id) => api.mesh(robot.key, id), true, robot.shoveReferenceN);
        let first = true;
        let shown = 0;
        while (!stopped) {
          const started = performance.now();
          const f = await api.liveFrame(d.id);
          if (stopped) break;
          v.setRun({ frames: 1, bodies: scene.bodyCount, data: floats(f.poses) }, { frames: 1, data: floats(f.overlay) }, 50, first);
          first = false;
          if (started - shown > 120) {
            setFrame(f); // the panel's numbers: about eight times a second is plenty
            shown = started;
          }
          if (!f.running) {
            setError("The live robot stopped because nobody was watching it. Open it again to restart.");
            break;
          }
          const wait = POLL_MS - (performance.now() - started);
          if (wait > 0) await sleep(wait);
        }
      } catch (e) {
        if (!stopped) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      stopped = true;
      if (drag.current) window.clearInterval(drag.current.timer);
      drag.current = null;
      if (session.current) void api.liveStop(session.current.id);
      session.current = null;
      v.dispose();
      view.current = null;
    };
  }, [robot.key, robot.heightCm, robot.shoveReferenceN]);

  // An arm's motor sizing follows the load slider (statics: instant on the server).
  const arm = desc?.base === "fixed";
  useEffect(() => {
    if (!arm) return;
    const timer = window.setTimeout(() => {
      api
        .torques(robot.key, loadKg)
        .then(setSizing)
        .catch(() => setSizing(null));
    }, 350);
    return () => window.clearTimeout(timer);
  }, [arm, robot.key, loadKg]);

  const send = (command: Parameters<typeof api.liveCommand>[1]) => {
    const id = session.current?.id;
    if (!id) return;
    api.liveCommand(id, command).catch((e) => setNote(e instanceof Error ? e.message : String(e)));
  };

  // ---- dragging a part pushes it -------------------------------------------------------------
  const pull = () => {
    const v = view.current;
    const d = drag.current;
    const info = session.current;
    if (!v || !d || !info) return;
    const anchor = v.bodyPoint(d.body, d.local);
    if (!anchor) return;
    const target = v.pointOnLevel(d.x, d.y, anchor.z);
    if (!target) return;
    v.setDragLine(anchor, target);
    // A pull the robot's height long pushes as hard as live play allows.
    const perMetre = info.maxPushN / Math.max(robot.heightCm / 100, 0.1);
    const force = target.clone().sub(anchor).multiplyScalar(perMetre);
    if (force.length() > info.maxPushN) force.setLength(info.maxPushN);
    send({ push: [force.x, force.y, force.z], pushBody: d.body, pushSeconds: (DRAG_MS * 2) / 1000 });
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !view.current || !session.current) return;
    const hit = view.current.pickBody(e.clientX, e.clientY);
    if (!hit) return; // the floor or the sky: let the camera turn
    e.stopPropagation();
    e.preventDefault();
    view.current.setOrbit(false);
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { body: hit.body, local: hit.local, x: e.clientX, y: e.clientY, timer: window.setInterval(pull, DRAG_MS) };
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    drag.current.x = e.clientX;
    drag.current.y = e.clientY;
  };
  const endDrag = () => {
    if (!drag.current) return;
    window.clearInterval(drag.current.timer);
    drag.current = null;
    view.current?.setOrbit(true);
    view.current?.setDragLine(null, null);
  };

  // ---- controls ------------------------------------------------------------------------------
  const pose = (joint: LiveJoint, value: number) => {
    setGoal((g) => ({ ...g, [joint.name]: value }));
    send({ targets: { [joint.name]: value } });
  };
  const reset = () => {
    if (desc) setGoal(Object.fromEntries(desc.joints.map((j) => [j.name, j.default])));
    send({ reset: true });
  };
  const savePose = async () => {
    const id = session.current?.id;
    if (!id) return;
    try {
      const saved = await api.liveSavePose(id);
      setNote(`Saved as its default pose in ${saved.saved}.`);
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e));
    }
  };
  const shove = (x: number, y: number) => send({ push: [x * pushN, y * pushN, 0], pushSeconds: 0.2 });

  const loads = frame?.loads ?? [];
  const status = !frame
    ? "Starting…"
    : frame.paused
      ? "Paused"
      : frame.fallen
        ? "Fell over"
        : arm
          ? "Holding"
          : "Standing";
  const statusTone = frame?.fallen ? "badge-bad" : frame?.paused ? "badge-stuck" : "badge-good";
  const maxLoad = Math.max(1, Math.round((desc?.massKg ?? 1) * (arm ? 1 : 0.5)));

  return (
    <>
      <main className="center" id="player" tabIndex={-1}>
        <div className="stage live-stage" data-testid="live-stage">
          <div
            ref={host}
            className="stage-canvas"
            onPointerDownCapture={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
          />
          <div className="hud tl">
            <strong>{robot.title}</strong> {desc ? desc.policyTitle : "live"}
          </div>
          <div className={`hud tr ${statusTone}`} role="status" aria-live="polite">
            {status}
            {frame ? ` · ${frame.t.toFixed(1)} s` : ""}
          </div>
          <div className="hud bl live-hint">Live simulation · drag any part of it to push it</div>
          {error && (
            <div className="stage-note error" role="alert">
              {error}
            </div>
          )}
        </div>
        <p className="muted small">
          MuJoCo runs it here, in real time, on this computer. {arm ? "Its base is bolted down; loads hang from its " + (desc?.loadBody ?? "tip") + "." : "It stands on the floor and can fall over."}
        </p>
      </main>

      <aside className="side-col live-panel" aria-label="Live controls">
        <section className="panel">
          <h2 className="eyebrow">Live · {robot.title}</h2>
          <div className="live-buttons">
            <button type="button" className="ghost" disabled={!desc} onClick={() => send({ paused: !frame?.paused })}>
              {frame?.paused ? "Resume" : "Pause"}
            </button>
            <button type="button" className="ghost" disabled={!desc} onClick={reset}>
              Start again
            </button>
            {desc?.walks && frame?.manual && (
              <button type="button" className="ghost" onClick={() => send({ release: true })}>
                Back to its policy
              </button>
            )}
            {onClose && (
              <button type="button" className="ghost" onClick={onClose}>
                Stop live play
              </button>
            )}
          </div>
          {note && (
            <p className="muted small" role="status">
              {note}
            </p>
          )}
        </section>

        <section className="panel">
          <h2 className="eyebrow">Push it</h2>
          <label className="slider">
            <span className="slider-head">
              <span>Strength</span>
              <output className="mono">{pushN} N</output>
            </span>
            <input
              type="range"
              min={0}
              max={desc ? Math.round(desc.maxPushN) : 100}
              step={1}
              value={pushN}
              onChange={(e) => setPushN(Number(e.target.value))}
              aria-label="Push strength in newtons"
            />
          </label>
          <div className="live-buttons push-pad" role="group" aria-label="Push it">
            <button type="button" className="ghost" disabled={!desc} onClick={() => shove(0, 1)}>
              To its left
            </button>
            <button type="button" className="ghost" disabled={!desc} onClick={() => shove(0, -1)}>
              To its right
            </button>
            <button type="button" className="ghost" disabled={!desc} onClick={() => shove(1, 0)}>
              Forward
            </button>
            <button type="button" className="ghost" disabled={!desc} onClick={() => shove(-1, 0)}>
              Back
            </button>
          </div>
          <p className="muted small">
            Pushes {arm ? `its ${desc?.loadBody ?? "tip"}` : "its trunk"} for 0.2 s. Or drag any part of it in the view.
          </p>
        </section>

        {desc && (
          <section className="panel">
            <h2 className="eyebrow">Joints</h2>
            <p className="muted small">
              {desc.walks && !frame?.manual
                ? "Its policy is driving. Move a slider to pose it by hand."
                : "Each slider is a joint's target; the bar is how hard its motor works."}
            </p>
            <div className="live-joints">
              {desc.joints.map((joint, index) => {
                const share = loads[index] ?? 0;
                const value = goal[joint.name] ?? joint.default;
                return (
                  <label className="slider live-joint" key={joint.name}>
                    <span className="slider-head">
                      <span className="mono small">{joint.name}</span>
                      <output className="mono">{angleText(joint, value)}</output>
                    </span>
                    <input
                      type="range"
                      min={joint.min}
                      max={joint.max}
                      step={(joint.max - joint.min) / 400 || 0.01}
                      value={value}
                      onChange={(e) => pose(joint, Number(e.target.value))}
                      aria-label={`${joint.name} target`}
                    />
                    <span className={`torque-bar ${loadTone(share)}`} title={`${Math.round(Math.abs(share) * 100)}% of ${joint.torqueLimit} ${joint.slide ? "N" : "N·m"}`}>
                      <span style={{ width: `${Math.min(100, Math.abs(share) * 100)}%` }} />
                    </span>
                  </label>
                );
              })}
            </div>
            {desc.canSavePose && (
              <button type="button" className="ghost" onClick={() => void savePose()}>
                Save this pose as its default
              </button>
            )}
          </section>
        )}

        <section className="panel">
          <h2 className="eyebrow">The world</h2>
          <label className="slider">
            <span className="slider-head">
              <span>Load {arm ? `at its ${desc?.loadBody ?? "tip"}` : "on its trunk"}</span>
              <output className="mono">{loadKg.toFixed(1)} kg</output>
            </span>
            <input
              type="range"
              min={0}
              max={maxLoad}
              step={maxLoad / 100}
              value={loadKg}
              onChange={(e) => {
                const kilos = Number(e.target.value);
                setLoadKg(kilos);
                send({ loadKg: kilos });
              }}
              aria-label="Load in kilograms"
            />
          </label>
          <label className="slider">
            <span className="slider-head">
              <span>Gravity</span>
              <output className="mono">{gravity.toFixed(2)}× Earth</output>
            </span>
            <input
              type="range"
              min={0}
              max={2}
              step={0.01}
              value={gravity}
              onChange={(e) => {
                const g = Number(e.target.value);
                setGravity(g);
                send({ gravity: g });
              }}
              aria-label="Gravity as a share of Earth's"
            />
          </label>
          <div className="live-buttons" role="group" aria-label="Gravity presets">
            {GRAVITIES.map(([name, g]) => (
              <button
                key={name}
                type="button"
                className="ghost"
                aria-pressed={Math.abs(gravity - g) < 0.005}
                onClick={() => {
                  setGravity(g);
                  send({ gravity: g });
                }}
              >
                {name}
              </button>
            ))}
          </div>
          {!arm && (
            <label className="slider">
              <span className="slider-head">
                <span>Floor grip</span>
                <output className="mono">{grip.toFixed(2)}×</output>
              </span>
              <input
                type="range"
                min={0.05}
                max={1.5}
                step={0.01}
                value={grip}
                onChange={(e) => {
                  const value = Number(e.target.value);
                  setGrip(value);
                  send({ grip: value });
                }}
                aria-label="Floor grip"
              />
            </label>
          )}
        </section>

        {arm && sizing && (
          <section className="panel" data-testid="motor-sizing">
            <h2 className="eyebrow">Motor sizing{sizing.load_kg ? ` · ${sizing.load_kg.toFixed(1)} kg` : ""}</h2>
            <p className="body">{sizing.summary}</p>
            <table className="sizing">
              <thead>
                <tr>
                  <th>Joint</th>
                  <th>Here</th>
                  <th>Worst pose</th>
                  <th>Holds</th>
                </tr>
              </thead>
              <tbody>
                {sizing.joints.map((row) => {
                  const here = (row.loaded ?? row.holding) / row.limit;
                  const worst = row.worst === null ? null : row.worst / row.limit;
                  return (
                    <tr key={row.joint}>
                      <td className="mono small">{row.joint}</td>
                      <td className={`load-${loadTone(here)}`}>{Math.round(here * 100)}%</td>
                      <td className={worst === null ? "" : `load-${loadTone(worst)}`}>{worst === null ? "–" : `${Math.round(worst * 100)}%`}</td>
                      <td>{row.max_load_kg === null ? "any" : `${row.max_load_kg.toFixed(1)} kg`}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="muted small">
              Statics: the torque each joint needs against gravity, as a share of its limit, here and in the worst of{" "}
              {sizing.samples} poses. The holding check runs from a terminal: creature-lab robots checkup {robot.key.replace(/_/g, "-")}
            </p>
          </section>
        )}
      </aside>
    </>
  );
}
