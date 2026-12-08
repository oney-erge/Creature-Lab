import type { GaitReport } from "../types";

/** How the feet walk in the plain walk (gait.py). */
export function Gait({ gait, policyTitle }: { gait: GaitReport; policyTitle: string }) {
  return (
    <section className="panel" data-testid="gait">
      <h2 className="eyebrow">How it walks · {policyTitle}</h2>
      <p className="body">{gait.summary}</p>
      <table className="gait-table small">
        <thead>
          <tr>
            <th scope="col">Foot</th>
            <th scope="col">On ground</th>
            <th scope="col">Steps/s</th>
            <th scope="col">Clears</th>
            <th scope="col">Slips</th>
          </tr>
        </thead>
        <tbody>
          {gait.feet.map((foot) => (
            <tr key={foot.name}>
              <th scope="row">{foot.name}</th>
              <td>{Math.round(foot.duty * 100)}%</td>
              <td>{foot.steps_per_s.toFixed(1)}</td>
              <td>{foot.clearance_cm === null ? "never" : `${foot.clearance_cm} cm`}</td>
              <td>{foot.slip_mps.toFixed(2)} m/s</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
