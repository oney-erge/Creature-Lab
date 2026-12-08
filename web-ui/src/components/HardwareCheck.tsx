import type { HardwareReport } from "../types";

const WORD: Record<string, string> = { ok: "OK", check: "Check", risk: "Risk", info: "Info" };
const TONE: Record<string, string> = { ok: "good", check: "warn", risk: "bad", info: "muted" };

/** Ready for hardware? What the policy's normal walking would ask of the real joints, motors and
 * feet, by rules of thumb (hardware.py). */
export function HardwareCheck({ report, policyTitle }: { report: HardwareReport; policyTitle: string }) {
  return (
    <section className="panel" data-testid="hardware-check">
      <h2 className="eyebrow">Ready for hardware? · {policyTitle}</h2>
      <p className="body">{report.verdict}</p>
      <ul className="hardware-items">
        {report.items.map((item) => (
          <li key={item.key} title={item.rule}>
            <span className={`tag tone-${TONE[item.status] ?? "muted"}`}>{WORD[item.status] ?? item.status}</span>{" "}
            <strong>{item.title}</strong>: {item.value}
            <span className="muted small"> · {item.where}</span>
          </li>
        ))}
      </ul>
      <p className="muted small">
        From the plain walk, the changes of command and the loads. Hover an item for its rule of thumb.
      </p>
    </section>
  );
}
