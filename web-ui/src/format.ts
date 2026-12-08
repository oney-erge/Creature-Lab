import type { DesignChange, Outcome, PolicySummary, RunCard, ShoveResult, ShoveRow } from "./types";

export type Tone = "good" | "ok" | "bad" | "stuck";

/** A walk that stopped making headway is not a fall, and not fine either. */
export function outcomeTone(outcome: Outcome, stalled = false): Tone {
  if (outcome === "walked") return stalled ? "stuck" : "ok";
  return outcome === "fell_and_got_up" ? "good" : "bad";
}

/** A condition's status chip: "Pass", "Stuck" (stayed up, went nowhere) or "Fail" (fell). */
export function conditionStatus(row: {
  passed: boolean;
  stalled?: boolean;
  followed?: number | null;
  fell?: boolean;
}): { label: string; tone: string } {
  if (row.passed) return { label: "Pass", tone: "pass" };
  // A change of command it did only part of, without falling: not stuck, just short of it.
  if (row.followed != null && !row.fell) return { label: "Partly", tone: "stuck" };
  return row.stalled ? { label: "Stuck", tone: "stuck" } : { label: "Fail", tone: "fail" };
}

/** What a row of the check-up's tests measured: how much of a command it did, or how far it went. */
export function conditionMeasure(row: { followed?: number | null; relativeDistance: number }): string {
  if (row.followed != null) return `Did ${Math.round(row.followed * 100)}% of what it was asked`;
  return `${Math.round(row.relativeDistance * 100)}% of normal distance`;
}

export type Dot = "up" | "got" | "down";

/** One entry per shove at a strength, best result first. */
export function dotsFor(row: ShoveRow): Dot[] {
  return [
    ...Array<Dot>(row.stayedUp).fill("up"),
    ...Array<Dot>(row.gotUp).fill("got"),
    ...Array<Dot>(row.stayedDown).fill("down"),
  ];
}

export function dotLabel(row: ShoveRow): string {
  return `${row.force} N: ${row.stayedUp} stayed up, ${row.gotUp} fell and got up, ${row.stayedDown} stayed down`;
}

/** A shove limit in words, as the report says it. */
export function limitText(limit: number | null, policy: PolicySummary): string {
  const last = policy.shoves[policy.shoves.length - 1]?.force;
  const first = policy.shoves[0]?.force;
  if (limit === null) return `none (even ${first ?? "?"} N)`;
  if (limit === last) return `all tested (to ${limit} N)`;
  return `up to ${limit} N`;
}

export function totals(policy: PolicySummary): { down: number; falls: number; total: number } {
  let down = 0;
  let falls = 0;
  let total = 0;
  for (const row of policy.shoves) {
    down += row.stayedDown;
    falls += row.gotUp + row.stayedDown;
    total += row.total;
  }
  return { down, falls, total };
}

/** The middle one of runs sorted by shove strength: a story, not the weakest or the harshest. */
function middleShove(runs: RunCard[]): RunCard | undefined {
  const sorted = [...runs].sort((a, b) => a.pushN - b.pushN);
  return sorted[Math.floor((sorted.length - 1) / 2)];
}

/**
 * The run to open first. With more than one policy, a shove the policies disagree on, on the
 * policy that fell, so "another policy" shows the one that did better: the robot's story is the
 * comparison (the 29-joint G1 opened on a 550 N shove both policies fell at, beside 400 N shoves
 * where one fell and the other walked on). Otherwise a mid-strength shove the robot got up from,
 * else a fall.
 */
export function featuredRun(runs: RunCard[]): RunCard | undefined {
  const shoves = runs.filter((r) => r.kind === "shove");
  const byId = new Map(runs.map((r) => [r.id, r]));
  const disputed = shoves.filter((r) => {
    if (r.outcome === "walked") return false;
    const others = r.pairs ?? (r.pair ? [r.pair] : []);
    return others.some((id) => {
      const other = byId.get(id)?.outcome;
      return other !== undefined && other !== r.outcome;
    });
  });
  return (
    middleShove(disputed) ??
    middleShove(shoves.filter((r) => r.outcome === "fell_and_got_up")) ??
    middleShove(shoves.filter((r) => r.outcome === "fell")) ??
    runs.find((r) => r.kind === "baseline") ??
    runs[0]
  );
}

/**
 * When two lean-angle series (one value per frame, the same length) first differ by more than
 * `gapDeg` after `fromS` seconds: the first observable difference between two runs of one shove.
 * Null when they never do, or are not comparable.
 */
export function firstDifference(
  a: number[],
  b: number[],
  duration: number,
  fromS: number,
  gapDeg = 8,
): number | null {
  const n = Math.min(a.length, b.length);
  if (n < 2 || duration <= 0) return null;
  for (let i = 0; i < n; i++) {
    const t = (duration * i) / (n - 1);
    if (t >= fromS && Math.abs((a[i] ?? 0) - (b[i] ?? 0)) > gapDeg) return t;
  }
  return null;
}

export const KIND_LABEL: Record<string, string> = {
  baseline: "Walks",
  shove: "Shoves",
  terrain: "Uneven ground",
  damage: "Weak motors and late commands",
  grip: "Slippery floors",
  battery: "Weak batteries",
  payload: "Carried loads",
  command: "Following commands",
  whatif: "What if",
  other: "Other runs",
};

export function groupRuns(runs: RunCard[]): { kind: string; label: string; runs: RunCard[] }[] {
  const groups: { kind: string; label: string; runs: RunCard[] }[] = [];
  for (const run of runs) {
    let group = groups.find((g) => g.kind === run.kind);
    if (!group) {
      group = { kind: run.kind, label: KIND_LABEL[run.kind] ?? run.kind, runs: [] };
      groups.push(group);
    }
    group.runs.push(run);
  }
  return groups;
}

/** The run a case link names (`#/robots/g1/case/standard/400`): that policy's shove of that
 * strength, preferring the one its twin ended differently (the case worth watching). */
export function runForShove(runs: RunCard[], shove: { policy: string; newtons: number }): RunCard | null {
  const byId = new Map(runs.map((r) => [r.id, r]));
  const matches = runs.filter(
    (r) => r.policy === shove.policy && r.kind === "shove" && Math.abs(r.pushN - shove.newtons) < 0.01,
  );
  const disputed = matches.find((r) => {
    const twin = r.pair ? byId.get(r.pair) : undefined;
    return !!twin && twin.outcome !== r.outcome;
  });
  return disputed ?? matches[0] ?? null;
}

/** What happened in a few plain words: "Foot slid, stayed down", or the outcome alone. */
export function outcomeLabel(run: { outcomeText: string; causeWords?: string | null }): string {
  if (!run.causeWords) return run.outcomeText;
  return `${run.causeWords}, ${run.outcomeText.charAt(0).toLowerCase()}${run.outcomeText.slice(1)}`;
}

/** How bad an outcome is: 0 stayed up, 1 fell but got up, 2 stayed down. */
export function severity(outcome: Outcome): number {
  return outcome === "walked" ? 0 : outcome === "fell_and_got_up" ? 1 : 2;
}

/** How a run ended, in the past tense: "stayed on its feet", "fell and was back up in 1.2 s". */
export function did(run: RunCard): string {
  if (run.outcome === "walked") return "stayed on its feet";
  if (run.outcome === "fell_and_got_up") return `fell and was ${run.outcomeText.toLowerCase()}`;
  return "fell and stayed down";
}

/** What changing one thing did to a run, in two sentences. */
export function whatIfSentence(original: RunCard, changed: RunCard): string {
  const change = changed.whatIfShort ?? "changed";
  const lead = `${change.charAt(0).toUpperCase()}${change.slice(1)}`;
  if (severity(original.outcome) === severity(changed.outcome)) {
    return `It ended the same way either way: it ${did(changed)}. (${lead}.)`;
  }
  return `In the original it ${did(original)}. ${lead}, it ${did(changed)}.`;
}

/**
 * The name that tells a run apart from the one beside it: the policy when the two differ, else
 * (a "what if" pair, same policy) which run is the original and what the other one changed.
 */
export function pairName(run: RunCard, other: RunCard | null): string {
  if (!other || run.policy !== other.policy) return run.policyTitle;
  // Its title names what it became ("100 N shove, gentler than the 150 N original"); the short
  // change alone ("gentler than the 150 N original") left the new shove unsaid.
  if (run.whatIf) return `What if: ${run.title || run.whatIfShort || run.whatIf}`;
  return `Original: ${run.title}`;
}

/** What two policies did on the same shove, in one sentence. `a` is the one being looked at. */
export function compareSentence(a: RunCard, b: RunCard): string {
  const left = severity(a.outcome);
  const right = severity(b.outcome);
  const name = (run: RunCard) => `The ${run.policyTitle.charAt(0).toLowerCase()}${run.policyTitle.slice(1)}`;
  if (left === right) return `Both policies ended the same way: ${did(a)}.`;
  const better = right < left ? b : a;
  const worse = right < left ? a : b;
  return `${name(better)} ${did(better)}; ${name(worse).toLowerCase()} ${did(worse)}.`;
}

export type Filter = "all" | "down" | "got-up" | "up";

/** Whether a run belongs under the history filter (by how it ended). */
export function matchesFilter(run: RunCard, filter: Filter): boolean {
  switch (filter) {
    case "down":
      return run.outcome === "fell";
    case "got-up":
      return run.outcome === "fell_and_got_up";
    case "up":
      return run.outcome === "walked";
    default:
      return true;
  }
}

/** A time worth saying out loud: "under a minute", "about a minute", "about 2 minutes". */
export function roughDuration(seconds: number): string {
  if (seconds <= 0) return "a minute or two";
  if (seconds < 50) return "under a minute";
  if (seconds < 100) return "about a minute";
  return `about ${Math.round(seconds / 60)} minutes`;
}

/** A strength as people say it: "0.6 m/s (about 6 N for 0.2 s)". */
export function shoveStrength(speed: number, newtons: number): string {
  const force = newtons >= 100 ? Math.round(newtons) : Math.round(newtons * 10) / 10;
  return `${speed} m/s (about ${force} N for 0.2 s)`;
}

/** What a shove test found, in one sentence. */
export function shoveSentence(result: ShoveResult): string {
  if (result.baselineFell) return "It falls over by itself, so there is nothing to shove yet.";
  const first = result.levels[0];
  if (result.survivesUpTo === null || result.survivesUpToN === null) {
    return first
      ? `It falls over from even the gentlest shove, ${shoveStrength(first.speed, first.newtons)}.`
      : "It falls over from even the gentlest shove.";
  }
  const strongest = result.levels[result.levels.length - 1];
  const all = strongest !== undefined && strongest.speed === result.survivesUpTo;
  const said = shoveStrength(result.survivesUpTo, result.survivesUpToN);
  return all
    ? `It stays up through every shove tried, up to ${said}.`
    : `It stays up through shoves up to ${said}.`;
}

/** A number with at most two decimals and no trailing zeros: 0.32, 0.5, 60. */
export function plainNumber(value: number): string {
  return String(Math.round(value * 100) / 100);
}

/** "Body width: 0.32 → 0.54". */
export function changeLine(change: DesignChange): string {
  return `${change.label}: ${plainNumber(change.from)} → ${plainNumber(change.to)}`;
}

/** How far a shove limit moved, for a before/after line: "2 m/s → 5 m/s", "falls → 0.4 m/s". */
export function limitLine(before: ShoveResult, after: ShoveResult): string {
  const say = (r: ShoveResult) =>
    r.baselineFell ? "falls alone" : r.survivesUpTo === null ? "falls at once" : `${r.survivesUpTo} m/s`;
  return `${say(before)} → ${say(after)}`;
}

/** The robot to open first on a clean machine: the one whose first check-up finishes soonest. */
export function quickestStart<T extends { firstRunSeconds: number }>(robots: T[]): T | undefined {
  const timed = robots.filter((r) => r.firstRunSeconds > 0).sort((a, b) => a.firstRunSeconds - b.firstRunSeconds);
  return timed[0] ?? robots[0];
}
