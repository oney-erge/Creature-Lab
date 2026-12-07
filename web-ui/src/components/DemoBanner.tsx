import { api } from "../api";
import type { Featured } from "../types";

/**
 * The exported demo's first screen: one sentence about what the two recorded runs show, the numbers
 * behind it, and a still of each run. The sentence and the stills are the whole story for someone
 * on a phone or a browser without WebGL; "Play the crash test" starts the side-by-side replay.
 */
export function DemoBanner({
  featured,
  onPlay,
  onEvidence,
}: {
  featured: Featured;
  onPlay: () => void;
  onEvidence: () => void;
}) {
  return (
    <section className="demo-banner" data-testid="demo-banner" aria-label="What this recording shows">
      <p className="eyebrow">Recorded crash test · {featured.robotTitle}</p>
      <h1 className="demo-headline">{featured.headline}</h1>
      <div className="demo-stills">
        {[
          { id: featured.run, policy: featured.fellPolicy, word: "falls" },
          { id: featured.pair, policy: featured.walkedPolicy, word: "keeps walking" },
        ].map((item) => (
          <figure key={item.id}>
            <img
              src={api.runThumbnail(item.id)}
              alt={`${item.policy} under the ${featured.force} N shove, a still from the recording`}
              loading="lazy"
              width={160}
              height={90}
            />
            <figcaption className="small">
              {item.policy} <strong>{item.word}</strong>
            </figcaption>
          </figure>
        ))}
      </div>
      <ul className="demo-evidence small">
        {featured.evidence.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <div className="demo-actions">
        <button type="button" className="primary" onClick={onPlay}>
          ▶ Play the crash test
        </button>
        <button type="button" className="ghost" onClick={onEvidence}>
          Open the measurements
        </button>
      </div>
      <p className="muted small">
        Recorded in simulation (MuJoCo), not on hardware. To crash-test your own policy,{" "}
        <a
          href="https://github.com/oney-erge/Creature-Lab/blob/main/docs/WALKTHROUGH.md"
          target="_blank"
          rel="noopener noreferrer"
        >
          follow the walkthrough
        </a>
        : a sample test in fifteen seconds, then your robot.
      </p>
    </section>
  );
}
