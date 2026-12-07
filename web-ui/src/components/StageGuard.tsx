import { Component, type ReactNode } from "react";

/** True when this browser can make a WebGL context, which the 3D view needs. */
export function webglAvailable(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return !!(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

const NOTE =
  "This browser cannot draw the 3D view (WebGL is off or unavailable). The recording is still " +
  "here in words and numbers: the sentence and stills above, the measurements beside this, and " +
  "the timeline below.";

function NoDrawing() {
  return (
    <div className="no-drawing" role="status" data-testid="no-webgl">
      {NOTE}
    </div>
  );
}

/** Keeps a failure to draw from taking the whole page down: the rest of the page stays readable. */
class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? <NoDrawing /> : this.props.children;
  }
}

/** Wraps a 3D view: a note instead of the view when WebGL is missing or the drawing fails. */
export function StageGuard({ children }: { children: ReactNode }) {
  if (!webglAvailable()) return <NoDrawing />;
  return <Boundary>{children}</Boundary>;
}
