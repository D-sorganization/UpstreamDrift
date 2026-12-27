import { useEffect, useState } from "react";
import type { KinematicsDocument } from "./kinematicsDocument";
import { framePosition } from "./playback";

function initial(data: KinematicsDocument) {
  return {
    data, start: 0, end: data.frames.length - 1,
    position: 0, playFrom: undefined as number | undefined,
    speed: 1, smooth: false, arcs: false, repeat: false,
  };
}

/** One clock for the recorded frame, slider and optional sub-frame display. */
export function useFrameReview(data: KinematicsDocument, reduced: boolean) {
  const [stored, setState] = useState(() => initial(data));
  // A caller may sample the new document before React retries this render.
  const state = stored.data === data ? stored : initial(data);
  const { start, end, speed, repeat, smooth, playFrom, position } = state;
  const frame = Math.floor(position);
  const last = data.frames.length - 1;
  const playing = playFrom !== undefined && !reduced;
  if (state !== stored) setState(state);
  else if (reduced && playFrom !== undefined)
    setState({ ...state, position: frame, playFrom: undefined });

  useEffect(() => {
    if (!playing) return;
    const epoch = performance.now();
    const rate = data.frame_rate_hz * speed / 1000;
    let request = requestAnimationFrame(function tick() {
      const elapsed = (performance.now() - epoch) * rate;
      const next = framePosition({ start, end, repeat }, playFrom, elapsed);
      const sample = smooth ? next : Math.floor(next);
      const done = !repeat && sample === end;
      setState((old) => {
        if (old.data !== data || old.playFrom !== playFrom) return old;
        if (!done && old.position === sample) return old;
        return { ...old, position: sample, playFrom: done ? undefined : playFrom };
      });
      if (!done) request = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(request);
  }, [data, playing, playFrom, speed, smooth, repeat, start, end]);

  // Editing a range or scrubbing always lands on a recorded pose.
  const seek = (position: number, bounds = { start, end }) =>
    setState({ ...state, ...bounds, position, playFrom: undefined });
  // A saved checkpoint may lie outside the current review interval.
  function setView(next: { data: KinematicsDocument; frame: number }) {
    const index = next.frame;
    if (next.data !== data || !Number.isInteger(index) || index < 0 || index > last) return;
    seek(index, { start: Math.min(start, index), end: Math.max(end, index) });
  }
  const adjust = (change: Partial<Pick<typeof state, "speed" | "smooth" | "repeat" | "arcs">>) =>
    setState({ ...state, ...change, position: frame, playFrom: playing ? frame : undefined });
  const step = (by: -1 | 1) => {
    const next = frame + by;
    seek(next > end ? start : next < start ? end : next);
  };
  function press() {
    if (reduced) return step(1);
    if (playing) return seek(frame);
    const from = frame === end ? start : frame;
    setState({ ...state, position: from, playFrom: from });
  }

  const linked = data.joints.some(({ parent }) => parent !== null);
  return { start, end, last, speed, repeat, smooth, arcs: state.arcs, linked, frame, position, playing,
    press, step, seek, setView, adjust };
}
