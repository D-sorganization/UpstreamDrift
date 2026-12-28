import { useEffect, useState } from "react";
import type { KinematicsDocument } from "./kinematicsDocument";
import { DIRECTIONS, replayPosition, type Origin, type Direction } from "./playback";

function initial(data: KinematicsDocument) {
  return {
    data, start: 0, end: data.frames.length - 1,
    position: 0, playFrom: undefined as Origin | undefined,
    direction: DIRECTIONS[0] as Direction, returning: false,
    speed: 1, smooth: false, arcs: false, repeat: false,
  };
}

/** One clock for the recorded frame, slider and optional sub-frame display. */
export function useFrameReview(data: KinematicsDocument, reduced: boolean) {
  const [stored, setState] = useState(() => initial(data));
  const state = stored.data === data ? stored : initial(data);
  const { start, end, speed, repeat, smooth, playFrom, position, direction, returning } = state;
  const frame = Math.floor(position);
  const last = data.frames.length - 1;
  const playing = playFrom !== undefined && !reduced;
  if (stored !== state) setState(state);
  else if (reduced && playFrom !== undefined)
    setState({ ...state, position: frame, playFrom: undefined });

  useEffect(() => {
    if (!playing) return;
    const epoch = performance.now();
    const rate = data.frame_rate_hz * speed / 1000;
    let request = requestAnimationFrame(function tick() {
      const elapsed = (performance.now() - epoch) * rate;
      const next = replayPosition({ start, end, repeat }, playFrom, elapsed, direction, smooth);
      setState((old) => {
        if (old.data !== data || old.playFrom !== playFrom) return old;
        if (!next.done && old.position === next.position && old.returning === next.returning) return old;
        return { ...old, position: next.position, returning: next.returning,
          playFrom: next.done ? undefined : playFrom };
      });
      if (!next.done) request = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(request);
  }, [data, playing, playFrom, speed, smooth, repeat, start, end, direction]);

  // Editing a range or scrubbing always lands on a recorded pose.
  const seek = (position: number, bounds = { start, end }) =>
    setState({ ...state, ...bounds, position, returning: false, playFrom: undefined });
  // A saved checkpoint may lie outside the current review interval.
  function setView(next: { data: KinematicsDocument; frame: number }) {
    const index = next.frame;
    if (next.data !== data || !Number.isInteger(index) || index < 0 || index > last) return;
    seek(index, { start: Math.min(start, index), end: Math.max(end, index) });
  }
  const adjust = (change: Partial<Pick<typeof state, "direction" | "speed" | "smooth" | "repeat" | "arcs">>) => {
    const back = change.direction === undefined && returning;
    const origin = { from: frame, returning: back };
    setState({ ...state, ...change, position: frame, returning: back, playFrom: playing ? origin : undefined });
  };
  const step = (by: -1 | 1) => {
    const next = frame + by;
    seek(next > end ? start : next < start ? end : next);
  };
  function press() {
    if (reduced) return step(1);
    if (playing) return setState({ ...state, position: frame, playFrom: undefined });
    let from = frame;
    if (direction === "Forward" && frame === end) from = start;
    if (direction === "Reverse" && frame === start) from = end;
    const origin = { from, returning: returning && from !== start };
    setState({ ...state, position: from, returning: origin.returning, playFrom: origin });
  }

  const linked = data.joints.some(({ parent }) => parent !== null);
  return { start, end, last, direction, speed, repeat, smooth, arcs: state.arcs, linked, frame, position, playing,
    press, step, seek, setView, adjust };
}
