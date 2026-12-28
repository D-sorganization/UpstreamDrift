import type { Point } from "./kinematicsDocument";

type Interval = { start: number; end: number; repeat: boolean };

/**
 * Clock position in recorded frames, within the inclusive review interval.
 * Hold the last sample for one tick on repeat, never blend across the cut.
 */
export function framePosition(
  { start, end, repeat }: Interval,
  from: number,
  elapsedFrames: number,
): number {
  return replayPosition(
    { start, end, repeat }, { from, returning: false }, elapsedFrames, "Forward", true,
  ).position;
}

export const DIRECTIONS = ["Forward", "Reverse", "Out and Back"] as const;
export type Direction = (typeof DIRECTIONS)[number];
export type Origin = { from: number; returning: boolean };

/** Advance in travel order. Quantize elapsed samples before reflecting the clock. */
export function replayPosition(
  { start, end, repeat }: Interval,
  { from, returning }: Origin,
  elapsedFrames: number,
  direction: Direction,
  smooth: boolean,
) {
  if (
    ![start, end, from].every(Number.isSafeInteger) ||
    start < 0 || from < start || from > end ||
    !Number.isFinite(elapsedFrames) || elapsedFrames < 0
  ) throw new RangeError("Expected a valid frame interval and non-negative elapsed frames");
  const span = end - start;
  if (!span) return { position: start, done: true, returning: false };
  const elapsed = smooth ? elapsedFrames : Math.floor(elapsedFrames);
  if (direction === "Out and Back") {
    const period = 2 * span;
    const distance = from - start;
    // A control change can snap the final return interval to the start.
    const phase = (returning ? period - distance : distance) + elapsed;
    const tick = repeat ? phase % period : Math.min(phase, period);
    return {
      position: start + (tick > span ? period - tick : tick),
      done: !repeat && tick === period,
      returning: tick >= span && tick < period,
    };
  }
  const reverse = direction === "Reverse";
  const offset = (reverse ? end - from : from - start) + elapsed;
  const tick = Math.min(span, repeat ? offset % (span + 1) : offset);
  return {
    position: reverse ? end - tick : start + tick,
    done: !repeat && tick === span,
    returning: false,
  };
}

/**
 * Linear display positions from a validated clip. Integer positions return
 * the original frame. Estimates have no role in measurement or export.
 */
export function scenePoints(frames: Point[][], position: number): Point[] {
  if (!Number.isFinite(position) || position < 0 || position > frames.length - 1)
    throw new RangeError("Position must be inside the recorded clip");
  const index = Math.floor(position);
  const weight = position - index;
  if (!weight) return frames[index];
  return frames[index].map((point, joint) => {
    const next = frames[index + 1][joint];
    return point.map((value, axis) =>
      value * (1 - weight) + next[axis] * weight,
    ) as Point;
  });
}
