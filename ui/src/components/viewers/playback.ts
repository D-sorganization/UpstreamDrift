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
  if (
    ![start, end, from].every(Number.isSafeInteger) ||
    start < 0 || from < start || from > end ||
    !Number.isFinite(elapsedFrames) || elapsedFrames < 0
  ) throw new RangeError("Expected a valid frame interval and non-negative elapsed frames");
  const offset = from - start + elapsedFrames;
  const progress = repeat ? offset % (end - start + 1) : offset;
  return Math.min(end, start + progress);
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
