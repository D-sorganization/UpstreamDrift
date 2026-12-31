import type { KinematicsDocument, Point } from "../kinematicsDocument";

export const MAX_STEPS = 512;
export const COLORS = ["#5ce7cf", "#ffb652"];

export interface Ribbon {
  a: number;
  b: number;
  fill: boolean;
  grid: boolean;
  every?: number;
  range: ReturnType<typeof sweepRange>;
}
export interface Sweep extends Omit<Ribbon, "fill" | "grid"> {
  data: KinematicsDocument;
  place: (point: Point) => Point;
}

/** Contiguous earlier samples only. Never wrap over the loop seam or skip frames. */
export function sweepRange(rate: number, start: number, last: number, ms: number) {
  if (![rate, ms].every((v) => Number.isFinite(v) && v > 0))
    throw new RangeError("Expected a positive sample rate and history.");
  if (![start, last].every(Number.isSafeInteger) || start < 0 || last < start)
    throw new RangeError("Invalid recorded frame range.");
  const available = Math.min(last - start, Math.floor((rate * ms) / 1000));
  return { first: last - Math.min(MAX_STEPS, available), last, limited: available > MAX_STEPS };
}
