/** Maximum time-weighted means of continuous, piecewise linear scalar traces. */
import type { Point } from './traceSamples';

export const durations = [0, 10, 25, 50, 100, 200] as const;
export type Duration = (typeof durations)[number];
export interface Peak {
  start: number;
  value: number;
  tied: boolean;
  edge: boolean;
}
export type Profile = Record<Duration, Peak | null>;
type Measured = { ms: number; value: number };
const epsilonMs = 1e-8;

function maximum() {
  let best: Peak | null = null;
  function consider(start: number, value: number, edge: boolean) {
    if (!Number.isFinite(value)) throw new RangeError('Unsupported numeric range.');
    const tolerance = best ? Math.max(Math.abs(best.value), Math.abs(value)) * 1e-11 : 0;
    if (!best || value > best.value + tolerance) {
      best = { start, value, tied: false, edge };
    } else if (Math.abs(value - best.value) <= tolerance && start > best.start + epsilonMs) {
      best.tied = true;
    }
  }
  return { consider, read: (): Peak | null => best };
}

function at(a: Measured, b: Measured, ms: number) {
  const fraction = Math.max(0, Math.min(1, (ms - a.ms) / (b.ms - a.ms)));
  return a.value * (1 - fraction) + b.value * fraction;
}

/**
 * Sweep both ends of a fixed-length interval. The derivative of its area
 * is f(start + width) - f(start). Between successive knots of either end
 * the derivative is linear, so only boundaries and a falling zero can win.
 */
function scan(run: Measured[], width: number, record: (ms: number, value: number) => void) {
  if (run.length < 3) return;
  const last = run.length - 1;
  let start = run[0].ms;
  const limit = run[last].ms - width;
  if (limit < start - epsilonMs) return;

  let area = 0;
  let left = 0;
  let right = 0;
  while (right < last && run[right].ms < start + width) {
    const a = run[right];
    const b = run[right + 1];
    const end = Math.min(b.ms, start + width);
    area += ((a.value + at(a, b, end)) / 2) * (end - a.ms);
    if (end < b.ms) break;
    right++;
  }
  record(start, area / width);

  let correction = 0;
  while (start < limit - epsilonMs && right < last && left < last) {
    const a = run[left];
    const b = run[left + 1];
    const c = run[right];
    const d = run[right + 1];
    const next = Math.min(b.ms, d.ms - width);
    const dt = next - start;
    if (dt > 0) {
      const slope = at(c, d, start + width) - at(a, b, start);
      const finalSlope = at(c, d, next + width) - at(a, b, next);
      if (slope > 0 && finalSlope < 0) {
        const root = dt * (slope / (slope - finalSlope));
        record(start + root, (area + (slope * root) / 2) / width);
      }
      // Compensate the rolling sum on long runs.
      const change = ((slope + finalSlope) * dt) / 2 - correction;
      const updated = area + change;
      correction = updated - area - change;
      area = updated;
      start = next;
      record(start, area / width);
    }
    if (b.ms <= next) left++;
    if (d.ms - width <= next) right++;
  }
}

function sustained(line: Point[], width: number, bridge: number) {
  const best = maximum();
  const limit = Math.min(bridge, width / 2);
  let run: Measured[] = [];
  function record(ms: number, value: number) {
    const edge = ms <= run[0].ms + epsilonMs || ms + width >= run[run.length - 1].ms - epsilonMs;
    best.consider(ms, value, edge);
  }
  for (const { ms, value } of line) {
    if (value === null || (run.length && ms - run[run.length - 1].ms > limit + epsilonMs)) {
      scan(run, width, record);
      run = [];
    }
    if (value !== null) run.push({ ms, value });
  }
  scan(run, width, record);
  return best.read();
}

/** Width zero is the original sample maximum. No extrapolation at the display edges. */
export function durationProfile(line: Point[], span: number, bridge: number): Profile {
  if (!(span > 0) || !Number.isFinite(bridge) || bridge <= 0) {
    throw new RangeError('Use a positive window and finite positive gap limit.');
  }
  const best = maximum();
  const visible = line.filter(({ ms, value }, i) => {
    if (
      !Number.isFinite(ms) ||
      (i > 0 && ms <= line[i - 1].ms) ||
      (value !== null && !Number.isFinite(value))
    )
      throw new RangeError('Use increasing timestamps and finite measurements or gaps.');
    return Math.abs(ms) <= span + epsilonMs;
  });
  visible.forEach(({ ms, value }, i) => {
    if (value === null) return;
    const boundary = (neighbor: Point | undefined) =>
      !neighbor || neighbor.value === null || Math.abs(ms - neighbor.ms) > bridge + epsilonMs;
    best.consider(ms, value, boundary(visible[i - 1]) || boundary(visible[i + 1]));
  });
  const result: Profile = { 0: best.read(), 10: null, 25: null, 50: null, 100: null, 200: null };
  for (const width of durations) {
    if (width) result[width] = sustained(visible, width, bridge);
  }
  return result;
}
