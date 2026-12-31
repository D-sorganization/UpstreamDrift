import type { Point } from './traceSamples';

type Knot = { ms: number; height: number; sum: number };
type Profile = { times: number[]; knots: Knot[]; total: number; maxStep: number };
type Withheld = { error: string };

/** Integrate the recorded linear segments, clipped to the selected interval. */
function accumulate(line: Point[], width: number): Omit<Profile, 'times'> | Withheld {
  if (!line.every(({ ms }, i) => Number.isFinite(ms) && (!i || ms > line[i - 1].ms))) {
    return { error: 'Invalid sample clock' };
  }
  const end = line.findIndex((p) => p.ms === 0);
  if (end < 0) return { error: 'No sample at the event' };
  let first = end;
  // Compare in milliseconds with a small allowance for origin subtraction.
  const eps = Math.min(1e-8, width * 1e-8);
  while (first > 0 && line[first].ms > -width + eps) first--;
  if (line[first].ms > -width + eps) return { error: 'Incomplete window' };

  let peak = 0;
  for (let i = first; i <= end; i++) {
    const v = line[i].value;
    if (v === null || !Number.isFinite(v)) return { error: 'Gap in the window' };
    if (v < 0) return { error: 'Negative reading' };
    peak = Math.max(peak, v);
  }
  if (!peak) return { error: 'Zero area' };

  // Scale before summing. Only fractions of the total matter.
  const height = (i: number) => line[i].value! / peak;
  let initial = height(first);
  if (line[first].ms < -width - eps) {
    const share = (line[first + 1].ms + width) / (line[first + 1].ms - line[first].ms);
    initial = share * initial + (1 - share) * height(first + 1);
  }
  const knots: Knot[] = [{ ms: -width, height: initial, sum: 0 }];
  let total = 0;
  let maxStep = 0;
  for (let i = first + 1; i <= end; i++) {
    const left = knots[knots.length - 1];
    const ms = line[i].ms;
    maxStep = Math.max(maxStep, ms - line[i - 1].ms);
    const h = height(i);
    total += (ms - left.ms) * ((left.height + h) / 2);
    knots.push({ ms, height: h, sum: total });
  }
  return total > 0 && Number.isFinite(total) ? { knots, total, maxStep } : { error: 'Zero area' };
}

/**
 * Invert a trapezoid at the first crossing, including flat plateaus.
 * Rationalising the quadratic avoids cancellation on nearly flat segments.
 */
function crossing(knots: Knot[], target: number): number {
  const i = knots.findIndex((k) => k.sum >= target);
  if (i <= 0) return knots[0].ms;
  const a = knots[i - 1];
  const b = knots[i];
  if (b.sum === target) return b.ms;
  const f = (target - a.sum) / (b.sum - a.sum);
  const scale = Math.max(a.height, b.height);
  const u = a.height / scale;
  const v = b.height / scale;
  const fraction = (f * (u + v)) / (u + Math.sqrt((1 - f) * u * u + f * v * v));
  return a.ms + fraction * (b.ms - a.ms);
}

export function areaTiming(line: Point[], width: number): Profile | Withheld {
  if (!Number.isFinite(width) || width <= 0) throw new RangeError('Select a positive window');
  const data = accumulate(line, width);
  if ('error' in data) return data;
  const times = [0.25, 0.5, 0.75].map((q) => crossing(data.knots, q * data.total));
  return { ...data, times };
}
