import type { Point } from '../traceSamples';

export interface Edge {
  inside: number;
  outside: number | null;
  stop: 'below' | 'window' | 'interval' | 'missing' | 'end';
}

export interface Band {
  percent: number;
  cutoff: number;
  count: number;
  duration: number | null;
  before: Edge;
  after: Edge;
}

// Subtracting the event time in seconds can move an inclusive boundary by a few ulps.
const exceeds = (ms: number, limit: number) => ms - limit > 1e-9;

function validate(line: Point[], windowMs: number, interval: number) {
  if (!(windowMs > 0) || !Number.isFinite(interval) || interval <= 0)
    throw new RangeError('Choose a positive window and finite maximum interval.');
  const anchor = line.findIndex((p) => p.ms === 0);
  const reading = line[anchor]?.value;
  if (reading == null || !Number.isFinite(reading) || reading <= 0)
    throw new RangeError('Choose a positive event reading.');
  for (const [i, { ms, value }] of line.entries()) {
    if (!Number.isFinite(ms) || (i > 0 && line[i - 1].ms >= ms))
      throw new RangeError('Use increasing sample times.');
    if (
      !exceeds(Math.abs(ms), windowMs) &&
      value !== null &&
      (!Number.isFinite(value) || value < 0)
    )
      throw new RangeError('Choose a nonnegative signal in this window.');
  }
  if (!Number.isFinite(line[line.length - 1].ms - line[0].ms))
    throw new RangeError('Use a shorter recording.');
  return { anchor, reading };
}

/** Consecutive observed samples around zero. Only a measured lower neighbor brackets a crossing. */
export function measureBands(line: Point[], windowMs: number, interval: number): Band[] {
  const { anchor, reading } = validate(line, windowMs, interval);

  function walk(step: -1 | 1, cutoff: number) {
    let i = anchor;
    function edge(stop: Edge['stop'], outside: number | null = null) {
      return { steps: Math.abs(i - anchor), edge: { inside: line[i].ms, outside, stop } };
    }
    while (line[i + step]) {
      const { ms, value } = line[i + step];
      if (exceeds(Math.abs(ms), windowMs)) return edge('window');
      if (exceeds(Math.abs(ms - line[i].ms), interval)) return edge('interval');
      if (value === null) return edge('missing');
      // Allow only rounding noise in the product used to form the cutoff.
      if (cutoff - value > 2 * Number.EPSILON * cutoff) return edge('below', ms);
      i += step;
    }
    return edge('end');
  }

  return [50, 75, 90, 95].map((percent) => {
    const cutoff = reading * (percent / 100);
    if (cutoff === 0) throw new RangeError('Event reading is too small to resolve.');
    const left = walk(-1, cutoff);
    const right = walk(1, cutoff);
    const count = 1 + left.steps + right.steps;
    const before = left.edge;
    const after = right.edge;
    return {
      percent,
      cutoff,
      before,
      after,
      count,
      duration: count === 1 ? null : after.inside - before.inside,
    };
  });
}
