import { compatible, type Clip } from '../traceSamples';

export const INTERVALS = [4, 10, 20];
export type Observation = { index: number; ms: number; actual: number; value: number | null };
export type Comparison = {
  percent: number;
  a: Observation | null;
  b: Observation | null;
  delta: number | null;
};

// Suppress floating-point noise from subtracting event times in seconds.
const EPSILON_PP = 1e-9;

function observations(
  clip: Clip, from: string, to: string, channel: string, steps: number, limit: number,
) {
  const start = clip.events.get(from)!;
  const end = clip.events.get(to)!;
  if (end <= start) throw new RangeError('Choose events in forward order in both recordings.');
  const zero = clip.times[start];
  const elapsed = (index: number) => (clip.times[index] - zero) * 1000;
  const duration = elapsed(end);
  const { values } = clip.channels.get(channel)!;
  const at: (Observation | null)[] = Array(steps + 1).fill(null);
  // Visit once, in capture order. A sample on a boundary goes to the earlier
  // checkpoint. Within one bin, exact ties keep the earlier measurement.
  for (let index = start; index <= end; index++) {
    const ms = elapsed(index);
    const actual = (ms / duration) * 100;
    const bin = Math.ceil((actual - EPSILON_PP) * steps / 100 - 0.5);
    const target = bin * 100 / steps;
    const error = Math.abs(actual - target);
    if (error > limit + EPSILON_PP) continue;
    const prior = at[bin];
    if (prior && index !== end && error + EPSILON_PP >= Math.abs(prior.actual - target)) continue;
    at[bin] = { index, ms, actual, value: values[index] };
  }
  return { at, duration };
}

/** At most one measured value per clip per checkpoint, each source index used at most once. */
export function checkpoints(
  a: Clip, b: Clip, from: string, to: string, channel: string, steps: number, limit: number,
) {
  if (!INTERVALS.includes(steps) || !Number.isFinite(limit) || limit < 0 || limit > 2.5)
    throw new RangeError('Choose 4, 10 or 20 intervals and a tolerance from 0 to 2.5 percentage points');
  const shared = compatible(a, b);
  if (!shared.events.includes(from) || !shared.events.includes(to) || !shared.channels.includes(channel))
    throw new RangeError('Choose two shared events and a compatible scalar channel');
  const [left, right] = [a, b].map(clip => observations(clip, from, to, channel, steps, limit));
  const rows: Comparison[] = left.at.map((a, i) => {
    const b = right.at[i];
    const delta = a?.value == null || b?.value == null ? null : b.value - a.value;
    return { percent: i * 100 / steps, a, b, delta: Number.isFinite(delta) ? delta : null };
  });
  return { rows, durations: [left.duration, right.duration] };
}
