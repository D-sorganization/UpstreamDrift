import type { Clip } from '../traceSamples';
import { HALF_TURN, quartiles, read, reading } from '../referenceGroup/distribution';

export type Pair = {
  first: number;
  last: number;
  start: number;
  end: number;
  change: number;
  duration: number;
  reason: '';
};
type Outcome = Pair | { reason: string; change: null };

export function signed(n: number, unit: string) {
  return (n < 0 ? '−' : n > 0 ? '+' : '') + reading(Math.abs(n), unit);
}

/** Both nominal and shifted pairs share the same arithmetic and angle guards. */
export function endpointDifference(start: number, end: number, unit: string) {
  const change = end - start;
  if (!Number.isFinite(change)) return { change: null, reason: 'Unsupported range' };
  if (Math.abs(change) > (HALF_TURN.get(unit) ?? Infinity))
    return { change: null, reason: 'Over half turn' };
  return { change, reason: '' };
}

/** Each difference has two measured endpoints on one increasing clock. */
export function pairedChanges(
  example: Clip,
  trials: Clip[],
  channel: string,
  from: string,
  to: string,
) {
  const unit = example.channels.get(channel)?.unit;
  const begin = example.events.get(from);
  const finish = example.events.get(to);
  if (!unit || begin === undefined || finish === undefined || begin >= finish)
    throw new RangeError('Choose a measurement and two ordered events from the reference');

  const pair = (clip: Clip): Outcome => {
    const first = clip.events.get(from);
    const last = clip.events.get(to);
    if (first === undefined || last === undefined) return { change: null, reason: 'Missing event' };
    if (first >= last) return { change: null, reason: 'Check event order' };
    const a = read(example, clip, from, channel);
    const b = read(example, clip, to, channel);
    if (a.value === null || b.value === null) {
      const reason = a.reason || b.reason;
      const gap = a.value === null ? 'Gap at start' : 'Gap at end';
      return { change: null, reason: reason === 'Gap' ? gap : reason };
    }
    const result = endpointDifference(a.value, b.value, unit);
    if (result.change === null) return result;
    return {
      first,
      last,
      start: a.value,
      end: b.value,
      change: result.change,
      duration: (clip.times[last] - clip.times[first]) * 1000,
      reason: '',
    };
  };
  const rows = trials.map(pair);
  const values = rows.flatMap(({ change }) => (change === null ? [] : [change]));
  return {
    example: pair(example),
    rows,
    count: values.length,
    summary: values.length >= 3 ? quartiles(values) : null,
  };
}

export type Study = ReturnType<typeof pairedChanges>;
