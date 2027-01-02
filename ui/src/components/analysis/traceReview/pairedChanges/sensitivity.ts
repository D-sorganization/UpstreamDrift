import type { Clip } from '../traceSamples';
import { endpointDifference, pairedChanges, type Study } from './paired';
import { displayValue, quartiles } from '../referenceGroup/distribution';

type Window = {
  low: number | null;
  high: number | null;
  nominal: number | null;
  valid: number;
  startMs: number[] | null;
  endMs: number[] | null;
  reason: string;
};

function clockLimit(times: number[]) {
  return 3 * quartiles(times.slice(1).map((t, i) => t - times[i])).median;
}

/** Stop at a capture interruption, even if more samples exist beyond it. */
function neighborhood(clip: Clip, anchor: number, radius: number, limit: number) {
  const times = clip.times;
  const indices = [anchor];
  const reasons = new Set<string>();
  for (const direction of [-1, 1]) {
    let previous = anchor;
    for (let step = 1; step <= radius; step++) {
      const i = anchor + step * direction;
      if (i < 0 || i >= times.length) {
        reasons.add('Clip edge');
        break;
      }
      if (Math.abs(times[i] - times[previous]) > limit + 1e-11) {
        reasons.add('Clock gap');
        break;
      }
      indices.push(i);
      previous = i;
    }
  }
  const offsets = indices.map((i) => (times[i] - times[anchor]) * 1000);
  return { indices, reasons, ms: [Math.min(...offsets), Math.max(...offsets)] };
}

function sweep(clip: Clip, pair: Study['example'], channel: string, radius: number): Window {
  if (pair.change === null)
    return {
      low: null,
      high: null,
      nominal: null,
      valid: 0,
      startMs: null,
      endMs: null,
      reason: pair.reason,
    };
  const limit = clockLimit(clip.times);
  const start = neighborhood(clip, pair.first, radius, limit);
  const end = neighborhood(clip, pair.last, radius, limit);
  const reasons = new Set([...start.reasons, ...end.reasons]);
  const { values, unit } = clip.channels.get(channel)!;
  const changes: number[] = [];
  for (const i of start.indices) {
    for (const j of end.indices) {
      if (i >= j) {
        reasons.add('Event order');
        continue;
      }
      const a = values[i],
        b = values[j];
      if (a === null || b === null) {
        reasons.add('Missing endpoint');
        continue;
      }
      const result = endpointDifference(a, b, unit);
      if (result.change === null) reasons.add(result.reason);
      else changes.push(result.change);
    }
  }
  // The nominal pair was validated before the sweep and is always present.
  return {
    nominal: pair.change,
    valid: changes.length,
    low: Math.min(...changes),
    high: Math.max(...changes),
    reason: [...reasons].join(', '),
    startMs: start.ms,
    endMs: end.ms,
  };
}

function classify(row: Window, example: Window, total: number) {
  if (
    row.valid !== total ||
    example.valid !== total ||
    row.low === null ||
    row.high === null ||
    example.low === null ||
    example.high === null
  )
    return 'Incomplete';
  if (displayValue(row.low) > displayValue(example.high)) return 'Above';
  if (displayValue(row.high) < displayValue(example.low)) return 'Below';
  return 'Overlap';
}

/** Classify only when both complete Cartesian products are observed. */
export function sensitivity(
  example: Clip,
  trials: Clip[],
  channel: string,
  from: string,
  to: string,
  radius: number,
) {
  if (!Number.isInteger(radius) || radius < 1 || radius > 3)
    throw new RangeError('Choose a shift of one to three samples');
  const total = (2 * radius + 1) ** 2;
  const study = pairedChanges(example, trials, channel, from, to);
  const reference = sweep(example, study.example, channel, radius);
  const rows = trials.map((clip, i) => {
    const row = sweep(clip, study.rows[i], channel, radius);
    return { ...row, label: classify(row, reference, total) };
  });
  const { label, unit } = example.channels.get(channel)!;
  return { total, example: reference, rows, study, radius, label, unit, from, to };
}
export type Check = ReturnType<typeof sensitivity>;

export function bounds(data: Check) {
  const values = [data.example, ...data.rows].flatMap((row) =>
    row.low === null || row.high === null ? [] : [row.low, row.high],
  );
  const min = Math.min(...values),
    max = Math.max(...values);
  if (!Number.isFinite(max - min)) return null;
  return { min, max, x: (n: number) => (max === min ? 150 : 8 + 284 * ((n - min) / (max - min))) };
}
