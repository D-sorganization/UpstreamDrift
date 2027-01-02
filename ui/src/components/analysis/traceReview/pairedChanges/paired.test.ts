import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { pairedChanges } from './paired';

function clip(start: number | null, end: number | null, unit = 'deg') {
  return parseClip({
    provenance: { source: 'markers', calibration_id: 'C', world_frame: 'lab', convention: 'SI' },
    times: [-0.15, 0, 0.23],
    events: { top: 0, impact: 2 },
    channels: { elbow: { unit, frame: 'arm', definition: 'angle', values: [start, 50, end] } },
  });
}

const example = clip(60, 90);
const study = (...trials: ReturnType<typeof clip>[]) =>
  pairedChanges(example, trials, 'elbow', 'top', 'impact');

it('summarizes signed within-trial changes instead of subtracting marginal medians', () => {
  const a = clip(10, 80);
  a.times = [0, 0.18, 0.2];
  const result = study(a, clip(100, 101), clip(120, 90));
  // The separate endpoint medians would give 90 - 100 = -10.
  expect(result.summary).toEqual({ low: -14.5, median: 1, high: 35.5 });
  expect(result.example).toMatchObject({ change: 30, duration: 380 });
  expect(result.rows[0]).toMatchObject({ start: 10, end: 80, first: 0, last: 2, duration: 200 });
  expect(result.count).toBe(3);
});

it('records missing and reversed pairs, preserves zeros and never pools a partial pair', () => {
  const missing = clip(1, 7);
  missing.events.delete('impact');
  const reversed = clip(9, 2);
  reversed.events.set('top', 2);
  reversed.events.set('impact', 0);
  const same = clip(8, 2);
  same.events.set('impact', 0);
  const r = study(
    clip(null, 2),
    clip(2, null),
    missing,
    reversed,
    same,
    clip(1, 4, 'rad'),
    clip(0, 0),
  );
  expect(r.rows.map((v) => v.reason)).toEqual([
    'Gap at start',
    'Gap at end',
    'Missing event',
    'Check event order',
    'Check event order',
    'Incompatible channel',
    '',
  ]);
  expect(r.count).toBe(1);
  expect(r.summary).toBeNull();
  expect(r.rows[r.rows.length - 1]?.change).toBe(0);
});

it('guards wrapping and arithmetic overflow, including when the example is unavailable', () => {
  expect(study(clip(-179, 178)).rows[0].reason).toMatch(/half turn/i);
  const ref = clip(-3.1, 3.1, 'rad');
  expect(
    pairedChanges(ref, [clip(1, 2, 'rad')], 'elbow', 'top', 'impact').example.change,
  ).toBeNull();
  expect(pairedChanges(clip(null, 80), [example], 'elbow', 'top', 'impact').count).toBe(1);
  const huge = clip(-1e308, 1e308, 'm');
  expect(pairedChanges(huge, [], 'elbow', 'top', 'impact').example.change).toBeNull();
  expect(() => pairedChanges(example, [], 'unknown', 'top', 'impact')).toThrow(RangeError);
  expect(() => pairedChanges(example, [], 'elbow', 'top', 'top')).toThrow(RangeError);
});
