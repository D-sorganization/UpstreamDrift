import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { checkpoints } from './checkpoints';

function clip(times: number[], values: (number | null)[], unit = 'm/s') {
  return parseClip({
    times, events: { top: 1, impact: times.length - 2, finish: times.length - 1 },
    provenance: { source: 'Trial', world_frame: 'lab', convention: 'SI', calibration_id: 'x' },
    channels: { speed: { unit, frame: 'world', definition: 'Grip speed', values } },
  });
}
const a = clip([0, 0.2, 0.3, 0.4, 0.7], [99, 0, 5, 10, 99]);
const b = clip([7, 7.1, 7.247, 7.253, 7.4, 8], [99, 0, 5, 6, 10, 99]);
const build = (limit: number, steps = 10) =>
  checkpoints(a, b, 'top', 'impact', 'speed', steps, limit);

it('separates event duration from shape on offset and nonuniform clocks', () => {
  const { rows, durations } = build(2.5);
  expect(durations[0]).toBeCloseTo(200);
  expect(durations[1]).toBeCloseTo(300);
  expect(rows).toHaveLength(11);
  expect(rows[0]).toMatchObject({ percent: 0, a: { index: 1 }, b: { index: 1 } });
  expect(rows[5]).toMatchObject({ percent: 50, a: { index: 2 }, b: { index: 2 }, delta: 0 });
  expect(rows[5].a?.ms).toBeCloseTo(100);
  expect(rows[5].b?.ms).toBeCloseTo(147);
  expect(rows[5].b?.actual).toBeCloseTo(49);
  expect(rows[10]).toMatchObject({ percent: 100, a: { index: 3 }, b: { index: 4 } });
  expect(rows[4]).toMatchObject({ a: null, b: null, delta: null });
});

it('keeps the earlier tie, a nearer gap and a too-distant reading separate', () => {
  expect(build(0).rows[5]).toMatchObject({ a: { value: 5 }, b: null, delta: null });
  const gap = clip([0, 1, 1.5, 1.51, 2, 3], [0, 0, null, 9, 10, 11]);
  const mid = checkpoints(a, gap, 'top', 'impact', 'speed', 4, 2.5).rows[2];
  expect(mid).toMatchObject({ b: { index: 2, value: null }, delta: null });
});

it('never reuses a measurement halfway between adjacent checkpoints', () => {
  const edge = clip([0, 1, 1.475, 2, 3], [0, 1, 2, 3, 4]);
  const { rows } = checkpoints(edge, a, 'top', 'impact', 'speed', 20, 2.5);
  expect(rows.filter(row => row.a?.index === 2).map(row => row.percent)).toEqual([45]);
});

it('handles an unrepresentable difference and only accepts ordered, compatible events', () => {
  const huge = (v: number) => clip([0, 1, 2, 3], [0, v, v, 0]);
  const { rows } = checkpoints(huge(1e308), huge(-1e308), 'top', 'impact', 'speed', 4, 0);
  expect(rows[0].delta).toBeNull();
  for (const key of ['top', 'missing'])
    expect(() => checkpoints(a, b, 'top', key, 'speed', 10, 1)).toThrow(RangeError);
  expect(() => checkpoints(a, b, 'finish', 'impact', 'speed', 10, 1)).toThrow(RangeError);
  expect(() => checkpoints(a, b, 'top', 'impact', 'other', 10, 1)).toThrow(RangeError);
  for (const limit of [-1, 2.6, NaN]) expect(() => build(limit)).toThrow(RangeError);
  for (const count of [0, 1, 2.5, 100]) expect(() => build(1, count)).toThrow(RangeError);
});
