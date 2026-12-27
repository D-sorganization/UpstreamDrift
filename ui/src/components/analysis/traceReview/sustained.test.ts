import { describe, expect, it } from 'vitest';
import { durationProfile } from './sustained';
import type { Point } from './traceSamples';

const path = (values: (number | null)[], step = 5, base = 0): Point[] =>
  values.map((value, i) => ({ value, ms: base + i * step }));
const study = (line: Point[], span = 500, bridge = 10) => durationProfile(line, span, bridge);

describe('sustained peak of the linear trace', () => {
  it('places an optimum between samples on both sides of a triangular spike', () => {
    const p = study(path([0, 5, 10, 5, 0], 4, -8));
    expect(p[0]).toMatchObject({ start: 0, value: 10, tied: false });
    expect(p[10]?.start).toBeCloseTo(-5, 9);
    expect(p[10]?.value).toBeCloseTo(6.875, 9);
    expect(p[25]).toBeNull();
  });

  it('weights actual time on an irregular clock', () => {
    const line = [0, 1, 2, 5, 10].map((ms) => ({ ms, value: ms < 5 ? 2 : 0 }));
    expect(study(line)[10]?.value).toBeCloseTo(0.7, 10);
    expect(study(line)[10]?.tied).toBe(false);
  });

  it('preserves signs and handles a final window ending at a sample', () => {
    const p = study(path([-8, -7, -6, -5, -4, -3, -2]));
    expect(p[25]).toMatchObject({ start: 5, value: -4.5, tied: false });
    expect(p[0]?.value).toBe(-2);
  });

  it('ignores missing values without reconnecting across them', () => {
    const p = study(path([5, 2, null, 3, 1, 5]));
    expect(p[10]?.value).toBeCloseTo(2.5, 10);
    expect(p[10]?.start).toBe(15);
    expect(p[25]).toBeNull();
    expect(p[0]).toMatchObject({ start: 0, value: 5, tied: true });
    expect(study(path([null, null]))[0]).toBeNull();
  });

  it('keeps the earliest of several equivalent peaks and labels ties', () => {
    const p = study(path([1, 2, 1, null, 1, 2, 1]));
    expect(p[10]).toMatchObject({ start: 0, tied: true });
    expect(study(path([0, 0, 0, 0]))[10]).toMatchObject({ start: 0, value: 0, tied: true });
    expect(study(path([0, 0, 0]))[10]?.tied).toBe(false);
  });

  it('requires at least two intervals and respects the coach’s gap limit', () => {
    const line = path([1, 2, 3, 4], 10);
    expect(study(line)[10]).toBeNull();
    expect(study(line)[25]?.value).toBeCloseTo(2.75, 10);
    expect(study(line, 500, 5)[25]).toBeNull();
    expect(study(line, 500, 5)[0]?.value).toBe(4);
  });

  it('limits eligibility to measured samples inside the chosen event span', () => {
    const line = path([200, 1, 1, 1, 200], 5, -10);
    expect(study(line, 5)[10]).toMatchObject({ start: -5, value: 1 });
    expect(study(line, 5)[0]?.value).toBe(1);
    expect(study(line, 4)[10]).toBeNull();
    expect(study(line, Infinity)[0]?.value).toBe(200);
  });

  it('tolerates binary roundoff at a precise duration and gap boundary', () => {
    const line = [7, 7.005, 7.01].map((t, i) => ({ ms: (t - 7) * 1000, value: i }));
    expect(study(line, 10, 5)[10]?.value).toBeCloseTo(1, 10);
  });

  it('is invariant to subdividing linear intervals', () => {
    const values = [1, 0.1, 0.5, 1, 2, 3, 4, 2, 0.48, 1.3, 1, 0.2, 0];
    const dense = values.flatMap((v, i) => (i ? [(values[i - 1] + v) / 2, v] : [v]));
    const original = study(path(values, 5));
    const split = study(path(dense, 2.5));
    for (const width of [10, 25, 50] as const) {
      expect(split[width]?.value).toBeCloseTo(original[width]!.value, 10);
      expect(split[width]?.start).toBeCloseTo(original[width]!.start, 10);
    }
  });

  it.each([
    [path([1, 2], 0), 100, 5],
    [path([1, 2], -1), 100, 5],
    [path([NaN, 0]), 100, 5],
    [path([1, 0]), 100, 0],
    [path([1, 2]), -1, 5],
    [path([1, 2]), NaN, 5],
    [path([1, 2]), 100, Infinity],
  ] as const)('rejects malformed inputs', (line, span, bridge) => {
    expect(() => study(line, span, bridge)).toThrow(RangeError);
  });
});

it('distinguishes a supported interior peak from one cut off at an edge or gap', () => {
  const line = path([1, 3, 5, 3, 1, null, 6, 7, 9]);
  expect(study(line)[10]?.edge).toBe(true);
  expect(study(line)[0]?.edge).toBe(true);
  expect(study(line, 20)[10]?.edge).toBe(false);
  expect(study(line, 20)[0]?.edge).toBe(false);
  expect(study(path([5, 3, 1, null, 12, 1, 1]))[10]?.edge).toBe(true);
});

it('keeps isolated one-sample spikes visible without giving them a duration', () => {
  const p = study(path([1, 2, 1, null, 120, null, 0]));
  expect(p[0]).toMatchObject({ start: 20, value: 120, edge: true });
  expect(p[10]?.value).toBeCloseTo(1.5);
});
