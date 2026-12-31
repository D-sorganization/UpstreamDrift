import { describe, expect, it } from 'vitest';
import { parseErrorMap } from '@/api/markerErrorMap';
import { inspectMap, binSeries, frameNear, level, formatDistance } from './series';
const sample = {
  schema_version: 'marker-error-map/1',
  id: 'a',
  layout: 'legacy',
  time_s: [-0.1, -0.09, -0.08, 0.4, 0.9],
  marker_names: ['L', 'R', 'X'],
  distances_m: [
    [null, null, null],
    [0, 0, null],
    [0.04, 0, null],
    [0.03, 0.03, null],
    [null, 0.03, null],
  ],
  frame_rms_m: [null, 0, Math.sqrt(0.0008), 0.03, 0.03],
};
const parse = (change: object = {}) => parseErrorMap({ ...sample, ...change }, 'a');
describe('Recorded marker support', () => {
  it.each([
    { id: 'b' },
    { schema_version: 'marker-error-map/2' },
    { layout: 'mixed' },
    { time_s: [0, 1, 1, 2, 3] },
    { time_s: [0, 1, 2, 3, Infinity] },
    { marker_names: ['L', 'L', 'X'] },
    { marker_names: ['L', 'R', ' '] },
    { distances_m: [] },
    { distances_m: [[0], ...sample.distances_m.slice(1)] },
    { distances_m: [[-1, 0, null], ...sample.distances_m.slice(1)] },
    { frame_rms_m: [0, 0, 0.03, 0.03, 0.03] },
    { frame_rms_m: [null, null, 0, 0, 0] },
    { frame_rms_m: [null, 0, NaN, 0.03, 0.03] },
  ])('refuses mismatched or malformed maps %j', (change) => expect(() => parse(change)).toThrow());
  it('keeps measured zeros and earliest ties and separates all three peak questions', () => {
    const view = inspectMap(parse());
    expect(view.peak).toEqual({ marker: 0, frame: 2, value: 0.04 });
    expect(view.rmsPeak).toBe(3);
    expect(view.rows.map((row) => [row.peak, row.observed])).toEqual([
      [2, 3],
      [3, 4],
      [null, 0],
    ]);
    expect(view.observed).toBe(7);
  });
  it('represents missing columns or entire frames without inventing a jump', () => {
    const view = inspectMap(
      parse({ distances_m: [[null, null, null]], time_s: [0], frame_rms_m: [null] }),
    );
    expect(view.peak).toBeNull();
    expect(view.rmsPeak).toBeNull();
  });
  it('uses uniform time windows on an irregular clock, retaining partial bins, extremes and final sample', () => {
    const row = inspectMap(parse()).rows[0];
    const bins = binSeries(sample.time_s, row.values, 4);
    expect(bins.map((b) => [b.count, b.observed, b.peak])).toEqual([
      [3, 2, 2],
      [0, 0, null],
      [1, 1, 3],
      [1, 0, null],
    ]);
    expect(bins[0].maximum).toBe(0.04);
    expect(bins[0].rms).toBeCloseTo(Math.sqrt(0.0008), 8);
    expect(bins[1].rms).toBeNull();
    expect(bins[3].maximum).toBeNull();
    expect(() => binSeries([1], [null], 0)).toThrow();
  });
  it('locates native frames and bounds cursor moves', () => {
    expect([-0.4, 0.02, 0.48, 0.95, 2].map((t) => frameNear(sample.time_s, t))).toEqual([
      0, 2, 3, 4, 4,
    ]);
    expect(frameNear([0.7], 0.4)).toBe(0);
    expect(binSeries([0.7], [0], 1)[0].peak).toBe(0);
  });
  it('distinguishes exact agreement, tiny values, missing data and saturation even in text', () => {
    expect(level(null, 0.05)).toBeNull();
    expect(level(0, 0)).toBe(0);
    expect(level(0.00001, 0.05)).toBeGreaterThan(0);
    expect(level(0.06, 0.05)).toBe(level(0.05, 0.05));
    expect(formatDistance(null)).toBe('—');
    expect(formatDistance(0)).toBe('0 mm');
    expect(formatDistance(0.000001)).toBe('<0.01 mm');
  });
});
