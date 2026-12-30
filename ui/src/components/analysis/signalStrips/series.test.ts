import { describe, expect, it } from 'vitest';
import { clock, narrow, curve, makeLanes, change, type Trial } from './series';

const channels = {
  hand: { values: [2, 4, null, 8, 12], definition: 'Wrist', unit: 'm', frame: 'world' },
  club: { values: [14, 18, 22, 24, 25], definition: 'Club', unit: 'm', frame: 'world' },
  turn: { values: [-100, 20, 30, 60, 71], definition: 'Turn', unit: 'deg', frame: 'stance' },
  missing: { values: [null, null, null, null, null], definition: 'Gap', unit: 'N', frame: 'world' },
};
const trial: Trial = {
  times: [0.2, 0.22, 0.24, 0.26, 0.34],
  channels,
  events: { start: 0.2, hit: 0.24, coincident: 0.24, missing: 0.27 },
};
const keys = Object.keys(channels);
describe('signal strips', () => {
  it('places only recorded events on the original clock, including coincident events', () => {
    const data = clock(trial);
    expect(data.marks.map((m) => [m.name, m.index])).toEqual([
      ['start', 0],
      ['hit', 2],
      ['coincident', 2],
    ]);
    expect(data.maxStep).toBeCloseTo(60);
    const frame = narrow(data, 2, 100);
    expect(frame.points.map((p) => p.value)).toEqual([0, 1, 2, 3, 4]);
    expect(frame.points[2].ms).toBe(0);
    expect(frame.points[4].ms).toBeCloseTo(100);
  });
  it.each([[1], [0, NaN], [2, 1], [1, 1]])('rejects invalid times', (...times) => {
    expect(() => clock({ ...trial, times })).toThrow();
  });
  it('rejects disjoint window choices instead of inventing measurements', () => {
    const data = clock(trial);
    expect(() => narrow(data, 8, 100)).toThrow();
    expect(() => narrow(data, 4, 20)).toThrow();
    expect(() => narrow(data, 2, -1)).toThrow();
  });
  it('uses only extrema in the selected window for each vertical scale', () => {
    const frame = narrow(clock(trial), 2, 20);
    const independent = makeLanes(trial, keys, frame, false);
    expect(independent[0].limits).toEqual([4, 8]);
    const shared = makeLanes(trial, keys, frame, true);
    expect(shared[0].limits).toEqual([4, 24]);
    expect(shared[1].limits).toEqual(shared[0].limits);
    expect(shared[2].limits).toEqual([20, 60]);
    expect(shared[3].limits).toBeNull();
    expect(shared[3].runs).toEqual([]);
  });
  it('keeps missing samples and long clock gaps as separate runs', () => {
    const data = clock(trial);
    const frame = narrow(data, 2, Infinity);
    const [hand, club] = makeLanes(trial, keys, frame, false);
    expect(hand.runs.map((part) => part.map((p) => p.index))).toEqual([[0, 1], [3], [4]]);
    expect(club.runs.map((part) => part.map((p) => p.index))).toEqual([[0, 1, 2, 3], [4]]);
  });
  it('uses a padded range for a constant, rejects misaligned values and preserves signed differences', () => {
    const source = { ...trial, channels: { fixed: { ...channels.club, values: [0, 0, 0, 0, 0] } } };
    const window = narrow(clock(source), 0, Infinity);
    const [fixed] = makeLanes(source, ['fixed'], window, false);
    expect(fixed.limits?.[0]).toBeLessThan(0);
    expect(fixed.limits?.[1]).toBeGreaterThan(0);
    expect(() =>
      makeLanes(
        { ...trial, channels: { hand: { ...channels.hand, values: [1] } } },
        ['hand'],
        window,
        false,
      ),
    ).toThrow();
    expect(change(3, 5)).toBe(-2);
    expect(change(null, 5)).toBeNull();
    expect(change(3, null)).toBeNull();
  });
  it('retains both extrema in chronological order for every compressed column and keeps endpoints', () => {
    const pts = Array.from({ length: 10001 }, (_, index) => ({
      index,
      ms: index / 10,
      value: index === 302 ? 150 : index === 303 ? -210 : 2,
    }));
    const draw = curve(pts, 0, 1000, 20);
    expect(draw.length).toBeLessThanOrEqual(80);
    expect(draw[0]).toEqual(pts[0]);
    expect(draw[draw.length - 1]).toEqual(pts[pts.length - 1]);
    expect(draw.map((p) => p.index)).toEqual(expect.arrayContaining([302, 303]));
    expect(draw.every((p, i) => i === 0 || draw[i - 1].index < p.index)).toBe(true);
    expect(pts).toHaveLength(10001);
  });
});
