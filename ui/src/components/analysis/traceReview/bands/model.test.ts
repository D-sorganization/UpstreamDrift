import { expect, it } from 'vitest';
import { measureBands } from './model';

const series = (values: (number | null)[], times = [-12, -5, 0, 4, 13, 15]) =>
  values.map((value, i) => ({ value, ms: times[i] }));

it('measures the run containing zero with both crossing brackets and inclusive boundaries', () => {
  const rows = measureBands(series([2, 5, 10, 9, 6, 4]), 100, 10);
  expect(rows.map((row) => row.percent)).toEqual([50, 75, 90, 95]);
  expect(rows[0]).toMatchObject({
    cutoff: 5,
    count: 4,
    duration: 18,
    before: { inside: -5, outside: -12, stop: 'below' },
    after: { inside: 13, outside: 15, stop: 'below' },
  });
  expect(rows[2]).toMatchObject({ count: 2, duration: 4, cutoff: 9 });
  expect(rows[3]).toMatchObject({ count: 1, duration: null });
});

it('ignores other peaks, stops at gaps, and never assumes the event is a maximum', () => {
  const [half] = measureBands(series([100, 1, 10, 11, null, 100]), Infinity, 10);
  expect(half).toMatchObject({
    cutoff: 5,
    count: 2,
    duration: 4,
    before: { stop: 'below', outside: -5 },
    after: { stop: 'missing', outside: null },
  });
});

it('respects both exact window edges and gap limits on shifted clocks', () => {
  const points = series([3, 6, 10, 8, 5, 4], [-12, -5.0000000000007, 0, 5, 13, 15]);
  const [half] = measureBands(points, 5, 5);
  expect(half.count).toBe(3);
  expect(half.before.stop).toBe('window');
  expect(half.after.stop).toBe('window');
  const [short] = measureBands(points, 100, 4);
  expect(short.before).toMatchObject({ outside: null, stop: 'interval' });
  expect(short.after.stop).toBe('interval');
  expect(short.duration).toBeNull();
});

it('shows a truncated recording on either side and handles a signed sample outside the window', () => {
  const line = series([5, 10, 5], [-5, 0, 5]);
  const [row] = measureBands(line, 10, 5);
  expect([row.before.stop, row.after.stop]).toEqual(['end', 'end']);
  expect(measureBands([...line, { ms: 11, value: -1 }], 10, 5)[0].duration).toBe(10);
});

it.each([null, 0, -1, Number.NaN, Infinity])('rejects unusable anchors %s', (anchor) => {
  expect(() => measureBands(series([1, 2, anchor]), 20, 10)).toThrow();
});

it('protects time and signal contracts', () => {
  for (const line of [
    [],
    series([-1, 2, 3]),
    series([1, 2]),
    series([2, 1], [0, 0]),
    series([2, 3], [0, -1]),
    series([2, 3], [0, Infinity]),
    series([2, NaN], [0, 5]),
  ])
    expect(() => measureBands(line, 100, 10)).toThrow();
  for (const limit of [0, -1, NaN, Infinity]) {
    const line = series([1, 2, 3]);
    expect(() => measureBands(line, 100, limit)).toThrow();
    if (Number.isFinite(limit) || Number.isNaN(limit))
      expect(() => measureBands(line, limit, 10)).toThrow();
  }
});

it('includes decimal threshold ties and rejects unresolvable tiny cutoff values', () => {
  const rows = measureBands(series([0.27, 0.3, 0.27], [-2, 0, 2]), 10, 5);
  expect(rows[2].count).toBe(3);
  const exact = measureBands(series([0.09, 0.1, 0.09], [-2, 0, 2]), 10, 5);
  expect(exact[2].count).toBe(3);
  expect(() => measureBands(series([0, 0, Number.MIN_VALUE]), 10, 5)).toThrow();
});

it('keeps neighboring lower readings separate from a crossing at the event', () => {
  const rows = measureBands(series([1, 2, 5, 1]), 10, 5);
  for (const row of rows) {
    expect(row.duration).toBeNull();
    expect(row.before.outside).toBe(-5);
    expect(row.after.outside).toBe(4);
  }
});
