import { expect, it } from 'vitest';
import { areaTiming } from './areaTiming';

function read(times: number[], values: (number | null)[], width = 100) {
  return areaTiming(
    times.map((ms, i) => ({ ms, value: values[i] })),
    width,
  );
}

it('weights the clock, not the sample count, and clips the first interval', () => {
  const result = read([-122, -23, -22, -21, 0, 2], [2, 2, 2, 2, 2, null]);
  expect(result).toMatchObject({ times: [-75, -50, -25], maxStep: 99 });
});

it.each([1, 1e-280, 1e308])('solves the integral inside a rising ramp at scale %s', (scale) => {
  const result = read([-200, -25, 0], [0, scale * 0.875, scale]);
  const expected = [0.25, 0.5, 0.75].map((q) => 100 * (Math.sqrt(1 + 3 * q) - 2));
  if ('error' in result) throw new Error(result.error);
  expected.forEach((ms, i) => expect(result.times[i]).toBeCloseTo(ms, 9));
});

it('interpolates the cumulative area quadratically on a descending ramp', () => {
  const result = read([-100, 0], [1, 0]);
  if ('error' in result) throw new Error(result.error);
  expect(result.times[1]).toBeCloseTo(-100 / Math.sqrt(2), 10);
  expect(result.times[2]).toBeCloseTo(-50, 10);
});

it('returns the first crossing at the start of an inactive plateau', () => {
  const result = read([-100, -90, -80, -20, -10, 0], [0, 1, 0, 0, 1, 0]);
  expect(result).toMatchObject({ times: [-90, -80, -10] });
});

it('accepts endpoint conversion noise, ignoring missing samples strictly outside', () => {
  expect(read([-110, -99.99999999996, 0], [null, 5, 5])).toMatchObject({ times: [-75, -50, -25] });
});

it.each([
  { times: [-99, 0], values: [1, 2], reason: /window/i },
  { times: [-100, 1], values: [1, 2], reason: /event/i },
  { times: [-100, -10, 0], values: [1, null, 2], reason: /gap/i },
  { times: [-105, -20, 0], values: [null, 1, 2], reason: /gap/i },
  { times: [-100, 0], values: [0, 0], reason: /zero/i },
  { times: [-100, 0], values: [2, -1], reason: /negative/i },
  { times: [-100, -50, -50, 0], values: [1, 1, 1, 1], reason: /clock/i },
  { times: [-100, 0], values: [1, NaN], reason: /gap/i },
])('explains why a comparison is unavailable for $times', ({ times, values, reason }) => {
  expect(read(times, values)).toMatchObject({ error: expect.stringMatching(reason) });
});

it.each([0, -100, Infinity, NaN])('rejects invalid interval %s', (width) => {
  expect(() => read([-100, 0], [1, 2], width)).toThrow(RangeError);
});
