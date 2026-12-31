import { describe, expect, it } from 'vitest';
import { reviewClock } from './reviewClock';

describe('two videos marked at the same event', () => {
  it('keeps the exact amount of time available on both sides of the marks', () => {
    const clock = reviewClock({ duration: 3, mark: 1.2 }, { duration: 8, mark: 7.4 });
    expect(clock.first).toBe(-1.2);
    expect(clock.last).toBeCloseTo(0.6);
    expect(clock.at(0)).toEqual({ a: 1.2, b: 7.4, offset: 0 });
    const before = clock.at(-0.125);
    expect(before.a).toBeCloseTo(1.075);
    expect(before.b).toBeCloseTo(7.275);
    expect(clock.at(-90).a).toBe(0);
    expect(clock.at(90).b).toBe(8);
    expect(clock.at(90).a).toBeCloseTo(1.8);
  });
  it('treats zero and the last second as valid marks, without extrapolation', () => {
    const clock = reviewClock({ duration: 1.5, mark: 0 }, { duration: 2, mark: 1 });
    expect(clock.at(-0.1).offset).toEqual(0);
    expect(clock.at(3)).toEqual({ a: 1, b: 2, offset: 1 });
    expect(() => clock.at(NaN)).toThrow(RangeError);
    expect(() => reviewClock({ duration: 1, mark: 0 }, { duration: 2, mark: 2 })).toThrow(/overlap/i);
  });
  it.each([
    [0, 0],
    [-1, 0],
    [NaN, 0],
    [Infinity, 1],
    [2, -1],
    [2, 3],
    [2, NaN],
  ])('rejects duration %d with mark %d', (duration, mark) => {
    const valid = { duration: 3, mark: 2 };
    expect(() => reviewClock({ duration, mark }, valid)).toThrow(RangeError);
    expect(() => reviewClock(valid, { duration, mark })).toThrow(RangeError);
  });
});
