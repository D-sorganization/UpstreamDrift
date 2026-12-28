import { expect, it } from 'vitest';
import { compareLengths, decimal, lineLengths } from './comparison';
import type { Mark } from '../marks';

it('uses the complete list numbering, ignores non-lines and rejects invalid geometry', () => {
  const valid: Mark = {
    tool: 'Line',
    colour: 'gold',
    points: [
      [8, 3],
      [5, 7],
    ],
  };
  const marks: Mark[] = [
    { ...valid, tool: 'Circle' },
    valid,
    { ...valid, points: [[3, 4]] },
    {
      ...valid,
      points: [
        [2, 1],
        [2, 1],
      ],
    },
    {
      ...valid,
      points: [
        [NaN, 0],
        [1, 2],
      ],
    },
  ];
  expect(lineLengths(marks)).toEqual([{ number: 2, pixels: 5, colour: 'gold' }]);
});
it('bounds the ratio with independent radial error at all four endpoints', () => {
  const result = compareLengths(100, 50, 2);
  expect(result).toEqual({ value: 0.5, low: 46 / 104, high: 54 / 96 });
  expect(compareLengths(100, 50, 2, 30)).toEqual({
    value: 15,
    low: (46 / 104) * 30,
    high: (54 / 96) * 30,
  });
  expect(compareLengths(100, 3, 2)?.low).toBe(0);
  expect(compareLengths(100, 150, 0)).toEqual({ value: 1.5, low: 1.5, high: 1.5 });
});
it('has no usable ratio if the reference can collapse or inputs are invalid', () => {
  for (const values of [
    [4, 50, 2],
    [4, 50, 3],
    [0, 5, 0],
    [20, NaN, 1],
    [10, 5, -1],
    [100, 0, 2],
    [100, 20, Infinity],
    [10, 20, 0, 0],
    [1, 20, 0, Number.MAX_VALUE],
  ] as const) {
    expect(compareLengths(values[0], values[1], values[2], values[3])).toBeNull();
  }
});
it('accepts a decimal point or comma without interpreting malformed fields', () => {
  expect(decimal('0')).toBe(0);
  expect(decimal('12,5')).toBe(12.5);
  expect(decimal('.25')).toBe(0.25);
  for (const value of ['', ' ', '0x42', '2e3', '+2', '-2', '1,2.3', '8mm', '.', 'Infinity'])
    expect(decimal(value)).toBeNull();
});
