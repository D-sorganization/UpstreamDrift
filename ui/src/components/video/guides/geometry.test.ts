import { expect, it } from 'vitest';
import { angleAt, imagePoint, lineTilt, stepCursor } from './geometry';

const box = { left: 30, top: 20, width: 400, height: 300 };

it('inverts centered contain sizing, ignoring the margins on both axes', () => {
  const portrait = { width: 600, height: 1200 };
  expect(imagePoint(box, portrait, [230, 170])).toEqual([300, 600]);
  expect(imagePoint(box, portrait, [155, 95])).toEqual([0, 300]);
  expect(imagePoint(box, portrait, [154, 170])).toBeNull();
  expect(imagePoint(box, portrait, [306, 170])).toBeNull();
  const wide = { width: 2000, height: 1000 };
  expect(imagePoint(box, wide, [230, 70])).toEqual([1000, 0]);
  expect(imagePoint(box, wide, [30, 69])).toBeNull();
  expect(imagePoint(box, wide, [60, 271])).toBeNull();
  expect(imagePoint({ ...box, width: 0 }, wide, [30, 20])).toBeNull();
  expect(imagePoint(box, wide, [NaN, 170])).toBeNull();
});

it('reports the smaller angle at the second point in original pixels', () => {
  expect(angleAt([0, 0], [1, 0], [1, 2])).toBeCloseTo(90);
  expect(angleAt([0, 0], [2, 0], [4, 2])).toBeCloseTo(135);
  expect(angleAt([0, 2], [2, 2], [4, 2])).toBeCloseTo(180);
  expect(angleAt([2, 2], [2, 2], [4, 2])).toBeNull();
  expect(angleAt([0, 0], [1, 1], [1.2, 1.2])).toBeNull();
  expect(lineTilt([1, 0], [1, 8])).toBe(90);
  expect(lineTilt([2, 0], [0, 2])).toBeCloseTo(45);
  expect(lineTilt([2, 2], [2, 2])).toBeNull();
});

it('bounds keyboard movement in source pixels', () => {
  expect(stepCursor([1, 1], 'ArrowUp', { width: 400, height: 200 }, false)).toEqual([1, 0]);
  expect(stepCursor([4, 5], 'ArrowRight', { width: 400, height: 200 }, true)).toEqual([5, 5]);
});
