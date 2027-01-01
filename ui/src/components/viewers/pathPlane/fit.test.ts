import { describe, expect, it } from 'vitest';
import type { Point } from '../kinematicsDocument';
import { fitPathPlane } from './fit';

const arc: Point[] = [
  [-1.1, 0.3, 0.7],
  [-0.7, 0.1, 0.4],
  [-0.4, -0.12, 0.1],
  [0, -0.43, -0.1],
  [0.35, -0.3, -0.04],
  [0.64, -0.15, 0.08],
  [0.87, 0.11, 0.31],
  [1.07, 0.49, 0.66],
];

describe('orthogonal path plane', () => {
  it('matches the repository Python fit_plane SVD for a noisy 3D arc', () => {
    const fit = fitPathPlane(arc, 'z');
    expect(fit.inclination).toBeCloseTo(44.493345741732675, 9);
    expect(fit.rms).toBeCloseTo(0.028600125016167672, 11);
    expect(fit.normal[0]).toBeCloseTo(0.05662514, 7);
    expect(fit.normal[1]).toBeCloseTo(-0.69853509, 7);
    expect(fit.normal[2]).toBeCloseTo(0.71333185, 7);
    expect(fit.center[0]).toBeCloseTo(0.09125, 10);
    expect(fit.peak).toBe(2);
    expect(fit.distances[2]).toBeCloseTo(-0.06080098, 7);
    expect(fit.distances.reduce((sum, d) => sum + d, 0)).toBeCloseTo(0, 12);
    expect(Math.hypot(...fit.normal)).toBeCloseTo(1, 12);
  });
  it('is invariant to translation, reversal, uniform scale and switching up axes by rotation', () => {
    const fit = fitPathPlane(arc, 'z');
    const rotated: Point[] = arc.map(([x, y, z]) => [1e4 + 2 * x, 2 * z, -2 * y]);
    const next = fitPathPlane(rotated.reverse(), 'y');
    expect(next.inclination).toBeCloseTo(fit.inclination, 8);
    expect(next.peak).toBe(5);
    expect(next.rms).toBeCloseTo(2 * fit.rms, 10);
    fit.distances.forEach((d, i) => expect(next.distances[7 - i]).toBeCloseTo(2 * d, 10));
  });
  it('distinguishes horizontal and vertical planes with stable normal signs', () => {
    const square: Point[] = [
      [1, 1, 2],
      [1, -1, 2],
      [-1, -1, 2],
      [-1, 1, 2],
    ];
    const flat = fitPathPlane(square, 'z');
    expect(flat.inclination).toBe(0);
    expect(flat.rms).toBe(0);
    const upright = fitPathPlane(square, 'y');
    expect(upright.inclination).toBe(90);
    expect(upright.normal[2]).toBe(1);
    expect(fitPathPlane(square.slice(1), 'z').rms).toBeCloseTo(0, 10);
  });
  it('declines malformed, collinear, stationary and axially ambiguous paths', () => {
    expect(() => fitPathPlane(arc.slice(0, 2), 'z')).toThrow(/three/i);
    expect(() => fitPathPlane([...arc, [0, NaN, 2]], 'z')).toThrow(/finite/i);
    expect(() => fitPathPlane([...arc, [0, Number.MAX_VALUE, 2]], 'z')).toThrow();
    expect(() =>
      fitPathPlane(
        arc.map(() => [1, 2, 3]),
        'y',
      ),
    ).toThrow(/stationary/i);
    expect(() =>
      fitPathPlane(
        arc.map((_, i) => [i, 2 * i, -3 * i]),
        'y',
      ),
    ).toThrow(/line/i);
    const cube: Point[] = [
      [0, 1, 0],
      [0, -1, 0],
      [0, 0, 1],
      [0, 0, -1],
      [1, 0, 0],
      [-1, 0, 0],
    ];
    expect(() => fitPathPlane(cube, 'z')).toThrow(/unique/i);
  });
});
