import { describe, expect, it } from 'vitest';
import type { KinematicsDocument, Point } from '../kinematicsDocument';
import { alignment, clipFit } from './projection';

const frames: Point[][] = [[[0, 0, 0], [1, 2, 3]], [[-3, 1, 2], [2, 4, 0]]];

describe('parallel views of the same pose', () => {
  it('points right downrange in the face-on view and to the right of aim in the rear view', () => {
    expect(alignment('z', 0)([1, 2, 3])).toEqual([1, -2, 3]);
    expect(alignment('y', 0)([1, 3, -2])).toEqual([1, -2, 3]);
    expect(alignment('z', 90)([1, 2, 3])).toEqual([expect.closeTo(2), expect.closeTo(1), 3]);
    expect(alignment('y', -90)([1, 3, -2])).toEqual([expect.closeTo(-2), expect.closeTo(-1), 3]);
  });

  it('preserves signed motion and distance for both up axes throughout a full turn', () => {
    for (let degrees = -180; degrees <= 180; degrees += 5) {
      const z = alignment('z', degrees);
      const y = alignment('y', degrees);
      for (const [x, lateral, h] of frames.flat()) {
        const projected = z([x, lateral, h]);
        expect(Math.hypot(...projected)).toBeCloseTo(Math.hypot(x, lateral, h), 12);
        expect(y([x, h, -lateral])).toEqual(projected);
      }
    }
  });

  it('fits the whole clip at one scale without per-frame recentring', () => {
    const fit = clipFit(frames, alignment('z', 0))!;
    const a = fit.screen([0, 0, 0]);
    const b = fit.screen([1, -1, 1]);
    expect(b[0] - a[0]).toBeCloseTo(fit.scale);
    expect(b[1] - a[1]).toBeCloseTo(fit.scale);
    expect(a[2] - b[2]).toBeCloseTo(fit.scale);
    for (const point of frames.flat()) {
      const [u, v, h] = fit.screen(point);
      expect(Math.min(u, v, h)).toBeGreaterThanOrEqual(20);
      expect(Math.max(u, v)).toBeLessThanOrEqual(380);
      expect(h).toBeLessThanOrEqual(300);
    }
  });

  it('handles a single point, rejects invalid calibration and declines unrepresentable extents', () => {
    const orient = alignment('y', 0);
    expect(clipFit([[[3, 2, 1]]], orient)?.screen([3, 2, 1])).toEqual([200, 200, 160]);
    expect(clipFit([], orient)).toBeNull();
    expect(clipFit([[[-1e308, 0, 0], [1e308, 0, 0]]], orient)).toBeNull();
    expect(() => alignment('y', NaN)).toThrow(RangeError);
    expect(() => alignment('x' as KinematicsDocument['up_axis'], 0)).toThrow(RangeError);
  });
});
