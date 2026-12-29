import { describe, expect, it } from 'vitest';
import { align, baseline, locate, project, snapshotSize, type Point } from './alignment';

const a = [
  { x: 200, y: 100 },
  { x: 200, y: 300 },
  { x: 150, y: 200 },
];
const b = [
  { x: 40, y: 10 },
  { x: 140, y: 10 },
  { x: 90, y: 35 },
];

describe('Two-landmark similarity in displayed still pixels', () => {
  it('maps both anchors exactly, rotating clockwise in image space', () => {
    const fit = align(a, b)!;
    expect(fit.scale).toBeCloseTo(2);
    expect(fit.degrees).toBeCloseTo(90);
    expect(b.map((p) => project(fit, p))).toEqual(a);
    expect(fit.error).toBeCloseTo(0);
  });

  it('keeps the third point entirely outside the fit and reports its residual in A', () => {
    const fit = align(a, [...b.slice(0, 2), { x: 90, y: 30 }])!;
    expect(fit.error).toBeCloseTo(10);
    expect(fit.fraction).toBeCloseTo(0.05);
    expect(align(a.slice(0, 2), b)).toBeNull();
    expect(align(a, [undefined, b[1], b[2]])).toBeNull();
    expect(b.map((p) => project(fit, p))).toEqual(a);
  });

  it('preserves chirality even when the third landmarks imply reflection', () => {
    const fit = align(a, [...b.slice(0, 2), { x: 90, y: -15 }])!;
    expect(fit.error).toBeCloseTo(100);
  });

  it('rejects unstable anchors on either side and nonfinite values', () => {
    for (const bad of [
      [a[0], a[0], a[2]],
      [a[0], { x: 201, y: 100 }, a[2]],
      [a[0], a[1], { x: Infinity, y: 0 }],
    ]) {
      expect(align(a, bad)).toBeNull();
      expect(align(bad, b)).toBeNull();
    }
    expect(baseline(a)).toBe(200);
  });

  it('round trips arbitrary consistent diagonal frames without stretching', () => {
    const c: Point[] = [
      { x: 10, y: 12 },
      { x: 47, y: 101 },
      { x: 194, y: 23 },
    ];
    const d = c.map(({ x, y }) => ({ x: 380 - 0.45 * x + 1.3 * y, y: 420 - 1.3 * x - 0.45 * y }));
    const fit = align(d, c)!;
    expect(fit.error).toBeCloseTo(0);
    expect(fit.degrees).toBeLessThan(0);
    expect(fit.scale).toBeCloseTo(Math.hypot(0.45, 1.3));
  });
});

describe('Video frames', () => {
  it('limits the longest edge without enlarging a small clip', () => {
    expect(snapshotSize(720, 1280)).toEqual({ width: 720, height: 1280 });
    expect(snapshotSize(3840, 2160)).toEqual({ width: 1440, height: 810 });
    expect(snapshotSize(2160, 3840)).toEqual({ width: 810, height: 1440 });
    expect(snapshotSize(0, 0)).toBeNull();
  });
  it('translates viewport coordinates into still pixels, excluding the margins', () => {
    const bounds = { left: 100, top: 75, width: 180, height: 320 };
    const size = { width: 720, height: 1280 };
    expect(locate(bounds, size, 190, 155)).toEqual({ x: 360, y: 320 });
    expect(locate(bounds, size, 99, 75)).toBeNull();
    expect(locate({ ...bounds, width: 0 }, size, 100, 75)).toBeNull();
  });
});

it('cannot validate an alignment by reusing either fitting point as a check', () => {
  for (const index of [0, 1]) {
    expect(align([a[0], a[1], a[index]], b)).toBeNull();
    expect(align(a, [b[0], b[1], b[index]])).toBeNull();
  }
});
