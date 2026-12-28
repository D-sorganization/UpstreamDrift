import { describe, expect, it } from 'vitest';
import { example } from './example.fixture';
import { makePath, readReplay } from './trajectory';
import { coordinationAxes, temporalAxes, segments } from './scales';

describe('paired plots', () => {
  const a = makePath(readReplay(example()), 'upper_trunk');
  const b = makePath(readReplay(example(0.35)), 'shoulder_girdle');
  it('displays one degree with the same length on both axes across both trials', () => {
    const { x, y } = coordinationAxes([a, b]);
    expect(Math.abs(x.map(3) - x.map(2))).toBeCloseTo(Math.abs(y.map(5) - y.map(4)));
    expect(x.map(0)).toBeLessThan(x.map(20));
    expect(y.map(0)).toBeGreaterThan(y.map(20));
    for (const track of [a, b]) {
      for (const row of track.rows) {
        for (const [axis, value] of [
          [x, row.pelvis!],
          [y, row.upper!],
        ] as const) {
          expect(axis.map(value)).toBeGreaterThan(0);
          expect(axis.map(value)).toBeLessThan(260);
        }
      }
    }
  });
  it('uses most of the available height for a realistic downswing', () => {
    const input = example();
    input.upper_trunk.degrees = [92, 72, 48, 10, -19];
    const track = makePath(readReplay(input), 'upper_trunk');
    const { y } = coordinationAxes([track]);
    expect(y.map(-19) - y.map(92)).toBeGreaterThan(0.75 * 260);
    expect(y.ticks.length).toBeLessThanOrEqual(7);
  });

  it('shares the real-time domain but places the last sample of each normalized path at 100%', () => {
    const elapsed = temporalAxes([a, b], 'elapsed');
    const phase = temporalAxes([a, b], 'phase');
    expect(elapsed.x.map(350)).toBeCloseTo(260);
    expect(elapsed.x.map(200)).toBeLessThan(260);
    expect(phase.x.map(100)).toBeCloseTo(260);
    expect(segments(a, elapsed).end?.[0]).toBeCloseTo(elapsed.x.map(200));
    expect(segments(a, phase).end?.[0]).toBeCloseTo(260);
  });
  it('breaks on nulls and preserves isolated samples without bridging holes', () => {
    const input = example();
    input.pelvis.degrees = [10, null, 8, 5, null];
    const track = makePath(readReplay(input), 'upper_trunk');
    const paths = segments(track, coordinationAxes([track]));
    expect(paths.end).toBeNull();
    expect(paths.paths.map((p) => p.length)).toEqual([1, 2]);
  });
  it('breaks on irregular time gaps and keeps constant angles well defined', () => {
    const input = example();
    input.pelvis.degrees.fill(0);
    input.upper_trunk.degrees.fill(0);
    input.times_s = [1, 1.05, 1.1, 1.3, 1.35];
    const track = makePath(readReplay(input), 'upper_trunk');
    for (const axes of [coordinationAxes([track]), temporalAxes([track], 'elapsed')]) {
      const data = segments(track, axes);
      expect(data.paths.map((p) => p.length)).toEqual([3, 2]);
      expect(axes.y.map(0)).toBeGreaterThan(0);
      expect(axes.y.map(0)).toBeLessThan(260);
      expect(axes.y.ticks.length).toBeGreaterThan(2);
    }
  });
});
