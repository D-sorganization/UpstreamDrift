import { describe, expect, it } from 'vitest';
import {
  pressureClock,
  pressurePlane,
  trailPaths,
  sampleIndex,
  pressureChannel,
  type PressureRow,
} from './pressureReplay';

const row: PressureRow = {
  key: 'left',
  label: 'Left',
  color: '#0072B2',
  dashed: false,
  x: [-0.12, -0.1, -0.08, -0.09, -0.06],
  y: [0, 0.02, 0.04, 0.04, 0.03],
};
const times = [1, 1.01, 1.022, 1.032, 1.11];

describe('pressure replay clock', () => {
  it.each([[], [0], [1, 1], [0.1, 0], [1, NaN], [0, Infinity]].map((t) => ({ t })))(
    'withholds an unusable clock $t',
    ({ t }) => {
      expect(pressureClock(t, {})).toBeNull();
    },
  );
  it('keeps separate names, real event times and the nearest sample, with earlier ties', () => {
    const clock = pressureClock(times, {
      impact: 1.023,
      'force.impact': 1.03,
      late: 1.21,
      missing: NaN,
    });
    expect(clock?.events).toEqual([
      { name: 'impact', time: 1.023, index: 2 },
      { name: 'force.impact', time: 1.03, index: 3 },
    ]);
    expect(clock?.gapBefore).toEqual([false, false, false, false, true]);
    expect(sampleIndex([0, 2, 7], 1)).toBe(0);
    expect(sampleIndex(times, 0)).toBe(0);
    expect(sampleIndex(times, 3)).toBe(4);
  });
  it('does not label a long unobserved interval with an event', () => {
    expect(pressureClock(times, { top: 1.06 })?.events).toEqual([]);
  });
});

describe('metric pressure plane', () => {
  it('preserves a circle and the world orientation across extreme aspect ratios', () => {
    const plane = pressurePlane([{ ...row, x: [-1, 0, 1], y: [0, 0, 0.01] }])!;
    expect(plane.x(1)).toBeGreaterThan(plane.x(0));
    expect(plane.y(0.1)).toBeLessThan(plane.y(0));
    expect(plane.x(0.1) - plane.x(0)).toBeCloseTo(plane.y(0) - plane.y(0.1), 10);
    expect(plane.x(-1)).toBeGreaterThanOrEqual(0);
    expect(plane.x(1)).toBeLessThanOrEqual(plane.width);
  });
  it('keeps a stationary point visible and rejects absent coordinate pairs', () => {
    expect(pressurePlane([{ ...row, x: [1, NaN], y: [null, 1] }])).toBeNull();
    const p = pressurePlane([{ ...row, x: [-1], y: [0] }])!;
    expect(p.x(-1)).toBeCloseTo(p.width / 2);
    expect(p.y(0)).toBeCloseTo(p.height / 2);
  });
  it('breaks the path at missing coordinates and clock gaps and draws no future motion', () => {
    const clock = pressureClock(times, {})!;
    const plane = pressurePlane([row])!;
    const paths = (r: PressureRow, i: number, history: number) =>
      trailPaths(r, plane, clock, i, history).join('');
    expect(paths(row, 2, 0.5).match(/L/g)).toHaveLength(2);
    expect(paths(row, 3, 0.011).match(/L/g)).toHaveLength(1);
    expect(paths(row, 4, 0.5).match(/L/g)).toHaveLength(3);
    expect(paths({ ...row, y: [0, null, 0, 0.1, 0.2] }, 4, 0.5).match(/L/g)).toHaveLength(1);
    expect(paths({ ...row, x: [0, NaN, 0, 0.1, 0.2] }, 4, 0.5).match(/L/g)).toHaveLength(1);
  });
  it('keeps each source on its own units and refuses conflicting declarations', () => {
    const data = {
      available: true,
      time_s: times,
      traces: { left_force_n: { z: [1, 2, 3, 4, 5] }, measured_left_force_n: { z: [8, 7, 6, 5, 4] } },
    };
    expect(pressureChannel(row, data)?.load[0]).toBe(1);
    expect(pressureChannel({ ...row, dashed: true }, data)?.load[0]).toBe(8);
    expect(pressureChannel(row, { ...data, units: { left_force_n: 'BW' } })?.load[0]).toBeNull();
    expect(pressureChannel(row, { ...data, units: { left_cop_m: 'in' } })).toBeNull();
    expect(pressureChannel({ ...row, y: [0.1] }, data)).toBeNull();
  });
});
