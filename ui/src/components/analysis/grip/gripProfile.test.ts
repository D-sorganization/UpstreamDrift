import { describe, expect, it } from 'vitest';
import type { GripWrenchResponse } from '@/api/gripWrench';
import { componentClock, componentPlot } from './gripProfile';

const trace = { x: [3, null, -3], y: [4, null, 4], z: [0, null, 0], magnitude: [5, null, 5] };
const data: GripWrenchResponse = {
  available: true,
  time_s: [4, 4.01, 4.05],
  events: { impact: 4.009 },
  split_method: 'mixed',
  units: { couple_nm: 'N*m' },
  traces: { couple_nm: trace },
};

describe('grip component clock', () => {
  it('retains elapsed time and places impact between samples', () => {
    const clock = componentClock(data)!;
    expect(clock.fraction(4.01)).toBeCloseTo(0.2);
    expect(clock.nearest(0.36)).toBe(1);
    expect(clock.nearest(0.9)).toBe(2);
    expect(clock.impactFraction).toBeCloseTo(0.18);
    expect(clock.startIndex).toBe(1);
  });

  it('centres a single observation and ignores an out-of-range event', () => {
    const clock = componentClock({ ...data, time_s: [4.01] })!;
    expect(clock.fraction(4.01)).toBe(0.5);
    expect(clock.nearest(0.9)).toBe(0);
    expect(clock.impactFraction).toBeNull();
    expect(clock.startIndex).toBe(0);
  });

  it.each([[], [0, NaN], [1, 1], [2, 1], [-1e308, 1e308]])(
    'rejects invalid times %j',
    (...times) => {
      expect(componentClock({ ...data, time_s: times })).toBeNull();
    },
  );
});

describe('signed grip components', () => {
  const clock = componentClock(data)!;

  it('puts opposite signs on either side of zero on one scale and displays isolated values', () => {
    const plot = componentPlot(data, clock, 'couple_nm')!;
    expect(plot.limit).toBe(4);
    expect(plot.rows.map((r) => r.values[2])).toEqual([-3, 4, 0]);
    expect(plot.rows[0].path.match(/M/g)).toHaveLength(2);
    expect(plot.rows[0].path.match(/l0 0/g)).toHaveLength(2);
    expect(plot.rows[0].path).not.toContain('L');
    expect(plot.rows[0].path).not.toMatch(/NaN|Infinity/);
  });

  it('distinguishes a vanishing load from an unreported one', () => {
    const zero = [0, 0, 0];
    const traces = { net_force_n: { x: zero, y: zero, z: zero } };
    expect(componentPlot({ ...data, traces }, clock, 'net_force_n')?.limit).toBeGreaterThan(0);
    expect(componentPlot(data, clock, 'couple_local_nm')).toBeNull();
  });

  it.each([{ x: [0] }, { y: [1, 0, NaN] }, { z: [0, Infinity, 2] }])(
    'withholds malformed vectors',
    (change) => {
      const traces = { couple_nm: { ...trace, ...change } };
      expect(componentPlot({ ...data, traces }, clock, 'couple_nm')).toBeNull();
    },
  );

  it('withholds results with conflicting units', () => {
    const units = { couple_nm: 'N' };
    expect(componentPlot({ ...data, units }, clock, 'couple_nm')).toBeNull();
  });
});
