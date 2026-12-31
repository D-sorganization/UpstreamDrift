import { describe, expect, it } from 'vitest';
import {
  angleCsv,
  angleName,
  angleSeries,
  atTime,
  channels,
  difference,
  formatAngle,
  guideBand,
  type Reading,
} from './series';

const frame = (timestamp: number, joint_angles: Record<string, number>): Reading => ({
  timestamp,
  confidence: 0.875,
  joint_angles,
});
const series = [
  frame(0, { knee: 0 }),
  frame(0.04, { knee: Math.PI / 2 }),
  frame(0.08, { elbow: Math.PI }),
  frame(0.12, { knee: Math.PI }),
  frame(0.31, { knee: Math.PI / 4 }),
];

describe('detector angle comparison', () => {
  it('keeps the original time and angle, breaks missing data and gaps over 100 ms', () => {
    const path = angleSeries(series, 'knee');
    expect(path.map((run) => run.map((p) => p.index))).toEqual([[0, 1], [3], [4]]);
    expect(path[0][1]).toMatchObject({ time: 0.04, rad: Math.PI / 2 });
    expect(angleSeries([frame(0.1, { knee: 1 }), frame(0.2, { knee: 2 })], 'knee')).toHaveLength(1);
  });
  it('uses all valid observations even when the first pose lacks a channel', () => {
    expect(channels(series)).toEqual(['knee', 'elbow']);
    expect(channels([frame(0, { a: NaN, b: Infinity }), frame(0.3, { a: 0 })])).toEqual(['a']);
    expect(channels([])).toEqual([]);
  });
  it('never draws across invalid or duplicate times', () => {
    for (const t of [-1, 0, NaN, Infinity])
      expect(channels([series[0], frame(t, { knee: 2 })])).toEqual([]);
  });
  it('reports signed changes and withholds a delta when either reading is missing', () => {
    expect(difference(series, 'knee', 1, 3)).toBeCloseTo(-Math.PI / 2);
    expect(difference(series, 'knee', 1, 2)).toBeNull();
    expect(difference(series, 'knee', 2, 3)).toBeNull();
    expect(difference(series, 'knee', 0, 0)).toBe(0);
    expect(formatAngle(-Math.PI / 2, 'deg')).toBe('−90.0°');
    expect(formatAngle(null, 'rad')).toBe('—');
    expect(formatAngle(Math.PI, 'rad')).toBe('3.142 rad');
  });
  it('names the convention rather than implying a measured axial rotation', () => {
    expect(angleName('right_knee_flexion')).toBe('Right knee angle');
    expect(angleName('trunk_rotation')).toBe('Shoulder–hip line angle');
  });
  it('seeks using elapsed time, including a tie and a single observation', () => {
    expect(atTime(series, 0.11)).toBe(3);
    expect(atTime(series, 0.02)).toBe(0);
    expect(atTime(series, 1)).toBe(4);
    expect(atTime([series[0]], 3)).toBe(0);
  });
  it('validates a coach guide without silently swapping or clamping values', () => {
    expect(guideBand('30', '150')?.[0]).toBeCloseTo(Math.PI / 6);
    for (const [lo, hi] of [
      ['', '140'],
      ['0', ''],
      ['65', '60'],
      ['5', '5'],
      ['0', '181'],
      ['-1', '0'],
      ['q', '90'],
    ])
      expect(guideBand(lo, hi)).toBeNull();
  });
  it('exports selected channels with units, original times, pin, reference deltas and gaps', () => {
    const csv = angleCsv(series, ['knee'], 'deg', 1).trim().split(/\r?\n/);
    expect(csv[0]).toBe('time_s,frame_confidence,is_pin,knee_deg,knee_change_deg');
    expect(csv[1]).toBe('0,0.875,0,0,-90');
    expect(csv[2]).toBe('0.04,0.875,1,90,0');
    expect(csv[3]).toBe('0.08,0.875,0,,');
    expect(csv).toHaveLength(6);
    expect(angleCsv(series, ['elbow'], 'rad', 0)).toContain('0.08,0.875,0,3.141592653589793,');
    expect(angleCsv(series, ['=SUM(1,1)'], 'rad', 0)).not.toContain('=SUM');
  });
});

it('keeps the coach’s selected column order, deduplicates headings and omits invalid confidence', () => {
  const rows = [{ ...series[0], confidence: -1 }, ...series.slice(1)];
  const csv = angleCsv(rows, ['elbow', 'knee', 'elbow'], 'deg', 1).split('\r\n');
  expect(csv[0]).toBe(
    'time_s,frame_confidence,is_pin,elbow_deg,elbow_change_deg,knee_deg,knee_change_deg',
  );
  expect(csv[1]).toBe('0,,0,,,0,-90');
});
