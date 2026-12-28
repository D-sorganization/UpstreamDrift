import { expect, it } from 'vitest';
import { parseClip, sample } from '../traceSamples';
import { buildChart, nearest, pairRows } from './model';

function clip(offset: number, unit = 'deg') {
  const meta = { unit: 'deg', frame: 'joint', definition: 'flexion' };
  return parseClip({
    provenance: { source: 'test', calibration_id: '1', world_frame: 'z', convention: 'a' },
    events: { impact: 2 },
    times: [0, 0.005, 0.01, 0.02, 0.1].map((t) => offset + t),
    channels: {
      right: { ...meta, values: [4, null, 6, 7, 8] },
      left: { ...meta, unit, values: [11, 12, 13, 14, 15] },
    },
  });
}

const a = clip(0),
  b = clip(9);
const pair = pairRows(a, b, 'impact', 'right', 'left', 100);

it('pairs the same measured row, including missing components and window boundaries', () => {
  const rows = pairRows(a, b, 'impact', 'right', 'left', 10);
  for (const line of rows) {
    expect(line.map((p) => p.index)).toEqual([0, 1, 2, 3]);
    expect(line[1]).toMatchObject({ value: null, other: 12 });
    expect(sample(line, 0)).toMatchObject({ value: 6, other: 13, index: 2 });
    expect(sample(line, 11)).toBeNull();
  }
  expect(() => pairRows(a, b, 'impact', 'left', 'left', 100)).toThrow();
  expect(() => pairRows(a, clip(0, 'rad'), 'impact', 'right', 'left', 100)).toThrow();
  expect(() => pairRows(a, b, 'impact', 'right', 'left', -1)).toThrow();
});

it('breaks paths at either missing axis and excessive time intervals, even after a clock offset', () => {
  const view = buildChart(pair, 10, true)!;
  expect(view.x).toEqual(view.y);
  for (const line of view.lines) {
    expect(line.path.match(/M/g)).toHaveLength(3);
    expect(line.samples).toHaveLength(4);
    expect(line.samples[1].index).toBe(2);
    expect(line.path).not.toMatch(/Infinity|NaN/);
  }
  const swapped = buildChart(pairRows(a, b, 'impact', 'left', 'right', 100), 100, false)!;
  expect(swapped.lines[0].path.match(/M/g)).toHaveLength(2);
  expect(swapped.x).not.toEqual(swapped.y);
  expect(() => buildChart(pair, NaN, true)).toThrow();
});

it('centers constants, hides missing pairs and selects only plotted samples', () => {
  const line = pair[0].map((p) => ({ ...p, value: 1, other: 2 }));
  const view = buildChart([line, line], 10, false)!;
  const [point] = view.lines[0].samples;
  expect(point.x).toBeCloseTo(50);
  expect(point.y).toBeCloseTo(50);
  expect(nearest(view, 50, 50, -5)?.index).toBe(1);
  expect(nearest(view, 50, 50, 0)?.index).toBe(2);
  expect(nearest(view, 0, 0, 0)).toBeNull();
  expect(buildChart([[], [{ ...line[0], other: null }]], 10, false)).toBeNull();
  expect(
    buildChart(
      [
        [
          { ...line[0], value: -1e308 },
          { ...line[1], value: 1e308 },
        ],
        [],
      ],
      10,
      false,
    ),
  ).toBeNull();
});

it('keeps a usable trace when the other is missing and puts direction marks only on connected steps', () => {
  const missing = pair[0].map((p) => ({ ...p, other: null }));
  const line = pair[1].map((p, i) => ({ ...p, value: i, other: 4 - i }));
  const chart = buildChart([missing, line], 20, false)!;
  expect(chart.lines[0].path).toBe('');
  expect(chart.lines[0].arrows).toEqual([]);
  expect(chart.lines[1].arrows.length).toBeGreaterThan(0);
  for (const arrow of chart.lines[1].arrows) {
    expect(arrow.angle).toBeCloseTo(45);
    expect(arrow.x).toBeLessThan(94);
  }
  expect(buildChart([line], 2, true)!.lines[0].arrows).toEqual([]);
});
