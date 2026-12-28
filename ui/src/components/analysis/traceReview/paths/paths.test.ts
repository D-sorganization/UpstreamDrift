import { expect, it } from 'vitest';
import { parseClip, stepTime } from '../traceSamples';
import {
  recent,
  pathOptions,
  buildTracks,
  currentPoint,
  trail,
  project,
  viewRadius,
} from './paths';

const meta = { world_frame: 'Y up', convention: 'SI', calibration_id: 'session', source: 'bench' };
const path = {
  frame: 'world',
  unit: 'm',
  definition: 'Origin',
  values: [
    [0, 0, 0],
    [1, 2, 3],
    [1, null, 4],
    [1.2, 2.1, 3.3],
  ],
};
const raw = {
  times: [10, 10.01, 10.02, 10.03],
  provenance: meta,
  events: { strike: 1, other: 2 },
  channels: { p: path },
};
const a = parseClip(raw);
const b = parseClip({
  ...raw,
  times: [7, 7.005, 7.015, 7.025],
  channels: {
    p: {
      ...path,
      values: [
        [2, 2, 2],
        [3, 2, 2],
        [4, 2, 2],
        [4, 2, 3],
      ],
    },
  },
});
const changed = (p: object) => parseClip({ ...raw, channels: { p: { ...path, ...p } } });

it('keeps world xyz metre channels separate from scalar comparisons', () => {
  expect(a.channels.size).toBe(0);
  expect(pathOptions(a, b)).toEqual(['p']);
  for (const bad of [
    { frame: 'segment_local' },
    { definition: 'Wrist' },
    { unit: 'rad/s' },
    { values: path.values.map(() => [1, 2]) },
    { values: path.values.map(() => [1, 2, Infinity]) },
  ]) {
    expect(pathOptions(a, changed(bad))).toEqual([]);
  }
  for (const key of ['world_frame', 'convention'])
    expect(
      pathOptions(a, parseClip({ ...raw, provenance: { ...meta, [key]: 'unknown' } })),
    ).toEqual([]);
});
it('uses the measured event of each clip as the origin and drops partial XYZ rows', () => {
  const [left, right] = buildTracks(a, b, 'p', 'strike', 100);
  expect(left[0]).toMatchObject({ index: 0, xyz: [-1, -2, -3] });
  expect(left[0].ms).toBeCloseTo(-10);
  expect(right[0].xyz).toEqual([-1, 0, 0]);
  expect(right[0].ms).toBeCloseTo(-5);
  expect(left[2].xyz).toBeNull();
  expect(right[1].ms).toBe(0);
  expect(right[1].xyz).toEqual([0, 0, 0]);
  expect(buildTracks(a, b, 'p', 'strike', 6)[0].map((p) => p.index)).toEqual([1]);
  expect(() => buildTracks(a, b, 'p', 'other', 50)).toThrow(/event position/i);
  expect(() => buildTracks(a, b, 'p', 'unknown', 50)).toThrow(/event/i);
  expect(() => buildTracks(a, b, 'unknown', 'strike', 50)).toThrow(/channel/i);
  expect(() => buildTracks(a, b, 'p', 'strike', -1)).toThrow(/window/i);
});
it('uses the last actual observation, never the next, outside the clip or through a gap', () => {
  const [line] = buildTracks(a, b, 'p', 'strike', 100);
  expect(currentPoint(line, -11, 12)).toBeNull();
  expect(currentPoint(line, 5, 12)?.index).toBe(1);
  expect(currentPoint(line, 8, 5)).toBeNull();
  expect(currentPoint(line, 10, 12)?.xyz).toBeNull();
  expect(currentPoint(line, 17, 12)?.xyz).toBeNull();
  expect(currentPoint(line, 20, 12)?.index).toBe(3);
  expect(currentPoint(line, 21, 12)).toBeNull();
  expect(stepTime(line, 0, -1)).toBeCloseTo(-10);
  expect(stepTime(line, 0, 1)).toBeCloseTo(10);
  expect(stepTime(line, 10, 1)).toBeCloseTo(20);
});
it('breaks a stroke at missing or widely separated samples and uses equal projection scales', () => {
  const tracks = buildTracks(a, b, 'p', 'strike', 100);
  const [line, other] = tracks;
  expect(project([1, -2, 3], 'XZ')).toEqual([1, 3]);
  expect(project([1, -2, 3], 'ZY')).toEqual([3, -2]);
  const radius = viewRadius(tracks, 'XY');
  expect(radius).toBeGreaterThanOrEqual(2);
  expect(trail(line, 'XY', radius, 12).match(/M/g) ?? []).toHaveLength(2);
  expect(trail(other, 'XY', radius, 6).match(/M/g) ?? []).toHaveLength(3);
  expect(trail(other, 'XY', radius, 6)).not.toMatch(/NaN|Infinity/);
  expect(viewRadius(buildTracks(a, b, 'p', 'strike', 1), 'XY')).toBeGreaterThan(0);
});

it('declines clocks that collapse at nanosecond resolution and unsafe displacements', () => {
  const fast = parseClip({ ...raw, times: [0, 1e-12, 1, 2] });
  expect(() => buildTracks(a, fast, 'p', 'strike', 100)).toThrow(/clock/i);
  const large = changed({
    values: [
      [1e308, 0, 0],
      [-1e308, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ],
  });
  expect(() => buildTracks(a, large, 'p', 'strike', 100)).toThrow(/displacement/i);
});

it('limits a moving tail to recent measured points since the last gap', () => {
  const [aLine, bLine] = buildTracks(a, b, 'p', 'strike', 100);
  expect(recent(aLine, 20, 12, 40).map((t) => t.index)).toEqual([3]);
  expect(recent(aLine, 10, 12, 40)).toEqual([]);
  expect(recent(bLine, 20, 12, 40).map((t) => t.index)).toEqual([0, 1, 2, 3]);
  expect(recent(bLine, 20, 6, 40).map((t) => t.index)).toEqual([3]);
  expect(recent(bLine, 20, 12, 8).map((t) => t.index)).toEqual([3]);
  expect(recent(bLine, 20, 12, 0)).toEqual([]);
  const dense = Array.from({ length: 500 }, (_, i) => ({ ...bLine[1], ms: i / 10 }));
  expect(recent(dense, 49.9, 12, 100)).toHaveLength(48);
});

it('keeps the maximum gap inclusive at nanosecond precision', () => {
  const line = [4.1, 16.1, 28.100001].map((ms, index) => ({
    ms,
    index,
    value: Math.sqrt(3),
    xyz: [1, 1, 1] as const,
  }));
  expect(trail(line, 'XY', 1, 12).match(/M/g)).toHaveLength(2);
  expect(recent(line, 16.1, 12, 12)).toHaveLength(2);
  expect(currentPoint(line, 28.1, 12)?.index).toBe(1);
});

it('carries the full displacement as the scalar clock value and preserves missing readings', () => {
  const [line] = buildTracks(a, b, 'p', 'strike', 100);
  expect(line[0].value).toBeCloseTo(Math.sqrt(14));
  expect(line[1].value).toBe(0);
  expect(line[2].value).toBeNull();
});
