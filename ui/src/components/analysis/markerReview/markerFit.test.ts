import { expect, it } from 'vitest';
import { markerFit, project } from './markerFit';

const joint = (name: string, position: number[]) => ({ name, position, confidence: 1, parent: null });
const target = (name: string, position: number[], valid = true) => ({ name, position, valid });
const joints = [
  joint('hip', [0.003, -0.004, 0]),
  joint('hand', [0, 0, 0.012]),
  joint('head', [1, 0, 2]),
];
const targets = [target('hand', [0, 0, 0]), target('head', [0, 0, 0], false), target('hip', [0, 0, 0])];

it('joins by name, ranks 3D distances and computes RMS over valid pairs only', () => {
  const { pairs, rms } = markerFit(joints, targets);
  expect(pairs.map((p) => p.name)).toEqual(['hand', 'hip']);
  expect(pairs[1].delta).toEqual([0.003, -0.004, 0]);
  expect(pairs[1].distance).toBeCloseTo(0.005, 8);
  expect(rms).toBeCloseTo(Math.sqrt((0.005 ** 2 + 0.012 ** 2) / 2), 9);
});

it('keeps a real zero error separate from no comparable markers', () => {
  expect(markerFit(joints, []).rms).toBeNull();
  expect(markerFit(joints, [target('hip', joints[0].position)]).rms).toBe(0);
  expect(markerFit([], targets).pairs).toEqual([]);
});
it('excludes ambiguous names, missing axes and non-finite values', () => {
  expect(markerFit([...joints, joints[1]], [...targets, targets[2]]).pairs).toHaveLength(0);
  for (const bad of [
    [0, 0],
    [0, Infinity, 1],
    [NaN, 0, 0],
    [1e308, 0, 0],
    [0, 1, 2, 3],
  ]) {
    expect(markerFit(joints, [target('hand', bad)]).pairs).toEqual([]);
    expect(markerFit([joint('hip', bad)], targets).pairs).toEqual([]);
  }
  expect(markerFit([joint('', [0, 0, 0])], [target('', [0, 0, 0])]).pairs).toEqual([]);
});

it('uses orthographic planes with equal physical scale and positive vertical axis up', () => {
  const { pairs } = markerFit([joint('hip', [1, 1, 0])], [target('hip', [0, 0, 0])]);
  const view = project(pairs, 'XY');
  const a = view.point([0, 0, 0]);
  const b = view.point([1, 1, 1]);
  expect(b[0] - a[0]).toBeGreaterThan(0);
  expect(b[0] - a[0]).toBeCloseTo(a[1] - b[1]);
  expect(view.point([0, 0, 1])).toEqual(a);
  const xz = project(pairs, 'XZ');
  expect(xz.point([0, 1, 0])).toEqual(xz.point([0, 0, 0]));
  expect(project(pairs, 'YZ').point([0, 0, 1])[1]).toBeLessThan(a[1]);
  expect(() => project([], 'XY')).toThrow(RangeError);
});
it('retains a finite projection for an exact coincidence', () => {
  const { pairs } = markerFit([joint('m', [2, 3, 4])], [target('m', [2, 3, 4])]);
  expect(project(pairs, 'XZ').point(pairs[0].model).every(Number.isFinite)).toBe(true);
});
