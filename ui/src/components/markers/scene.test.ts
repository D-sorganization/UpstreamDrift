import { it, expect } from 'vitest';
import { focus, project, scene } from './scene';
import body from './body.json';

function point(name: string, position: number[], confidence = 1, parent: string | null = null) {
  return { name, position, confidence, parent };
}
const observed = [point('base', [10, 3, 2]), point('tip', [12, 4, 2], 0.7, 'base')];
const missing = point('void', [0, 0, 0], 0, 'tip');

it('fits a displaced frame uniformly, with space for the markers', () => {
  const fit = focus(scene([...observed, missing], 'xy', 0, false).points)!;
  expect(fit.center).toEqual([11, 3.5, 2]);
  expect(fit.radius).toBeCloseTo(Math.sqrt(1.25));
  const [x, y] = project(observed[1].position, fit);
  expect(x / y).toBeCloseTo(2);
  expect(x).toBeGreaterThan(0.6);
  expect(x).toBeLessThan(0.9);
  expect(project([11, 3.5], fit)).toEqual([0, 0]);
  expect(project([1, 2], null)).toEqual([1, 2]);
});
it('fits the origin when observed, handles planar and coincident data and defers empty focus', () => {
  expect(focus([])).toBeNull();
  const fit = focus(scene([point('a', [0, 0]), point('b', [0, 0])], 'xy', 0, false).points)!;
  expect(fit.radius).toBeGreaterThan(0);
  expect(project([0, 0], fit)).toEqual([0, 0]);
});
it('rejects missing or nonfinite points and breaks edges without deleting raw observations', () => {
  const data = [
    ...observed,
    missing,
    point('bad', [NaN, 2]),
    point('short', [1]),
    point('bad score', [0, 0], 2),
  ];
  const frame = scene(data, 'xy', 0.7, false);
  expect(frame.points.map((p) => p.name)).toEqual(['base', 'tip']);
  expect(frame.edges).toHaveLength(1);
  expect(frame.edges[0].confidence).toBe(0.7);
  expect(scene(data, 'xy', 0.71, false).edges).toEqual([]);
  expect(data[1].position).toEqual([12, 4, 2]);
  expect(() => scene(data, 'xy', NaN, false)).toThrow();
});
it('uses right handed axis rotations without modifying the raw samples', () => {
  expect(scene(observed, 'xz', 0, false).points[0].position).toEqual([10, 2, -3]);
  expect(scene(observed, 'zy', 0, false).points[0].position).toEqual([2, 3, -10]);
  expect(observed[0].position).toEqual([10, 3, 2]);
});
it('offers the opt-in body only for the complete label set, retaining gaps', () => {
  const names = [...new Set(body.flatMap(([a, b]) => [a, b]))];
  const points = names.map((n) => point(n, [0, 1, 2]));
  const extra = point('Prop', [20, 20, 20]);
  expect(scene([...points, extra], 'xy', 0, false).points.length).toBe(names.length + 1);
  const golf = scene([...points, extra], 'xy', 0, true);
  expect(golf.points).toHaveLength(28);
  expect(golf.edges).toHaveLength(26);
  points[0].confidence = 0;
  expect(scene(points, 'xy', 0, true).edges.length).toBeLessThan(26);
  expect(scene(points.slice(1), 'xy', 0, true).available).toBe(false);
  expect(scene([...points, points[1]], 'xy', 0, true).available).toBe(false);
});

it('encodes left and right markers separately even beside an occlusion', () => {
  const names = [...new Set(body.flatMap(([a, b]) => [a, b]))];
  const data = names.map((name) => point(name, [1, 1, 1], name === 'RShoulderTop' ? 0 : 1));
  const colors = new Map(scene(data, 'xy', 0, true).points.map((p) => [p.name, p.color]));
  expect(colors.get('RShoulderBack')).toBeDefined();
  expect(colors.get('RShoulderBack')).not.toEqual(colors.get('LShoulderBack'));
});
