import { expect, it } from 'vitest';
import type { Point } from '../kinematicsDocument';
import { fitPathPlane } from './fit';
import { projectPath, planeSeparation, measurementCsv } from './geometry';

const points: Point[] = [
  [1, 1, 0.2],
  [1, -1, -0.2],
  [-1, -1, 0.2],
  [-1, 1, -0.2],
];
const fit = fitPathPlane(points, 'z');

it('keeps the same scale across views and reveals orthogonal distance exactly edge-on', () => {
  const top = projectPath(points, fit, 'z', 0, 0);
  const edge = projectPath(points, fit, 'z', 0, 90);
  expect(top.radius).toBeCloseTo(Math.sqrt(2.04));
  expect(top.points[0].x).toBeCloseTo(1);
  expect(top.points[0].y).toBeCloseTo(1);
  expect(top.points[0].footY).toBeCloseTo(1);
  expect(edge.radius).toBe(top.radius);
  for (const [i, p] of edge.points.entries()) {
    expect(p.footY).toBeCloseTo(0);
    expect(p.y).toBeCloseTo(fit.distances[i]);
    expect(p.x).toBeCloseTo(points[i][0]);
  }
});
it('rotates the in-plane axes orthonormally even at vertical inclination', () => {
  const side = projectPath(points, fit, 'z', 90, 0);
  expect(side.points[0].x).toBeCloseTo(1);
  expect(side.points[0].y).toBeCloseTo(-1);
  const upright = projectPath(points, fitPathPlane(points, 'y'), 'y', 10, 0);
  for (const p of upright.points) expect(Math.hypot(p.x, p.y)).toBeCloseTo(Math.SQRT2);
});
it('finds the acute plane separation independently of normal signs', () => {
  expect(planeSeparation([1, 0, 0], [-1, 0, 0])).toBeCloseTo(0);
  expect(planeSeparation([1, 0, 0], [0, 0, 1])).toBeCloseTo(90);
  expect(planeSeparation([1, 0, 0], [-0.5, Math.sqrt(0.75), 0])).toBeCloseTo(60);
});
it('exports reproducible units, signed residuals and one-based recorded frame numbers', () => {
  const csv = measurementCsv({ points, fit, start: 5, rate: 100, joint: 9, up: 'z' });
  const [head, ...rows] = csv.trim().split(/\r?\n/);
  expect(head).toContain('frame,time_s,joint_index,up_axis,x_m,y_m,z_m,signed_mm');
  expect(rows.length).toBe(4);
  expect(rows[0].split(',').slice(0, 7)).toEqual(['6', '0.05', '9', 'z', '1', '1', '0.2']);
  expect(Number(rows[1].split(',')[7])).toBeCloseTo(-200);
  expect(head).toContain('nx,ny,nz');
  expect(head).toContain('center_x_m,center_y_m,center_z_m');
});
