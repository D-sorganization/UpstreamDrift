import type { Point } from '../kinematicsDocument';
import { dot, difference, type Fit } from './fit';

function cross(a: Point, b: Point): Point {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Acute dihedral angle between unoriented planes. */
export function planeSeparation(a: Point, b: Point) {
  return (Math.atan2(Math.hypot(...cross(a, b)), Math.abs(dot(a, b))) * 180) / Math.PI;
}

/** Fixed-scale orthographic projection. Tilt from the normal toward the plane. */
export function projectPath(points: Point[], fit: Fit, up: 'y' | 'z', azimuth: number, tilt: number) {
  const horizontal = cross(up === 'z' ? [0, 0, 1] : [0, 1, 0], fit.normal);
  const length = Math.hypot(...horizontal);
  const right: Point =
    length < 1e-12
      ? [1, 0, 0]
      : [horizontal[0] / length, horizontal[1] / length, horizontal[2] / length];
  const vertical = cross(fit.normal, right);
  const a = (azimuth * Math.PI) / 180,
    t = (tilt * Math.PI) / 180;
  const c = Math.cos(a),
    s = Math.sin(a),
    height = Math.cos(t),
    depth = Math.sin(t);
  let radius = 0;
  const projected = points.map((p, i) => {
    const delta = difference(p, fit.center);
    radius = Math.max(radius, Math.hypot(...delta));
    const u = dot(delta, right),
      v = dot(delta, vertical);
    const x = u * c + v * s;
    const footY = (v * c - u * s) * height;
    return { x, footY, y: footY + depth * fit.distances[i] };
  });
  return { radius, height, depth, points: projected };
}

export type Measurement = {
  points: Point[];
  fit: Fit;
  start: number;
  rate: number;
  joint: number;
  up: 'y' | 'z';
};

/** Fixed column names and numeric identifiers avoid evaluating custom marker names in a spreadsheet. */
export function measurementCsv({ points, fit, start, rate, joint, up }: Measurement) {
  const header =
    'frame,time_s,joint_index,up_axis,x_m,y_m,z_m,signed_mm,center_x_m,center_y_m,center_z_m,nx,ny,nz';
  const rows = points.map((p, i) =>
    [
      start + i + 1,
      (start + i) / rate,
      joint,
      up,
      ...p,
      1000 * fit.distances[i],
      ...fit.center,
      ...fit.normal,
    ].join(','),
  );
  return [header, ...rows, ''].join('\r\n');
}
