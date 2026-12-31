import type { Point } from '../kinematicsDocument';

/** All distances are metres. peak is the zero-based offset of the largest absolute residual. */
export type Fit = {
  center: Point;
  normal: Point;
  inclination: number;
  distances: number[];
  rms: number;
  peak: number;
};

export function dot(a: Point, b: Point) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function difference(a: Point, b: Point): Point {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function rotateColumns(rows: Point[], i: number, j: number, c: number, s: number) {
  for (const p of rows) {
    const x = p[i],
      y = p[j];
    p[i] = c * x - s * y;
    p[j] = s * x + c * y;
  }
}

/** One-sided Jacobi SVD on the three centered columns, retaining the right vectors.
 * Rotating the columns directly avoids squaring the condition number near a line. */
function principalNormal(offsets: Point[]): Point {
  const basis: Point[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  let scale = 0;
  for (const p of offsets) scale = Math.max(scale, Math.hypot(...p));
  if (!Number.isFinite(scale)) throw new Error('Position range is too large.');
  if (!scale) throw new Error('This point is stationary in the selected range.');
  const rows: Point[] = offsets.map(([x, y, z]) => [x / scale, y / scale, z / scale]);
  const pairs = [
    [0, 1],
    [0, 2],
    [1, 2],
  ];
  for (let sweep = 0; sweep < 20; sweep++) {
    let changed = false;
    for (const [i, j] of pairs) {
      let a = 0,
        b = 0,
        d = 0;
      for (const p of rows) {
        a += p[i] * p[i];
        b += p[i] * p[j];
        d += p[j] * p[j];
      }
      if (Math.abs(b) <= 1e-14 * Math.sqrt(a * d)) continue;
      const angle = 0.5 * Math.atan2(2 * b, d - a);
      const c = Math.cos(angle),
        s = Math.sin(angle);
      rotateColumns(rows, i, j, c, s);
      rotateColumns(basis, i, j, c, s);
      changed = true;
    }
    if (!changed) {
      const spectrum = [0, 1, 2]
        .map((i) => ({ i, value: Math.sqrt(rows.reduce((total, p) => total + p[i] ** 2, 0)) }))
        .sort((a, b) => a.value - b.value);
      const [low, mid, high] = spectrum;
      const tolerance = high.value * 1e-8;
      if (mid.value <= tolerance) throw new Error('The path follows a line. Select a wider arc.');
      if (mid.value - low.value <= tolerance) throw new Error('There is no unique plane for this path.');
      return [basis[0][low.i], basis[1][low.i], basis[2][low.i]];
    }
  }
  throw new Error('Plane fit did not converge. Select another interval.');
}

/** Match swing_plane_analysis.fit_plane. Orient toward up and resolve vertical ties
 * by making the largest horizontal component positive for reproducible distances. */
export function fitPathPlane(points: Point[], up: 'y' | 'z'): Fit {
  if (points.length < 3) throw new Error('Choose at least three recorded frames.');
  if (points.some((p) => p.length !== 3 || !p.every(Number.isFinite)))
    throw new Error('Expected finite 3D positions.');
  const center: Point = [...points[0]];
  points.forEach((p, i) => {
    for (let j = 0; j < 3; j++) center[j] += (p[j] - center[j]) / (i + 1);
  });
  const offsets = points.map((p) => difference(p, center));
  const normal = principalNormal(offsets);
  const vertical = up === 'y' ? 1 : 2;
  const dominant = normal.reduce((k, v, i) => (Math.abs(v) > Math.abs(normal[k]) ? i : k), 0);
  const orientation = Math.abs(normal[vertical]) < 1e-12 ? dominant : vertical;
  const length = Math.hypot(...normal) * (normal[orientation] < 0 ? -1 : 1);
  for (let j = 0; j < 3; j++) normal[j] /= length;
  const inclination = (Math.acos(Math.min(1, Math.abs(normal[vertical]))) * 180) / Math.PI;
  const distances = offsets.map((p) => dot(p, normal));
  const rms = Math.sqrt(distances.reduce((sum, d) => sum + d * d, 0) / points.length);
  if (!Number.isFinite(rms) || offsets.some((v) => v.some((x) => !Number.isFinite(x * 1000))))
    throw new Error('Position range is too large.');
  const peak = distances.reduce((k, d, i) => (Math.abs(d) > Math.abs(distances[k]) ? i : k), 0);
  return { center, normal, distances, rms, peak, inclination };
}
