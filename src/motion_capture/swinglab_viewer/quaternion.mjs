/** Unit quaternions stored as [w, x, y, z] (#17961). */

const MAX_JACOBI_SWEEPS = 50;
const isFiniteTuple = (v, n) => Boolean(v && v.length === n && Array.from(v).every(Number.isFinite));

/** Rotate vector `v` by unit quaternion `q`. */
export function quatRotate(q, v) {
  if (!isFiniteTuple(q, 4) || !isFiniteTuple(v, 3)) throw new RangeError('quatRotate expects a finite quaternion and 3D vector.');
  const [w, x, y, z] = q, [a, b, c] = v;
  const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
  return [a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx];
}

export const quatMultiply = ([a, b, c, d], [w, x, y, z]) => [
  a * w - b * x - c * y - d * z, a * x + b * w + c * z - d * y, a * y - b * z + c * w + d * x, a * z + b * y - c * x + d * w,
];
export const quatConjugate = ([w, x, y, z]) => [w, -x, -y, -z];

export function assertFiniteNumber(value) {
  if (typeof value !== 'number') throw new TypeError('Expected a number');
  if (!Number.isFinite(value)) throw new RangeError('Expected a finite number');
}
export function assertVec(v, size = 3) {
  if (!(Array.isArray(v) || ArrayBuffer.isView(v)) || v.length !== size) throw new TypeError(`Expected ${size} components`);
  for (const value of v) assertFiniteNumber(value);
}
export function unitQuat(q) {
  assertVec(q, 4);
  const length = Math.hypot(...q);
  if (length <= 1e-6 || !Number.isFinite(length)) throw new RangeError('Invalid quaternion norm');
  return Array.from(q, (v) => v / length);
}

/** Rotation vector (radians) of the shorter turn that `q` describes. */
export function quatLog(q) {
  q = unitQuat(q);
  const sign = q.find((v) => v !== 0) < 0 ? -1 : 1, sine = Math.hypot(q[1], q[2], q[3]), angle = 2 * Math.atan2(sine, sign * q[0]);
  const scale = sine < 1e-9 ? 2 : angle / sine;
  return [1, 2, 3].map((k) => sign * scale * q[k] || 0);
}
export function quatExp(v) {
  assertVec(v);
  const angle = Math.hypot(...v), scale = angle < 1e-9 ? 0.5 : Math.sin(angle / 2) / angle;
  assertFiniteNumber(angle);
  return [Math.cos(angle / 2), scale * v[0], scale * v[1], scale * v[2]];
}

/** Unit eigenvector of the largest eigenvalue of a non-zero symmetric 4x4 matrix (cyclic Jacobi). */
export function dominantEigenvector(symmetric) {
  if (!Array.isArray(symmetric) || symmetric.length !== 4 || !symmetric.every((row) => isFiniteTuple(row, 4))) {
    throw new RangeError('Expected a finite 4x4 symmetric matrix.');
  }
  let maxAbs = 0;
  for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) maxAbs = Math.max(maxAbs, Math.abs(symmetric[p][q]));
  if (!(maxAbs > 0)) throw new RangeError('Symmetric 4x4 matrix must be non-zero.');
  for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) {
    if (Math.abs(symmetric[p][q] - symmetric[q][p]) > 1e-9 * maxAbs) throw new RangeError('Matrix must be symmetric.');
  }
  const a = symmetric.map((row) => Array.from(row, (val) => val / maxAbs));
  const v = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => Number(i === j)));
  let converged = false;
  for (let sweep = 0; sweep < MAX_JACOBI_SWEEPS; sweep++) {
    let off = 0, scale = 0;
    for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) { scale += a[p][q] ** 2; if (p !== q) off += a[p][q] ** 2; }
    if (off <= 1e-30 * scale) { converged = true; break; }
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) {
      const apq = a[p][q];
      if (apq === 0) continue;
      const diff = a[q][q] - a[p][p];
      const t = Math.abs(apq) < 1e-15 * Math.abs(diff)
        ? apq / diff
        : ((diff / (2 * apq) < 0 ? -1 : 1) / (Math.abs(diff / (2 * apq)) + Math.hypot(diff / (2 * apq), 1)));
      const c = 1 / Math.hypot(t, 1), s = t * c;
      for (let k = 0; k < 4; k++) [a[k][p], a[k][q]] = [c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]];
      for (let k = 0; k < 4; k++) [a[p][k], a[q][k]] = [c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]];
      for (let k = 0; k < 4; k++) [v[k][p], v[k][q]] = [c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]];
    }
  }
  if (!converged) throw new Error('Jacobi eigensolver did not converge.');
  const best = [0, 1, 2, 3].reduce((top, i) => (a[i][i] > a[top][top] ? i : top), 0);
  const vec = v.map((row) => row[best]), norm = Math.hypot(...vec);
  if (!(Number.isFinite(norm) && norm > 0) || !vec.every(Number.isFinite)) throw new Error('Eigensolver produced a non-finite eigenvector.');
  return vec.map((c) => c / norm);
}
