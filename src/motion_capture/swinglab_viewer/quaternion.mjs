/** Unit quaternions stored as [w, x, y, z] (#17961). */

/** Rotate vector `v` by unit quaternion `q`. */
export function quatRotate(q, v) {
  const [w, x, y, z] = q, [a, b, c] = v;
  const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
  return [a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx];
}

/** Unit eigenvector of the largest eigenvalue of a symmetric 4x4 matrix (cyclic Jacobi). */
export function dominantEigenvector(symmetric) {
  const a = symmetric.map((row) => [...row]), v = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => Number(i === j)));
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0, scale = 0;
    for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) { scale += a[p][q] ** 2; if (p !== q) off += a[p][q] ** 2; }
    if (off <= 1e-30 * scale) break;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (theta < 0 ? -1 : 1) / (Math.abs(theta) + Math.hypot(theta, 1)), c = 1 / Math.hypot(t, 1), s = t * c;
      for (let k = 0; k < 4; k++) [a[k][p], a[k][q]] = [c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]];
      for (let k = 0; k < 4; k++) [a[p][k], a[q][k]] = [c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]];
      for (let k = 0; k < 4; k++) [v[k][p], v[k][q]] = [c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]];
    }
  }
  const best = [0, 1, 2, 3].reduce((top, i) => (a[i][i] > a[top][top] ? i : top), 0);
  return v.map((row) => row[best]);
}
