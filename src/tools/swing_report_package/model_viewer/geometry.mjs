/** Shapes and rigid-body arithmetic of the 3D model viewer (#18233). */

/** Row-major 3x3 rotation of the quaternion [w, x, y, z] at `o`. */
export function rotation(q, o = 0) {
  const [w, x, y, z] = [q[o], q[o + 1], q[o + 2], q[o + 3]];
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
export const turn = (m, v) => [0, 3, 6].map((r) => m[r] * v[0] + m[r + 1] * v[1] + m[r + 2] * v[2]);
export const multiply = (a, b) => [0, 3, 6].flatMap((r) => [0, 1, 2].map((c) => a[r] * b[c] + a[r + 1] * b[c + 3] + a[r + 2] * b[c + 6]));
const transpose = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];

/** Horizontal way the player faces: the target is on a right-handed player's left. */
export function chest(target, handedness) {
  const sign = handedness === 'left' ? -1 : 1;
  return [target[1] * sign, -target[0] * sign];
}

/** Rotation whose third column is the unit vector `d`. */
export function facing(d) {
  const a = Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  let x = cross(a, d);
  const n = Math.hypot(...x);
  x = x.map((v) => v / n);
  const y = cross(d, x);
  return [x[0], y[0], d[0], x[1], y[1], d[1], x[2], y[2], d[2]];
}

/** Surface of revolution about z from [radius, height] pairs; hard edges repeat a pair. */
export function lathe(profile, sides = 20) {
  const position = [], normal = [], index = [];
  profile.forEach(([r, z], i) => {
    const [r0, z0] = profile[i % 2 ? i - 1 : i], [r1, z1] = profile[i % 2 ? i : i + 1];
    const n = Math.hypot(r1 - r0, z1 - z0) || 1;
    for (let s = 0; s <= sides; s++) {
      const a = (2 * Math.PI * s) / sides, c = Math.cos(a), d = Math.sin(a);
      position.push(r * c, r * d, z);
      normal.push(((z1 - z0) / n) * c, ((z1 - z0) / n) * d, (r0 - r1) / n);
      if (i % 2 && s < sides) {
        const k = i * (sides + 1) + s, j = k - sides - 1;
        index.push(j, j + 1, k, k, j + 1, k + 1);
      }
    }
  });
  return { position, normal, index };
}

export function sphere(rings = 14, sides = 20) {
  const position = [], index = [];
  for (let i = 0; i <= rings; i++) {
    for (let s = 0; s <= sides; s++) {
      const p = (Math.PI * i) / rings, a = (2 * Math.PI * s) / sides;
      position.push(Math.sin(p) * Math.cos(a), Math.sin(p) * Math.sin(a), -Math.cos(p));
      if (i < rings && s < sides) {
        const k = i * (sides + 1) + s, j = k + sides + 1;
        index.push(k, k + 1, j, j, k + 1, j + 1);
      }
    }
  }
  return { position, normal: position.slice(), index };
}

/** Outward unit normals of a triangle mesh, weighted by area. */
export function normals(position, index) {
  const out = new Float32Array(position.length);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [index[f] * 3, index[f + 1] * 3, index[f + 2] * 3];
    const u = [0, 1, 2].map((k) => position[b + k] - position[a + k]);
    const v = [0, 1, 2].map((k) => position[c + k] - position[a + k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const i of [a, b, c]) for (let k = 0; k < 3; k++) out[i + k] += n[k];
  }
  for (let i = 0; i < out.length; i += 3) {
    const n = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
    for (let k = 0; k < 3; k++) out[i + k] /= n;
  }
  return out;
}

/** Linear blend skinning: each vertex follows its bodies away from the bind pose. */
export function skinner({ vertices, body, weight, bindPos, bindQuat }) {
  const per = body.length / (vertices.length / 3);
  const back = Array.from({ length: bindPos.length / 3 }, (_, b) => transpose(rotation(bindQuat, b * 4)));
  return (pos, quat, frame, out) => {
    const move = back.map((inverse, b) => {
      const m = multiply(rotation(quat, (frame * back.length + b) * 4), inverse);
      const o = (frame * back.length + b) * 3, s = turn(m, [0, 1, 2].map((k) => bindPos[b * 3 + k]));
      return [...m, pos[o] - s[0], pos[o + 1] - s[1], pos[o + 2] - s[2]];
    });
    for (let i = 0, v = 0; v < vertices.length; i++, v += 3) {
      const x = vertices[v], y = vertices[v + 1], z = vertices[v + 2];
      let a = 0, b = 0, c = 0;
      for (let k = i * per; k < (i + 1) * per; k++) {
        const w = weight[k], m = move[body[k]];
        if (!w) continue;
        a += w * (m[0] * x + m[1] * y + m[2] * z + m[9]);
        b += w * (m[3] * x + m[4] * y + m[5] * z + m[10]);
        c += w * (m[6] * x + m[7] * y + m[8] * z + m[11]);
      }
      out[v] = a; out[v + 1] = b; out[v + 2] = c;
    }
    return out;
  };
}
