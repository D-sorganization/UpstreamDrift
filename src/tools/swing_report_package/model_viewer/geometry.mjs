/** Shapes and rigid-body arithmetic of the 3D model viewer (#18233).
 * Each function refuses, with a RangeError, input it would answer wrongly. */

/** How far a unit vector built here may be from length one. */
const UNIT_SLACK = 1e-6;
/** What `scene.py` admits for quaternions and skin weights, plus float32 rounding. */
const SCENE_SLACK = 1.001e-3;
const ensure = (ok, message) => { if (!ok) throw new RangeError(message); };
const finite = (values) => values != null && Number.isFinite(values.length) && [...values].every(Number.isFinite);

/** Row-major 3x3 rotation of the quaternion [w, x, y, z] at `o`. */
export function rotation(q, o = 0) {
  const length = Math.hypot(q[o], q[o + 1], q[o + 2], q[o + 3]);
  ensure(Math.abs(length - 1) <= SCENE_SLACK, `rotation: no unit quaternion at offset ${o}`);
  const [w, x, y, z] = [q[o] / length, q[o + 1] / length, q[o + 2] / length, q[o + 3] / length];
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
  ensure(target != null && target.length >= 2 && Number.isFinite(target[0]) && Number.isFinite(target[1]) && (target[0] !== 0 || target[1] !== 0), `chest: target must be a finite, non-zero direction, not [${target}]`);
  ensure(handedness === 'left' || handedness === 'right', `chest: handedness must be left or right, not ${handedness}`);
  const sign = handedness === 'left' ? -1 : 1;
  return [target[1] * sign, -target[0] * sign];
}

/** Rotation whose third column is the unit vector `d`. */
export function facing(d) {
  ensure(Math.abs(Math.hypot(...d) - 1) <= UNIT_SLACK, `facing: d must be a unit vector, not [${d}]`);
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
  ensure(Number.isInteger(sides) && sides >= 3, `lathe: sides must be a whole number of at least three, not ${sides}`);
  ensure(profile != null && profile.length > 0 && profile.length % 2 === 0, 'lathe: the profile must hold pairs of [radius, height] points');
  ensure([...profile].every((p) => p != null && p.length === 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && p[0] >= 0), 'lathe: every profile point must be a finite [radius >= 0, height] pair');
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
  ensure(Number.isInteger(rings) && rings >= 2, `sphere: rings must be a whole number of at least two, not ${rings}`);
  ensure(Number.isInteger(sides) && sides >= 3, `sphere: sides must be a whole number of at least three, not ${sides}`);
  const position = [], index = [];
  for (let i = 0; i <= rings; i++) {
    for (let s = 0; s <= sides; s++) {
      const p = (Math.PI * i) / rings, a = (2 * Math.PI * s) / sides;
      position.push(Math.sin(p) * Math.cos(a), Math.sin(p) * Math.sin(a), -Math.cos(p));
      if (i < rings && s < sides) {
        const k = i * (sides + 1) + s, j = k + sides + 1;
        // A triangle with two corners on a pole has no area, so leave it out.
        if (i > 0) index.push(k, k + 1, j);
        if (i < rings - 1) index.push(j, k + 1, j + 1);
      }
    }
  }
  return { position, normal: position.slice(), index };
}

/** Outward unit normals of a triangle mesh, weighted by area. A vertex no face
 * uses keeps a zero normal; a used vertex without one is refused. */
export function normals(position, index) {
  ensure(position != null && position.length % 3 === 0 && finite(position), 'normals: position must hold finite x, y, z triples');
  ensure(index != null && index.length % 3 === 0, 'normals: index must hold whole faces of three vertices');
  const vertices = position.length / 3;
  for (let f = 0; f < index.length; f++) ensure(Number.isInteger(index[f]) && index[f] >= 0 && index[f] < vertices, `normals: index ${index[f]} is not a vertex of this mesh`);
  const out = new Float32Array(position.length);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [index[f] * 3, index[f + 1] * 3, index[f + 2] * 3];
    const u = [0, 1, 2].map((k) => position[b + k] - position[a + k]);
    const v = [0, 1, 2].map((k) => position[c + k] - position[a + k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const i of [a, b, c]) for (let k = 0; k < 3; k++) out[i + k] += n[k];
  }
  for (let f = 0; f < index.length; f++) {
    const i = index[f] * 3;
    ensure(out[i] || out[i + 1] || out[i + 2], `normals: vertex ${index[f]} has no face with area`);
  }
  for (let i = 0; i < out.length; i += 3) {
    const n = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
    for (let k = 0; k < 3; k++) out[i + k] /= n;
  }
  return out;
}

/** Linear blend skinning: each vertex follows its bodies away from the bind pose. */
export function skinner({ vertices, body, weight, bindPos, bindQuat }) {
  const count = vertices.length / 3, per = body.length / count, bodies = bindPos.length / 3;
  ensure(Number.isInteger(count) && count > 0, 'skinner: vertices must hold x, y, z triples');
  ensure(Number.isInteger(per) && per > 0 && weight.length === body.length, 'skinner: body and weight must hold as many entries for every vertex');
  ensure(Number.isInteger(bodies) && bindQuat.length === bodies * 4, 'skinner: bindPos and bindQuat must describe the same bodies');
  ensure(body.every((b) => Number.isInteger(b) && b >= 0 && b < bodies), 'skinner: a body index is out of range');
  ensure(finite(vertices), 'skinner: vertices must hold finite numbers');
  ensure(finite(bindPos), 'skinner: bindPos must hold finite numbers');
  ensure(finite(bindQuat), 'skinner: bindQuat must hold finite numbers');
  for (let i = 0; i < count; i++) {
    let sum = 0, low = 0;
    for (let k = i * per; k < (i + 1) * per; k++) { sum += weight[k]; low = Math.min(low, weight[k]); }
    ensure(low >= 0 && Math.abs(sum - 1) <= SCENE_SLACK, `skinner: the weights of vertex ${i} must be positive and sum to one`);
  }
  const back = Array.from({ length: bindPos.length / 3 }, (_, b) => transpose(rotation(bindQuat, b * 4)));
  return (pos, quat, frame, out) => {
    ensure(Number.isInteger(frame) && frame >= 0, `skinner: frame must be a whole number of at least zero, not ${frame}`);
    const needPos = (frame + 1) * bodies * 3, needQuat = (frame + 1) * bodies * 4;
    ensure(pos != null && pos.length >= needPos && finite([...pos].slice(0, needPos)), 'skinner: pos must hold a finite position for every body of this frame');
    ensure(quat != null && quat.length >= needQuat, 'skinner: quat must hold a rotation for every body of this frame');
    ensure(out != null && typeof out === 'object' && (!ArrayBuffer.isView(out) || out.length >= vertices.length), 'skinner: out must be an array large enough for every vertex');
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
