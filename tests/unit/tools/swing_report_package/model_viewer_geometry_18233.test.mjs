/** Shapes and rigid-body arithmetic of the 3D model viewer (#18233). */
import assert from 'node:assert/strict';
import test from 'node:test';
import { chest, facing, lathe, multiply, normals, rotation, skinner, sphere, turn } from '../../../../src/tools/swing_report_package/model_viewer/geometry.mjs';

const near = (a, b, tolerance = 1e-6) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < tolerance, `${a} is not ${b}`));
const h = Math.SQRT1_2;

test('a quaternion turns about its axis by the right-hand rule', () => {
  near(turn(rotation([h, 0, 0, h]), [1, 0, 0]), [0, 1, 0]);
  near(turn(rotation([9, 9, h, h, 0, 0], 2), [0, 1, 0]), [0, 0, 1]);
});

test('multiply applies the right-hand matrix first', () => {
  const a = rotation([h, 0, 0, h]), b = rotation([h, h, 0, 0]);
  near(turn(multiply(a, b), [0, 1, 0]), turn(a, turn(b, [0, 1, 0])));
});

test('the target is on the left of a right-handed player and the right of a left-handed one', () => {
  for (const target of [[0, 1], [1, 0], [0.6, -0.8]]) {
    const left = ([x, y]) => [-y, x];
    near(left(chest(target, 'right')), target);
    near(left(chest(target, 'left')), target.map((v) => -v));
  }
});

test('facing sends z to any direction without a mirror', () => {
  for (const d of [[0, 0, 1], [0, 0, -1], [1, 0, 0], [0.6, 0, 0.8], [0, -0.28, 0.96]]) {
    const m = facing(d);
    near(turn(m, [0, 0, 1]), d);
    const [x, y] = [turn(m, [1, 0, 0]), turn(m, [0, 1, 0])];
    near([x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]], d);
  }
});

test('closed shapes have outward faces that agree with their normals', () => {
  for (const { position, normal, index } of [sphere(), lathe([[0, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1]])]) {
    const flat = Array.from(position);
    let volume = 0;
    for (let f = 0; f < index.length; f += 3) {
      const [a, b, c] = [0, 1, 2].map((k) => flat.slice(index[f + k] * 3, index[f + k] * 3 + 3));
      volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
    }
    assert.ok(volume > 2.9 && volume < 4.2, `volume ${volume}`);
    for (let i = 0; i < normal.length; i += 3) assert.ok(Math.abs(Math.hypot(...normal.slice(i, i + 3)) - 1) < 1e-6);
    // Every face with area points the same way as the normals of its corners.
    for (let f = 0; f < index.length; f += 3) {
      const corners = [0, 1, 2].map((k) => index[f + k] * 3);
      const [a, b, c] = corners.map((i) => flat.slice(i, i + 3));
      const u = b.map((v, k) => v - a[k]), v = c.map((w, k) => w - a[k]);
      const face = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      if (Math.hypot(...face) < 1e-9) continue;
      for (const i of corners) assert.ok(face[0] * normal[i] + face[1] * normal[i + 1] + face[2] * normal[i + 2] > 0, `face ${f / 3} is turned away from its normal`);
    }
  }
});

test('mesh normals of a sphere point out from its centre', () => {
  const ball = sphere(20, 30), made = normals(ball.position, ball.index);
  // The seam and poles repeat vertices, so check one in the middle of the grid.
  const i = (10 * 31 + 15) * 3;
  near(Array.from(made.slice(i, i + 3)), ball.position.slice(i, i + 3), 0.02);
});

test('skin stays put in the bind pose, follows its body and blends by weight', () => {
  const bindPos = [0, 0, 1, 0, 0, 2], bindQuat = [h, h, 0, 0, 1, 0, 0, 0];
  const vertices = [0.1, 0.2, 1.5, 0.1, 0.2, 1.5, 0.1, 0.2, 1.5];
  const pose = skinner({ vertices, body: [0, 1, 0, 1, 0, 1], weight: [1, 0, 0, 1, 0.5, 0.5], bindPos, bindQuat });
  near(Array.from(pose(bindPos, bindQuat, 0, [])), vertices);
  // Second frame: the first body moves 1 m along x, the other holds still.
  const moved = pose([...bindPos, 1, 0, 1, 0, 0, 2], [...bindQuat, ...bindQuat], 1, []);
  near(moved, [1.1, 0.2, 1.5, 0.1, 0.2, 1.5, 0.6, 0.2, 1.5]);
});

test('chest refuses a handedness other than left or right', () => {
  for (const handedness of ['both', 'LEFT', undefined]) assert.throws(() => chest([0, 1], handedness), /handedness/);
});

test('facing and rotation refuse what is not of unit length', () => {
  for (const d of [[0, 0, 2], [0, 0, 0], [NaN, 0, 1]]) assert.throws(() => facing(d), /unit vector/);
  for (const q of [[0, 0, 0, 2], [0, 0, 0, 0], [1, 0, 0]]) assert.throws(() => rotation(q), /unit quaternion/);
});

test('rotation normalises the rounding the scene contract admits', () => {
  near(turn(rotation([0, 0, 0, 1.0009]), [1, 0, 0]), [-1, 0, 0], 1e-12);
});

test('skinner refuses arrays that do not describe one mesh', () => {
  const good = { vertices: [0, 0, 0, 1, 0, 0], body: [0, 0], weight: [1, 1], bindPos: [0, 0, 0], bindQuat: [1, 0, 0, 0] };
  skinner(good);
  for (const [change, message] of [
    [{ vertices: [0, 0, 0, 1] }, /triples/],
    [{ body: [0, 0, 0], weight: [1, 0, 1] }, /every vertex/],
    [{ weight: [1] }, /every vertex/],
    [{ weight: [1, 0.5] }, /sum to one/],
    [{ body: [0, 0, 0, 0], weight: [1.5, -0.5, 1, 0] }, /sum to one/],
    [{ body: [0, 1] }, /out of range/],
    [{ bindQuat: [1, 0, 0, 0, 1, 0, 0, 0] }, /same bodies/],
  ]) assert.throws(() => skinner({ ...good, ...change }), message);
});

test('lathe names a profile that is not made of pairs', () => {
  for (const profile of [[], [[0, 0], [1, 0], [1, 1]]]) assert.throws(() => lathe(profile), /pairs/);
});

test('chest refuses a target it cannot answer for', () => {
  for (const target of [[NaN, 1], [1], [0, 0], [Infinity, 0], null])
    assert.throws(() => chest(target, 'right'), /target/, `target ${target}`);
});

test('lathe refuses bad points and a bad side count', () => {
  for (const profile of [[[NaN, 0], [1, 0]], [[-1, 0], [1, 0]], [[1, Infinity], [1, 1]], [0, 0], null])
    assert.throws(() => lathe(profile), RangeError, `profile ${profile}`);
  for (const sides of [0, -3, 2.5, NaN]) assert.throws(() => lathe([[0, 0], [1, 0]], sides), /sides/);
});

test('sphere refuses a ring or side count that makes no ball', () => {
  for (const args of [[0, 20], [14, 0], [-1, 20], [14, -3], [2.5, 20], [14, 2.5], [NaN, 20]])
    assert.throws(() => sphere(...args), RangeError, `sphere ${args}`);
});

test('skinning refuses non-finite bind data at construction', () => {
  const good = { vertices: [0, 0, 0], body: [0], weight: [1], bindPos: [0, 0, 0], bindQuat: [1, 0, 0, 0] };
  assert.throws(() => skinner({ ...good, vertices: [NaN, 0, 0] }), /vertices/);
  assert.throws(() => skinner({ ...good, bindPos: [NaN, 0, 0] }), /bindPos/);
  assert.throws(() => skinner({ ...good, bindQuat: [NaN, 0, 0, 0] }), /bindQuat|unit quaternion/);
});

test('the skinner closure refuses a short or non-finite pose', () => {
  const pose = skinner({ vertices: [0, 0, 0, 1, 0, 0], body: [0, 0], weight: [1, 1], bindPos: [0, 0, 0], bindQuat: [1, 0, 0, 0] });
  assert.throws(() => pose([0, 0], [1, 0, 0, 0], 0, []), /pos/);
  assert.throws(() => pose([NaN, 0, 0], [1, 0, 0, 0], 0, []), /pos/);
  assert.throws(() => pose([0, 0, 0], [1, 0, 0, 0], -1, []), /frame/);
  assert.throws(() => pose([0, 0, 0], [1, 0, 0, 0], 0.5, []), /frame/);
  assert.throws(() => pose([0, 0, 0], [1, 0], 0, []), /quat|unit quaternion/);
  assert.throws(() => pose([0, 0, 0], [1, 0, 0, 0], 0, new Float32Array(3)), /out/);
  assert.throws(() => pose([0, 0, 0], [1, 0, 0, 0], 0, null), /out/);
});

test('normals names the bad index, not an innocent vertex', () => {
  assert.throws(() => normals([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 9]), /index 9|vertex 9/);
  assert.throws(() => normals([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2, 0]), /index|triples|whole faces/);
});

test('normals refuses a used vertex that no face gives a direction', () => {
  assert.throws(() => normals([0, 0, 0, 1, 0, 0, 2, 0, 0], [0, 1, 2]), /no face with area/);
  near(Array.from(normals([0, 0, 0, 1, 0, 0, 0, 1, 0, 5, 5, 5], [0, 1, 2])), [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]);
});
