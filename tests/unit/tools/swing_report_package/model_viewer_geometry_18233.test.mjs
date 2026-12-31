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
