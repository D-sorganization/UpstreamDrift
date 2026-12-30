/** Analytic sensor fixtures for #17971. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { parseRW3, generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import * as metrics from '../../../src/motion_capture/swinglab_viewer/metrics.mjs';

const demo = () => parseRW3(generateDemoRW3());
const near = (value, expected) => assert.ok(Math.abs(value - expected) < 1e-6, String(value));
function suppress(metric) {
  assert.equal(metric.tag, 'UNOBSERVABLE');
  assert.equal(metric.value, null);
  assert.ok(metric.reason);
}

function axes(data, frame, item, x, y) {
  const fields = ['Xx', 'Xy', 'Xz', 'Yx', 'Yy', 'Yz'];
  fields.forEach((field, i) => { data.rows[frame][data.itemMap[item][field]] = [...x, ...y][i]; });
}

test('pelvic Cardan signs and projected X-Factor use assumed mounts, never measured labels', () => {
  const data = demo(), c = Math.sqrt(3) / 2;
  axes(data, 0, 'Pelvis', [c, 0, -0.5], [0, 1, 0]);
  axes(data, 0, 'UprBody', [c, 0.5, 0], [-0.5, c, 0]);
  axes(data, 1, 'Pelvis', [1, 0, 0], [0, c, 0.5]);
  const read = metrics.captureMetrics(data);
  near(read(0).tilt.value, 30);
  near(read(0).xFactor.value, 30);
  near(read(1).obliquity.value, 30);
  for (const key of ['tilt', 'obliquity', 'xFactor']) assert.equal(read(0)[key].tag, 'PRIOR_DRIVEN');
  assert.throws(() => read(-1), RangeError);
  assert.throws(() => read(0.1), RangeError);
});

test('ISB thoracohumeral YXY reports plane, elevation, internal rotation by side', () => {
  const data = demo();
  // Y(90) X(-90) Y(90) in anterior / proximal / right coordinates.
  for (const item of ['LUprArm', 'RUprArm']) axes(data, 0, item, [0, 0, -1], [0, -1, 0]);
  const frame = metrics.captureMetrics(data)(0);
  assert.equal(frame.rightArm.tag, 'PRIOR_DRIVEN');
  frame.rightArm.value.forEach((angle, i) => near(angle, [90, 90, 90][i]));
  frame.leftArm.value.forEach((angle, i) => near(angle, [90, 90, 90][i]));
  suppress(metrics.captureMetrics(demo())(0).rightArm);
});

/** World X (anterior) and Y (left) sensor axes of a right arm at Y(plane) X(-elevation) Y(rotation). */
function rightArmAxes(...degrees) {
  const [p, e, r] = degrees.map((value) => value * Math.PI / 180);
  const turn = (a, [x, y, z]) => [x * Math.cos(a) + z * Math.sin(a), y, z * Math.cos(a) - x * Math.sin(a)];
  const raise = (a, [x, y, z]) => [x, y * Math.cos(a) - z * Math.sin(a), y * Math.sin(a) + z * Math.cos(a)];
  const world = (v) => { const [x, y, z] = turn(p, raise(-e, turn(r, v))); return [x, -z, y]; };
  return [world([1, 0, 0]), world([0, 0, -1])];
}

test('mirror-image arms read the same plane, elevation and internal rotation', () => {
  // Abduction, scapular plane, forward flexion, across the body, behind the back.
  for (const pose of [[0, 90, 0], [30, 60, 20], [90, 90, -90], [120, 75, 40], [-60, 45, -35]]) {
    const data = demo(), [x, y] = rightArmAxes(...pose);
    axes(data, 0, 'RUprArm', x, y);
    axes(data, 0, 'LUprArm', [x[0], -x[1], x[2]], [-y[0], y[1], -y[2]]);
    const { leftArm, rightArm } = metrics.captureMetrics(data)(0);
    rightArm.value.forEach((angle, i) => near(angle, pose[i]));
    leftArm.value.forEach((angle, i) => near(angle, pose[i]));
  }
});

test('missing or malformed axes suppress only dependent estimates', () => {
  for (const bad of [NaN, 0, 2]) {
    const data = demo();
    data.rows[0][data.itemMap.UprBody.Xx] = bad;
    const frame = metrics.captureMetrics(data)(0);
    suppress(frame.xFactor);
    suppress(frame.leftArm);
    suppress(frame.sequence);
    near(frame.tilt.value, 0);
  }
  const data = demo();
  axes(data, 0, 'Pelvis', [1, 0, 0], [0, 0, 1]);
  const frame = metrics.captureMetrics(data)(0);
  suppress(frame.tilt);
  suppress(frame.xFactor);
  near(frame.obliquity.value, 90);
});

test('bend needs three independent shaft points and uses physical units', () => {
  const data = parseRW3('[Units]\ncms\n[Data]\n' +
    ['ShaftGrip', 'ShaftMid', 'ShaftTip'].flatMap(name => ['X','Y','Z'].map(a => name + '|' + a)).join('\t') +
    '\n0\t0\t0\t50\t2\t0\t100\t0\t0\n0\t0\t0\t50\t2\t0\t0\t0\t0');
  const read = metrics.captureMetrics(data);
  assert.equal(read(0).bend.tag, 'CONSTRAINED');
  near(read(0).bend.value, 20);
  suppress(read(1).bend);
  suppress(metrics.captureMetrics(demo())(0).bend);
});

test('sequence orders interval midpoints, suppressing gaps, ties within a trace and missing clocks', () => {
  const data = demo();
  const segments = ['Pelvis', 'UprBody', 'LUprArm', 'RUprArm', 'Club'];
  data.rows = data.rows.slice(0, 6);
  data.declaredSamples = data.rows.length;
  data.sampleRate = 100;
  segments.forEach((item, i) => data.rows.forEach((_, f) => {
    const a = f > i ? 0.4 : 0;
    axes(data, f, item, [Math.cos(a), Math.sin(a), 0], [-Math.sin(a), Math.cos(a), 0]);
  }));
  const { sequence } = metrics.captureMetrics(data)(0);
  assert.equal(sequence.tag, 'CONSTRAINED');
  assert.deepEqual(sequence.value, segments.map((item, i) => ({ item, timeMs: i * 10 + 5 })));
  suppress(metrics.captureMetrics({ ...data, sampleRate: null })(0).sequence);
  suppress(metrics.captureMetrics({ ...data, declaredSamples: 7 })(0).sequence);
  // Two equal but opposite increments in one channel cannot select a unique peak.
  axes(data, 5, 'Pelvis', [1, 0, 0], [0, 1, 0]);
  suppress(metrics.captureMetrics(data)(0).sequence);
  axes(data, 5, 'Pelvis', [Math.cos(0.4), Math.sin(0.4), 0], [-Math.sin(0.4), Math.cos(0.4), 0]);
  data.rows[1][data.itemMap.Club.X] = NaN;
  suppress(metrics.captureMetrics(data)(0).sequence);
  suppress(metrics.captureMetrics(demo())(0).sequence);
});

test('a peak within the tie tolerance of another step is never unique, in any order', () => {
  const sequenceOf = (steps) => {
    const data = demo();
    data.rows = data.rows.slice(0, steps.length + 1);
    data.declaredSamples = data.rows.length;
    data.sampleRate = 100;
    let a = 0;
    data.rows.forEach((_, f) => {
      if (f) a += steps[f - 1];
      for (const item of ['Pelvis', 'UprBody', 'LUprArm', 'RUprArm', 'Club']) {
        axes(data, f, item, [Math.cos(a), Math.sin(a), 0], [-Math.sin(a), Math.cos(a), 0]);
      }
    });
    return metrics.captureMetrics(data)(0).sequence;
  };
  suppress(sequenceOf([0.4, 0.4 + 0.6e-7, 0.4 + 1.2e-7]));
  suppress(sequenceOf([0.4 + 1.2e-7, 0.4 + 0.6e-7, 0.4]));
  // A tie below a clear peak does not hide it.
  assert.equal(sequenceOf([0.4, 0.4 + 0.6e-7, 0.5]).value[0].timeMs, 25);
});

test('ambiguous headers cannot produce any estimate', () => {
  const data = demo();
  data.duplicateColumns = true;
  Object.values(metrics.captureMetrics(data)(0)).forEach(suppress);
});
