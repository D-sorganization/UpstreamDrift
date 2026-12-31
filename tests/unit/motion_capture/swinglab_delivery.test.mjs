import assert from 'node:assert/strict';
import test from 'node:test';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { calibrateDelivery, deliveryAt } from '../../../src/motion_capture/swinglab_viewer/delivery.mjs';

function capture() {
  const items = ['Club', 'LUprArm', 'LHand', 'LForeArm', 'RHand', 'RForeArm'];
  const columns = items.flatMap(item => ['X','Y','Z','Xx','Xy','Xz','Yx','Yy','Yz'].map(key => item + '|' + key));
  const yaw = degrees => {
    const a = degrees * Math.PI / 180;
    return [Math.cos(a), Math.sin(a), 0, -Math.sin(a), Math.cos(a), 0];
  };
  const rows = [0, 1, 2].map(i => [
    i, -i, 0, ...yaw(30 - i * 10), 0, -1, 1, ...yaw(0),
    0, -1, 0, ...yaw(20 + i), 0, 0, 0, ...yaw(0),
    1, 0, 0, ...yaw(45 - 2 * i), 0, 0, 0, ...yaw(0),
  ].join('\t'));
  return parseRW3(['[Sample Rate]', '100', '[Units]', 'm', '[Data]', columns.join('\t'), ...rows].join('\n'));
}
const close = (value, expected) => assert.ok(Number.isFinite(value) && Math.abs(value - expected) < 1e-8, String(value));
const setup = { target: '+X', loft: 12, lead: 'L' };

test('square reference removes the Club mounting offset, positive angles point right', () => {
  const data = capture(), cal = calibrateDelivery(data, 0, setup);
  const values = deliveryAt(data, 1, cal);
  close(values.face, 10);
  close(values.loft, 12);
  close(values.path, 45);
  close(values.lag, 90);
  close(values.left, 100);
  close(values.right, -200);
  const other = calibrateDelivery(data, 0, { ...setup, target: '-Y', lead: 'R' });
  close(deliveryAt(data, 1, other).path, -45);
  assert.equal(deliveryAt(data, 1, other).lag, null, 'no right shoulder');
  assert.equal(deliveryAt(data, 0, cal).path, null);
});

test('pitch changes dynamic loft and a vertical face has no azimuth', () => {
  const data = capture();
  const pitch = angle => [Math.cos(angle), 0, Math.sin(angle), 0, 1, 0];
  data.rows[0].set(pitch(0), 3);
  const cal = calibrateDelivery(data, 0, { ...setup, loft: 0 });
  data.rows[1].set(pitch(Math.PI / 6), 3);
  close(deliveryAt(data, 1, cal).loft, 30);
  data.rows[1].set(pitch(Math.PI / 2), 3);
  assert.equal(deliveryAt(data, 1, cal).face, null);
});

test('no calibration leaks across captures or invalid references', () => {
  const data = capture(), cal = calibrateDelivery(data, 0, setup);
  for (const bad of [{ target: '' }, { loft: NaN }, { loft: 90 }, { lead: '?' }]) {
    assert.throws(() => calibrateDelivery(data, 0, { ...setup, ...bad }), RangeError);
  }
  for (const c of [null, cal]) assert.ok(Object.values(deliveryAt(capture(), 1, c)).every(v => v === null));
  assert.throws(() => deliveryAt(data, -1, cal), RangeError);
  data.rows[0][data.itemMap.Club.Yx] = 1;
  assert.throws(() => calibrateDelivery(data, 0, setup), /Club/);
  data.duplicateColumns = true;
  assert.throws(() => calibrateDelivery(data, 1, setup), /duplicate/i);
});

test('missing clock, gaps, stillness and collinear wrist axes suppress only affected values', () => {
  const data = capture(), cal = calibrateDelivery(data, 0, setup);
  data.rows[1].set([1, 0, 0, 0, 1, 0], data.itemMap.LHand.Xx);
  assert.equal(deliveryAt(data, 1, cal).left, null);
  data.rows[2][data.itemMap.RHand.Xx] = NaN;
  assert.equal(deliveryAt(data, 1, cal).right, null);
  data.rows[2].set([0, 0, 0]);
  assert.equal(deliveryAt(data, 1, cal).path, null);
  data.rows[1][0] = NaN;
  for (const key of ['path', 'face', 'loft', 'lag']) assert.equal(deliveryAt(data, 1, cal)[key], null);
  const unknown = capture();
  unknown.sampleRate = null;
  const values = deliveryAt(unknown, 1, calibrateDelivery(unknown, 0, setup));
  assert.equal(values.left, null);
  assert.equal(values.path, null);
  close(values.face, 10);
});

test('overflow in otherwise finite position samples cannot invent delivery angles', () => {
  const data = capture(), cal = calibrateDelivery(data, 0, setup);
  data.rows[0][0] = -Number.MAX_VALUE;
  data.rows[2][0] = Number.MAX_VALUE;
  assert.equal(deliveryAt(data, 1, cal).path, null);
  data.rows[1][data.itemMap.LHand.X] = Number.MAX_VALUE;
  data.rows[1][data.itemMap.LHand.Y] = Number.MAX_VALUE;
  assert.equal(deliveryAt(data, 1, cal).lag, null);
});

test('a reference must have a measurable horizontal face direction', () => {
  const data = capture();
  for (const sign of [-1, 1]) {
    const nearlyVertical = { ...setup, loft: sign * 89.9999999 };
    assert.throws(() => calibrateDelivery(data, 0, nearlyVertical), /horizontal/i);
    const usable = calibrateDelivery(data, 0, { ...setup, loft: sign * 89.99999 });
    assert.ok(Math.abs(deliveryAt(data, 0, usable).face) < 1e-6);
  }
});

test('calibration cannot change the aim of another capture', () => {
  const data = capture(), reference = calibrateDelivery(data, 0, setup);
  assert.throws(() => { reference.aim[0] = 0; }, TypeError);
  assert.throws(() => { reference.local[0] = 0; }, TypeError);
  assert.throws(() => { reference.lead = 'R'; }, TypeError);
  const second = capture();
  close(deliveryAt(second, 1, calibrateDelivery(second, 0, setup)).path, 45);
});

test('a substituted or stale reference leaves every delivery reading unavailable', () => {
  const data = capture(), reference = calibrateDelivery(data, 0, setup);
  const unavailable = cal => assert.ok(Object.values(deliveryAt(data, 1, cal)).every(v => v === null));
  unavailable({ ...reference, local: [0, 1, 0] });
  data.duplicateColumns = true;
  unavailable(reference);
  data.duplicateColumns = false;
  close(deliveryAt(data, 1, reference).face, 10);
  data.rows[0].set([1, 0, 0, 0, 1, 0], data.itemMap.Club.Xx);
  unavailable(reference);
  close(deliveryAt(data, 1, calibrateDelivery(data, 0, setup)).face, -20);
});
