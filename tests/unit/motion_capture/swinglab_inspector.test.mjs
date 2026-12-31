import assert from 'node:assert/strict';
import test from 'node:test';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import * as viewer from '../../../src/motion_capture/swinglab_viewer/inspector.mjs';

const parsed = parseRW3(`[Units]
cm
[Data]
Pelvis|X	Pelvis|Y	Pelvis|Z	UprBody|X	UprBody|Y	UprBody|Z	UprBody|Residual
0	0	0	0	0	50	0.25
2	0	0	2	0	52	-1
3	0	0	NaN	0	50	5`);
const tracks = parsed.items.map(name => buildTrack(parsed, name));

test('report missing samples, raw invalid cells, measured length ranges and only valid residuals', () => {
  const report = viewer.inspectCapture(parsed, tracks);
  assert.equal(report.missing, 1);
  assert.equal(report.total, 6);
  assert.equal(report.nonfinite, 1);
  assert.ok(Math.abs(report.driftMm - 20) < 0.001);
  assert.equal(report.residualMm, 2.5);
  const alone = viewer.inspectCapture(parsed, tracks.slice(0, 1));
  assert.equal(alone.driftMm, null);
  assert.equal(alone.residualMm, null);
});

test('measure 100 mm triad edges before correction and apply the pipeline Gram tolerance', () => {
  const raw = viewer.rawTriad;
  const good = raw([0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]);
  assert.deepEqual(good, { xMm: 100, yMm: 100, angle: 90, valid: true });
  const skew = raw([1, 2, 3], [1.12, 2, 3], [1.06, 2.08, 3]);
  assert.ok(Math.abs(skew.xMm - 120) < 1e-9);
  assert.ok(Math.abs(skew.angle - 53.130102) < 1e-6);
  assert.equal(skew.valid, false);
  assert.equal(raw([0,0,0], [.1,0,0], [.000011,.1,0]).valid, false);
  assert.equal(raw([0,0,0], [.100004,0,0], [0,.1,0]).valid, true);
  assert.equal(raw([0,0,0], [.100006,0,0], [0,.1,0]).valid, false);
  assert.equal(raw([0,0,0], [0,0,0], [0,.1,0]).angle, null);
  assert.equal(raw([0,0,0], [NaN,0,0], [0,.1,0]), null);
});

test('require explicit perpendicular signed axes, preserve handedness and suppress missing samples', () => {
  const data = [...tracks, { ...tracks[1], item: 'Club' }];
  assert.equal(viewer.signedMotion(data, 1, null), null);
  assert.throws(() => viewer.confirmAxes('+Z', '-Z'), RangeError);
  assert.throws(() => viewer.confirmAxes('Y', '+X'), RangeError);
  const frame = viewer.confirmAxes('+Z', '+X');
  const sample = viewer.signedMotion(data, 1, frame);
  assert.ok(Math.abs(sample.swayMm - 20) < 0.001);
  assert.equal(sample.pathDeg, null); // missing next Club position
  assert.ok(viewer.signedMotion(data, 1, viewer.confirmAxes('+Z', '-X')).swayMm < 0);
  const club = buildTrack(parseRW3('[Units]\nm\n[Data]\nClub|X\tClub|Y\tClub|Z\n0\t0\t0\n1\t1\t0\n2\t2\t0'), 'Club');
  assert.equal(viewer.signedMotion([club], 1, frame).pathDeg, 45);
  assert.equal(viewer.signedMotion([club], 1, viewer.confirmAxes('-Z', '+X')).pathDeg, -45);
  club.valid[1] = 0;
  assert.equal(viewer.signedMotion([club], 1, frame).pathDeg, null);
});

test('only measured, uniquely named axis channels can report a failed triad', () => {
  const capture = parseRW3('[Units]\nm\n[Data]\nA|X\tA|Y\tA|Z\tA|Xx\tA|Xy\tA|Xz\tA|Yx\tA|Yy\tA|Yz\n0\t0\t0\t1\t0\t0\t0\t1\t0\n0\t0\t0\t1\t0\t0\t1\t0\t0\n0\t0\t0\t1\t0\t0\tNaN\t1\t0');
  const a = buildTrack(capture, 'A');
  assert.deepEqual([...viewer.triadWarnings(capture, a)], [0, 1, 0]);
  capture.duplicateColumns = true;
  assert.equal(viewer.sensorTriad(capture, a, 1), null);
  assert.deepEqual([...viewer.triadWarnings(capture, a)], [0, 0, 0]);
});

test('confirmed capture axes follow the frame rotation applied to the tracks', () => {
  const yUpToZUp = [[1, 0, 0], [0, 0, -1], [0, 1, 0]];
  const axes = viewer.rotateAxes(viewer.confirmAxes('+Y', '+X'), yUpToZUp);
  assert.deepEqual(axes.target.map((v) => v + 0), [1, 0, 0]);
  assert.deepEqual(axes.lateral.map((v) => v + 0), [0, 1, 0]);
});
