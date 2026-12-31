/** Club-local calibration and the Kabsch rigid fit (#17961). */
import assert from 'node:assert/strict';
import test from 'node:test';

import * as fit from '../../../src/motion_capture/swinglab_viewer/rigid_fit.mjs';
import { dominantEigenvector, quatRotate } from '../../../src/motion_capture/swinglab_viewer/quaternion.mjs';
import { CLUB_MARKERS, rotatingClub } from './swinglab_club_fixture.mjs';

const ENDS = { grip: 'GripEnd', hosel: 'Hosel' };
const MM = 1e-3, HEAD = ['Hosel', 'Toe', 'Heel', 'Crown'];
const at = (array, f) => Array.from(array.subarray(3 * f, 3 * f + 3));
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const calibrate = (club) => fit.calibrateClub(club.tracks, ENDS);
const all = (n) => Array.from({ length: n }, (_, i) => i);

test('calibration recovers the club-local landmarks from a moving club', () => {
  const calibration = calibrate(rotatingClub());
  assert.ok(Math.abs(calibration.length - 1.05) < 1e-5);
  assert.ok(calibration.rms < 1e-6);
  assert.deepEqual(calibration.labels, Object.keys(CLUB_MARKERS));
  for (const [i, a] of calibration.labels.entries()) for (const [j, b] of calibration.labels.entries()) {
    assert.ok(Math.abs(distance(calibration.local[i], calibration.local[j]) - distance(CLUB_MARKERS[a], CLUB_MARKERS[b])) < 1e-5);
  }
  assert.ok(distance(calibration.local[0], [0, 0, 0]) < 1e-9, 'origin at the grip');
  assert.ok(distance(calibration.local[2], [0, 0, 1.05]) < 1e-5, '+Z runs from grip to hosel');
});

test('the fit recovers a known pose, noise included', () => {
  const clean = rotatingClub(), calibration = calibrate(clean);
  const exact = fit.fitClub(clean.tracks, calibration);
  const noisy = rotatingClub({ noise: 0.5 * MM, seed: 7 }), rough = fit.fitClub(noisy.tracks, calibration);
  clean.truth.forEach((truth, f) => {
    assert.ok(distance(at(exact.grip, f), truth.grip) < 0.01 * MM);
    assert.ok(distance(at(exact.hosel, f), truth.hosel) < 0.01 * MM);
    assert.ok(distance(at(rough.hosel, f), truth.hosel) < 1.5 * MM);
    assert.equal(rough.inliers[f], 6);
  });
  const toe = quatRotate(exact.quaternions.subarray(40, 44), calibration.local[3]).map((v, k) => v + exact.grip[30 + k]);
  assert.ok(distance(toe, at(clean.tracks[3].positions, 10)) < 0.01 * MM, 'rotation carries every landmark');
});

test('losing head markers does not move the fitted hosel, unlike a cluster average', () => {
  const clean = rotatingClub(), calibration = calibrate(clean);
  const partial = rotatingClub({ missing: { Hosel: [20], Toe: [20] } });
  const pose = fit.fitClub(partial.tracks, calibration);
  assert.ok(distance(at(pose.hosel, 20), clean.truth[20].hosel) < 0.01 * MM);
  assert.equal(pose.inliers[20], 4);
  const head = partial.tracks.filter(({ item }) => HEAD.includes(item));
  assert.equal(fit.clusterMean(head, 20), null, 'a partial cluster has no average');
  assert.equal(fit.clusterMean(head, 21).length, 3);
});

test('a displaced marker is excluded and leaves the pose unchanged', () => {
  const clean = rotatingClub(), calibration = calibrate(clean);
  const spiked = rotatingClub({ shifted: { Toe: { 15: [0.08, 0, 0.05] }, Crown: { 15: [0, -0.2, 0] } } });
  const pose = fit.fitClub(spiked.tracks, calibration);
  assert.equal(pose.valid[15], 1);
  assert.equal(pose.inliers[15], 4);
  assert.ok(distance(at(pose.hosel, 15), clean.truth[15].hosel) < 0.01 * MM);
});

test('fewer than three, or collinear, inliers give no pose', () => {
  const calibration = calibrate(rotatingClub());
  const two = rotatingClub({ missing: { GripSide: [5], Toe: [5], Heel: [5], Crown: [5] } });
  const pose = fit.fitClub(two.tracks, calibration);
  assert.equal(pose.valid[5], 0);
  assert.equal(pose.reasons[5], fit.FIT_REASON.TOO_FEW_MARKERS);
  assert.deepEqual(at(pose.hosel, 5).map(Number.isNaN), [true, true, true]);

  const line = { labels: ['a', 'b', 'c'], local: [[0, 0, 0], [0, 0, 0.5], [0.004, 0, 1]], grip: 0, hosel: 2, length: 1, rms: 0 };
  const tracks = line.local.map((p, i) => ({ item: line.labels[i], frames: 1, positions: Float32Array.from(p), valid: Uint8Array.of(1) }));
  assert.equal(fit.fitClub(tracks, line).reasons[0], fit.FIT_REASON.COLLINEAR);
});

test('markers that disagree with the calibrated club give no pose', () => {
  const calibration = calibrate(rotatingClub());
  const wild = Object.fromEntries(Object.keys(CLUB_MARKERS).map((item, i) => [item, { 8: [0.1 * i, -0.07 * i * i, 0.05 * (i % 3)] }]));
  const pose = fit.fitClub(rotatingClub({ shifted: wild }).tracks, calibration);
  assert.equal(pose.valid[8], 0);
  assert.equal(pose.reasons[8], fit.FIT_REASON.NOT_RIGID);
});

test('grip-to-hosel length is constant in every fitted frame', () => {
  const calibration = calibrate(rotatingClub());
  const pose = fit.fitClub(rotatingClub({ noise: 2 * MM, seed: 3 }).tracks, calibration);
  for (const f of all(60)) assert.ok(Math.abs(distance(at(pose.grip, f), at(pose.hosel, f)) - calibration.length) < 1e-5);
});

test('calibration refuses a club that changes length, or too little evidence', () => {
  const stretched = Object.fromEntries(HEAD.map((item) => [item, Object.fromEntries(all(60).map((f) => [f, [0, 0, f % 2 ? 0.06 : 0]]))]));
  assert.throws(() => calibrate(rotatingClub({ shifted: stretched })), /not rigid/);
  assert.throws(() => calibrate(rotatingClub({ missing: { Toe: all(55) } })), /at least 10 frames/);
  assert.throws(() => fit.calibrateClub(rotatingClub().tracks, { grip: 'Nope', hosel: 'Hosel' }), /'Nope'/);
  assert.throws(() => fit.fitClub(rotatingClub().tracks.slice(1), calibrate(rotatingClub())), /GripEnd/);
});

test('dominantEigenvector rejects NaN, Infinity, asymmetry, and all-zero matrices', () => {
  assert.throws(() => dominantEigenvector(Array.from({ length: 4 }, () => [0, 0, 0, 0])), RangeError);
  assert.throws(() => dominantEigenvector([[NaN, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), RangeError);
  assert.throws(() => dominantEigenvector([[1, NaN, 0, 0], [NaN, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), RangeError);
  assert.throws(() => dominantEigenvector([[Infinity, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), RangeError);
  assert.throws(() => dominantEigenvector([[1, 2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), RangeError);
  assert.throws(() => quatRotate([NaN, 0, 0, 0], [1, 0, 0]), RangeError);
  for (const s of [1e-200, 1e200]) {
    const v = dominantEigenvector([[s, 0, 0, 0], [0, 2 * s, 0, 0], [0, 0, -s, 0], [0, 0, 0, 0]]);
    assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-12 && Math.abs(Math.abs(v[1]) - 1) < 1e-12);
  }
});

test('kabsch rejects non-finite coordinates and collinear point sets', () => {
  const tri = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], line = [[0, 0, 0], [0, 0, 0.5], [0.004, 0, 1]];
  assert.throws(() => fit.kabsch([[NaN, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], tri), RangeError);
  assert.throws(() => fit.kabsch(tri, [[0, Infinity, 0], [0.1, 0, 0], [0, 0.1, 0]]), RangeError);
  assert.throws(() => fit.kabsch(line, tri), RangeError);
  assert.throws(() => fit.kabsch(tri, line), RangeError);
  assert.throws(() => fit.offLineDistance([[NaN, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]), RangeError);
});

test('calibrateClub rejects NaN bypasses, identical/coincident grip and hosel, and bad tracks', () => {
  assert.throws(() => fit.calibrateClub(rotatingClub().tracks, { ...ENDS, tolerance: NaN }), RangeError);
  assert.throws(() => fit.calibrateClub(rotatingClub().tracks, { ...ENDS, tolerance: -0.01 }), RangeError);
  assert.throws(() => fit.calibrateClub(rotatingClub().tracks, { grip: 'Hosel', hosel: 'Hosel' }), RangeError);
  for (const frame of [0, 5]) {
    const nanClub = rotatingClub(); nanClub.tracks[2].positions[3 * frame] = Number.NaN;
    assert.throws(() => calibrate(nanClub), RangeError);
  }
  const coincident = rotatingClub();
  for (let f = 0; f < 60; f++) coincident.tracks[2].positions.set(at(coincident.tracks[0].positions, f), 3 * f);
  assert.throws(() => calibrate(coincident), /coincide|distinct|rigid/i);
  const collinear = ['GripEnd', 'Mid', 'Hosel'].map((item, i) => ({
    item, frames: 12, valid: new Uint8Array(12).fill(1), positions: Float32Array.from(all(12).flatMap(() => [0, 0, 0.5 * i])),
  }));
  assert.throws(() => fit.calibrateClub(collinear, ENDS), /collinear/i);
  const dup = rotatingClub().tracks;
  assert.throws(() => fit.calibrateClub([...dup, dup[0]], ENDS), /duplicate/i);
});

test('consensus verifies refit residuals and finiteness, and fitClub guards bad inputs', () => {
  const local = [[0, 0, 0], [0.2, 0, 0], [0.1, 0.2, 0], [0.1, -0.2, 0]];
  const cal = { labels: ['a', 'b', 'c', 'd'], local, grip: 0, hosel: 1, length: 0.2, rms: 0 };
  const obs = [[-0.009, 0, 0], [0.209, 0, 0], [0.1, 0.2, 0], [0.1095, -0.2, 0]];
  const mk = (pts) => pts.map((p, i) => ({ item: cal.labels[i], frames: 1, positions: Float32Array.from(p), valid: Uint8Array.of(1) }));
  const pose = fit.fitClub(mk(obs), cal, { tolerance: 0.01 });
  assert.equal(pose.valid[0], 1);
  assert.equal(pose.inliers[0], 3, '4-marker refit pushes marker a past 10 mm and must not be accepted');
  const q = pose.quaternions.subarray(0, 4), g = at(pose.grip, 0);
  assert.ok(obs.filter((p, i) => distance(quatRotate(q, local[i]).map((v, k) => v + g[k]), p) <= 0.01 + 1e-6).length >= pose.inliers[0]);
  const collapsed = fit.fitClub(mk([[0, 0, 0], [0, 0, 0.5], [0, 0, 1], [0, 0, 1.5]]), cal);
  assert.equal(collapsed.valid[0], 0); assert.equal(collapsed.reasons[0], fit.FIT_REASON.COLLINEAR);
  const nanFrame = rotatingClub();
  for (const track of nanFrame.tracks.slice(0, 4)) track.positions[0] = Number.NaN;
  const nanPose = fit.fitClub(nanFrame.tracks, calibrate(rotatingClub()));
  assert.equal(nanPose.valid[0], 0); assert.equal(nanPose.reasons[0], fit.FIT_REASON.TOO_FEW_MARKERS);
  assert.equal(fit.clusterMean(nanFrame.tracks.slice(0, 2), 0), null);
  assert.throws(() => fit.fitClub(rotatingClub().tracks, calibrate(rotatingClub()), { tolerance: NaN }), RangeError);
});
