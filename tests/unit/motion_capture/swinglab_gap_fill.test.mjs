/** Short-gap interpolation, speed guards and pose quality (#17962). */
import assert from 'node:assert/strict';
import test from 'node:test';

import { quatLog, quatExp } from '../../../src/motion_capture/swinglab_viewer/quaternion.mjs';
import * as fill from '../../../src/motion_capture/swinglab_viewer/gap_fill.mjs';
import { calibrateClub, fitClub } from '../../../src/motion_capture/swinglab_viewer/rigid_fit.mjs';
import { FRAME_STATUS as S, buildTrack, describeFrame } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { CLUB_MARKERS, rotatingClub } from './swinglab_club_fixture.mjs';

const RATE = 240, R = fill.FILL_REASON;
const span = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const at = (array, f) => Array.from(array.subarray(3 * f, 3 * f + 3));
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Track of `path(seconds)` in metres with some frames unmeasured. */
function track(path, missing, { frames = 60, item = 'Club' } = {}) {
  const rows = span(0, frames - 1).map((f) => (missing.includes(f) ? '\t\t' : path(f / RATE).join('\t')));
  return buildTrack(parseRW3(['[Units]', 'm', '[Data]', `${item}|X\t${item}|Y\t${item}|Z`, ...rows].join('\n')), item);
}
const arc = (speed, radius = 1.5) => (t) => [radius * Math.cos((speed / radius) * t), radius * Math.sin((speed / radius) * t), 1];

test('a five-frame gap on a fast arc is filled close to the true path and tagged', () => {
  const gap = span(30, 34), path = arc(35), out = fill.fillTrack(track(path, gap), RATE);
  // Every heading: a limit applied per axis is 200 times worse where one axis reverses.
  for (const lead of span(0, 63)) for (const f of gap) {
    const turned = (t) => path(t + lead / RATE), filled = fill.fillTrack(track(turned, gap), RATE);
    assert.ok(distance(at(filled.positions, f), turned(f / RATE)) < 0.001, `start ${lead}, frame ${f}`);
  }
  for (const f of gap) {
    assert.equal(out.status[f], S.INTERPOLATED);
    assert.equal(out.valid[f], 0, 'an interpolated frame is never marked as measured');
    assert.ok(out.confidence[f] > 0 && out.confidence[f] < 1);
  }
  assert.ok(out.confidence[32] < out.confidence[30], 'confidence falls away from measurements');
  assert.equal(out.confidence[29], 1);
  assert.deepEqual(out.bridges, [{ start: 29, end: 35 }]);
  assert.deepEqual(out.segments, [{ start: 0, end: 29 }, { start: 35, end: 59 }], 'measured traces still break');
});

test('six frames, and gaps at either end, stay dropouts', () => {
  for (const gap of [span(30, 35), span(0, 2), span(57, 59)]) {
    const out = fill.fillTrack(track(arc(10), gap), RATE);
    assert.ok(gap.every((f) => out.status[f] === S.DROPOUT && out.confidence[f] === 0));
    assert.deepEqual(out.bridges, []);
  }
});

test('the cubic cannot overshoot when a track reverses inside the gap', () => {
  const p = fill.limitedHermite([0, 0, 0], [0.001, 0, 0], [1, 0, 0], [-1, 0, 0], 0.5);
  assert.ok(Math.hypot(...p) < 0.002);
});

test('a marker that comes back in the wrong place is rejected, not bridged', () => {
  const swapped = (t) => (t * RATE > 32 ? [0.5 + 2 * t, 0.4, 1] : [2 * t, 0, 1]);
  const out = fill.fillTrack(track(swapped, span(30, 32)), RATE);
  assert.equal(out.status[31], S.DROPOUT);
  assert.equal(out.reasons[31], R.SPEED_JUMP);
  assert.match(describeFrame(out, 31, RATE), /dropout, no measurement · frames 30–32 \(3\) · not filled: speed jumps across the gap/);
  const frozen = (t) => (t * RATE > 32 ? [30 * (t - 4 / RATE), 0, 1] : [30 * t, 0, 1]);
  assert.equal(fill.fillTrack(track(frozen, span(30, 32)), RATE).reasons[31], R.SPEED_JUMP);
});

test('speeds beyond a golf swing are rejected', () => {
  assert.equal(fill.fillTrack(track(arc(90), span(30, 31)), RATE).reasons[30], R.TOO_FAST);
  assert.equal(fill.fillTrack(track(arc(30), span(30, 31), { item: 'Pelvis' }), RATE).reasons[30], R.TOO_FAST);
  assert.equal(fill.fillTrack(track(arc(30), span(30, 31)), RATE).status[30], S.INTERPOLATED);
});

test('a gap over impact is never smoothed over', () => {
  const impact = 31 / RATE, struck = (t) => [t < impact ? 45 * t : 45 * impact + 30 * (t - impact), 0, 0.1];
  const out = fill.fillTrack(track(struck, span(30, 32)), RATE);
  assert.equal(out.reasons[31], R.IMPACT);
  assert.equal(out.status[31], S.DROPOUT);
});

test('no clock, or a lone neighbour, means no fill', () => {
  const raw = track(arc(10), span(30, 31));
  for (const rate of [null, true, NaN, Infinity, 0, -1]) assert.equal(fill.fillTrack(raw, rate).reasons[30], R.NO_CLOCK);
  const positions = Array.from(raw.positions);
  positions[3 * 29] = true;
  assert.throws(() => fill.fillTrack({ ...raw, positions }, RATE), TypeError);
  assert.equal(fill.fillTrack(track(arc(10), [28, 30, 31]), RATE).reasons[30], R.NO_SLOPE);
});

test('filling does not change the input track', () => {
  const raw = track(arc(10), span(30, 32)), before = [Array.from(raw.positions), Array.from(raw.status)];
  fill.fillTrack(raw, RATE);
  assert.deepEqual([Array.from(raw.positions), Array.from(raw.status)], before);
});

test('a lost club pose follows the true rotation and keeps its length', () => {
  const ends = { grip: 'GripEnd', hosel: 'Hosel' }, lost = Object.fromEntries(Object.keys(CLUB_MARKERS).map((item) => [item, [...span(20, 24), ...span(40, 46)]]));
  const clean = rotatingClub(), calibration = calibrateClub(clean.tracks, ends);
  const pose = fitClub(rotatingClub({ missing: lost }).tracks, calibration);
  pose.quaternions = pose.quaternions.map((v) => 2 * v);
  const out = fill.fillClubPose(pose, calibration, RATE);
  for (const f of span(20, 24)) {
    assert.ok(Math.abs(Math.hypot(...out.quaternions.subarray(4 * f, 4 * f + 4)) - 1) < 1e-12);
    assert.equal(out.quality.status[f], S.INTERPOLATED);
    assert.ok(distance(at(out.hosel, f), clean.truth[f].hosel) < 0.002, `frame ${f}`);
    assert.ok(Math.abs(distance(at(out.hosel, f), at(out.grip, f)) - calibration.length) < 1e-5);
  }
  assert.equal(out.quality.status[43], S.DROPOUT);
  assert.equal(out.quality.status[10], S.TRACKED);
  assert.deepEqual([out.quality.inliers[10], out.quality.inliers[22], out.quality.confidence[10]], [6, 0, 1]);
  assert.ok(Number.isNaN(out.hosel[3 * 43]));
  pose.quaternions.set([1, 0, 0, 0], 4 * 19);
  pose.quaternions.set(quatExp([0.95 * Math.PI, 0, 0]), 4 * 25);
  assert.equal(fill.fillClubPose(pose, calibration, RATE).quality.reasons[22], R.HALF_TURN);
});

test('slopes are limited as vectors, so the direction is kept and the axes do not matter', () => {
  const zero = [0, 0, 0];
  assert.deepEqual(fill.limitSlope([3, 4, 0], [0, 1, 0]).map((v) => +v.toFixed(12)), [1.8, 2.4, 0]);
  assert.deepEqual(fill.limitSlope([2, 0, 0], [1, 0, 0]), [2, 0, 0]);
  assert.throws(() => fill.limitSlope([1, Infinity, 0], zero), RangeError);
  for (const u of [false, -1, 1.1]) assert.throws(() => fill.limitedHermite(zero, zero, zero, zero, u), u === false ? TypeError : RangeError);
});

test('rotation vectors respect quaternion scale and antipodes', () => {
  assert.deepEqual(quatLog([2, 1e-10, 0, 0]), [1e-10, 0, 0]);
  assert.deepEqual(quatLog([-0, -1, 0, 0]), quatLog([0, 1, 0, 0]));
  for (const w of [0, 1e-6, NaN, true]) assert.throws(() => quatLog([w, 0, 0, 0]), w === true ? TypeError : RangeError);
  assert.throws(() => quatExp([0, NaN, 0]), RangeError);
});

test('interior speed peaks and threshold impact are refused', () => {
  const path = (t) => [50 * t + (t * RATE > 30 ? 40 / RATE : 0), 0, 0];
  assert.equal(fill.fillTrack(track(path, [30]), RATE).reasons[30], R.TOO_FAST);
  assert.equal(fill.judgeSpeeds([20, 0, 0], [19, 0, 0], [17, 0, 0], 75), R.IMPACT);
});

test('a sideways or backward jump at an unchanged speed is refused, a turning path is not', () => {
  const judge = (before, across, after) => fill.judgeSpeeds(before, across, after, 75);
  for (const across of [[5, 6, 0], [-5, 0, 0]]) assert.equal(judge([5, 0, 0], across, [5, 0, 0]), R.SPEED_JUMP);
  assert.equal(judge([30, 0, 0], [19.1, 19.1, 0], [0, 30, 0]), R.NONE, 'the chord of a quarter turn');
});
