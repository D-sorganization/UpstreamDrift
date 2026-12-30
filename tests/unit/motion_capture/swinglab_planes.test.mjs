/** Synthetic tracks only. Exercise the same metre/gap contract as SwingLab. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { analyzePlanes } from '../../../src/motion_capture/swinglab_viewer/planes.mjs';

function trackOf(fn) {
  return buildTrack({
    itemMap: { Head: { X: 0, Y: 1, Z: 2 } },
    rows: Array.from({ length: 15 }, (_, i) => fn(i - 7)),
    unitScaleMeters: 1,
  }, 'Head');
}
const path = i => [i / 8, i ** 2 / 64, 1 + i / 8];
const analyze = track => analyzePlanes(track, { sampleRate: 8, top: 2, impact: 12 });
function close(x, y, tol = 1e-8) {
  assert.ok(Math.abs(x - y) < tol, `${x} should approximate ${y}`);
}

test('inclined FSP follows circulation and excludes samples outside Top to Impact', () => {
  const track = trackOf(path);
  track.positions[0] = 100;
  const { fsp } = analyze(track);
  assert.equal(fsp.samples, 11);
  assert.deepEqual(fsp.intervalS, [0.25, 1.5]);
  close(fsp.rmsM, 0);
  close(fsp.normal[0], -Math.SQRT1_2);
  close(fsp.normal[2], Math.SQRT1_2);
  const reverse = analyze(trackOf(i => path(-i)));
  close(reverse.fsp.normal[2], -Math.SQRT1_2);
});

test('centered quadratic derivatives use seconds and leave endpoints unavailable', () => {
  const { frames, filter } = analyze(trackOf(path));
  assert.deepEqual(filter, { window: 5, order: 2, endpoints: 'unavailable' });
  for (const i of [0, 1, 13, 14]) assert.equal(frames[i], null);
  for (const i of [2, 5, 7, 12]) {
    close(frames[i].velocityMps[0], 1);
    close(frames[i].velocityMps[1], (i - 7) / 4);
    close(frames[i].accelerationMps2[1], 2);
    close(frames[i].normal[2], Math.SQRT1_2);
  }
});

test('a single dropout invalidates the fit and all crossing windows', () => {
  const { frames, fsp } = analyze(trackOf(i => i ? path(i) : [NaN, 0, 0]));
  assert.equal(fsp.reason, 'gap');
  assert.equal(fsp.samples, 10);
  for (let i = 5; i <= 9; i++) assert.equal(frames[i], null);
  assert.ok(frames[4].normal && frames[10].normal);
});

test('reject straight, nearly straight and stationary paths without arbitrary normals', () => {
  for (const fn of [i => [i, 0, 0], i => [i, i*i*1e-9, 0], () => [1, 1, 1]]) {
    const { frames, fsp } = analyze(trackOf(fn));
    assert.equal(fsp.normal, null);
    assert.equal(fsp.rmsM, null);
    assert.equal(frames[7].normal, null);
  }
});

test('reject invalid rates, event bounds and corrupt measured positions', () => {
  const track = trackOf(path);
  for (const args of [{sampleRate: null}, {sampleRate: Infinity}, {top: -1}, {impact: 15}, {top: 11}, {top: 2.5}]) {
    assert.throws(() => analyzePlanes(track, { sampleRate: 8, top: 2, impact: 12, ...args }), RangeError);
  }
  track.positions[1] = NaN;
  assert.throws(() => analyze(track), RangeError);
});

test('curvature reversals within the stencil suppress the osculating normal', () => {
  const { frames } = analyze(trackOf(i => [i, i**3 + 0.25*i*i, 0]));
  assert.equal(frames[7].normal, null);
  assert.ok(frames[4].normal && frames[10].normal);
});

test('perpendicular RMS measures signed offsets from the centroid plane', () => {
  const track = trackOf(i => [i, i*i, 0]);
  // Third differences annihilate 1, i and i². Noise is orthogonal to both axes.
  [1,-3,3,-1].forEach((v,j) => { track.positions[3*(j+3)+2] = v/32; });
  const { fsp } = analyze(track);
  close(fsp.rmsM, Math.sqrt(20/11)/32);
  close(fsp.normal[2], 1);
});
