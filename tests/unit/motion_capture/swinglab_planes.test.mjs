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
    // Exact quadratic: no fit residual in any direction.
    close(frames[i].residualM, 0);
    close(frames[i].perpResidualM, 0);
    assert.ok(Number.isFinite(frames[i].bendM) && frames[i].bendM > 0);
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
  for (const args of [
    {sampleRate: null}, {sampleRate: true}, {sampleRate: false}, {sampleRate: NaN},
    {sampleRate: 0}, {sampleRate: -8}, {sampleRate: Infinity}, {sampleRate: -Infinity},
    {sampleRate: '8'}, {top: -1}, {top: true}, {impact: 15}, {top: 11}, {top: 2.5},
  ]) {
    assert.throws(() => analyzePlanes(track, { sampleRate: 8, top: 2, impact: 12, ...args }), RangeError);
  }
  assert.throws(() => analyzePlanes({ ...track, frames: true }, { sampleRate: 8, top: 2, impact: 12 }), RangeError);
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

test('noisy downswing gates unstable ISP windows using quadratic residual vs bend', () => {
  const R = 1.6, sampleRate = 360, N = 91;
  const trueRows = [], speeds = [];
  let theta = 0;
  for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    const v = 1 + 39 * t * t;
    speeds.push(v);
    trueRows.push([R * Math.cos(theta), R * Math.sin(theta), 0]);
    theta += (v / R) / sampleRate;
  }
  const makeRng = seed => {
    let s = seed >>> 0;
    return () => { s = (1664525 * s + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  };
  const randn = rng => Math.sqrt(-2 * Math.log(rng())) * Math.cos(2 * Math.PI * rng());
  const toTrack = rows => buildTrack({ itemMap: { Head: { X: 0, Y: 1, Z: 2 } }, rows, unitScaleMeters: 1 }, 'Head');

  // Noise-free arc keeps all interior normals and reports residualM and bendM.
  const clean = analyzePlanes(toTrack(trueRows), { sampleRate, top: 2, impact: N - 3 });
  for (let i = 2; i < N - 2; i++) {
    assert.ok(clean.frames[i].normal, `clean frame ${i} should have a normal`);
    assert.ok(Number.isFinite(clean.frames[i].residualM) && clean.frames[i].residualM >= 0);
    assert.ok(Number.isFinite(clean.frames[i].bendM) && clean.frames[i].bendM > 0);
  }

  // Noisy downswing (0.1 mm and 1.0 mm SD per axis across 20 deterministic seeds):
  // Slow transition windows must not emit wild normals; fast high-SNR windows remain accurate.
  for (const sigmaM of [1e-4, 1e-3]) {
    let slowTotal = 0, slowAccepted = 0, fastTotal = 0;
    const fastErrorsDeg = [];
    for (let seed = 1; seed <= 20; seed++) {
      const rng = makeRng(seed * 9973 + Math.round(sigmaM * 1e6));
      const noisyRows = trueRows.map(p => p.map(x => x + sigmaM * randn(rng)));
      const { frames } = analyzePlanes(toTrack(noisyRows), { sampleRate, top: 2, impact: N - 3 });
      for (let i = 2; i < N - 2; i++) {
        assert.ok(Number.isFinite(frames[i].residualM) && frames[i].residualM > 0);
        assert.ok(Number.isFinite(frames[i].perpResidualM) && frames[i].perpResidualM > 0);
        assert.ok(frames[i].perpResidualM <= frames[i].residualM * Math.sqrt(6 / 4) + 1e-15);
        if (speeds[i] < 5) {
          slowTotal++;
          if (frames[i].normal) slowAccepted++;
        } else if (speeds[i] >= 25) {
          fastTotal++;
          if (frames[i].normal) {
            const cos = Math.min(1, Math.max(-1, frames[i].normal[2]));
            fastErrorsDeg.push(Math.acos(cos) * 180 / Math.PI);
          }
        }
      }
    }
    assert.ok(slowAccepted / slowTotal < 0.01,
      `sigma=${sigmaM}: slow false-positive rate ${slowAccepted}/${slowTotal} too high`);
    assert.ok(fastErrorsDeg.length > fastTotal * 0.4,
      `sigma=${sigmaM}: fast acceptance ${fastErrorsDeg.length}/${fastTotal} too low`);
    fastErrorsDeg.sort((a, b) => a - b);
    const medianErr = fastErrorsDeg[Math.floor(fastErrorsDeg.length * 0.5)];
    const p95Err = fastErrorsDeg[Math.floor(fastErrorsDeg.length * 0.95)];
    assert.ok(medianErr < 6, `sigma=${sigmaM}: median error ${medianErr} deg too high`);
    assert.ok(p95Err < 18, `sigma=${sigmaM}: p95 error ${p95Err} deg too high`);
  }
});
