import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash, webcrypto } from 'node:crypto';
import { createRequire } from 'node:module';
import { generateDemoRW3, parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { avatarDriver } from '../../../src/motion_capture/swinglab_viewer/avatar.mjs';
import { FIT_LANDMARKS, fittedTrajectory } from '../../../src/motion_capture/swinglab_viewer/sidecar.mjs';
import { compilePreview, previewSidecar } from '../../../src/motion_capture/swinglab_viewer/preview.mjs';

globalThis.THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const src = name => readFileSync(new URL('../../../src/motion_capture/swinglab_viewer/' + name, import.meta.url), 'utf8');
const raw = src('driver.json').trim(), driver = await avatarDriver(raw, createHash('sha256').update(raw).digest('hex'));
const count = 240, size = Object.keys(driver.rest).length;
const tracks = Object.keys(FIT_LANDMARKS).map(item => ({ item, valid: new Uint8Array(count).fill(1),
  positions: new Float32Array(3 * count) }));
const capture = { tracks, last: count - 1, rate: 120 };
for (let i = 0; i < count; i++) {
  const t = Math.sin(i * 0.05), world = driver.solve({ ...driver.rest, TranslationInputX: 0.1 + 0.08 * t,
    TranslationInputZ: 0.85, LEInput: 0.24 * t, TorsoInput: 0.2 * t, hip_flexion_l: 0.17 * t });
  for (const track of tracks) {
    const key = FIT_LANDMARKS[track.item];
    track.positions.set((world.frames[key] ?? world.bodies[key]).slice(12,15), 3 * i);
  }
}

test('workspace reuses FK matrices without changing named-pose snapshots', () => {
  const q = Float64Array.from(Object.values(driver.rest)), a = driver.solve.inPlace(q);
  const before = a.frames.Hip;
  q[0] = 0.17;
  const b = driver.solve.inPlace(q);
  assert.equal(a, b); assert.equal(b.frames.Hip, before);
  assert.equal(before[12], 0.17); assert.equal(driver.reference.frames.Hip[12], 0);
  assert.throws(() => driver.solve.inPlace(q.subarray(1)));
});

test('the preview round-trips the WP3 shape and solves asymmetric landmark motion', async () => {
  const data = await previewSidecar(driver, capture);
  const fit = fittedTrajectory(JSON.parse(JSON.stringify(data)), driver, capture);
  assert.equal(fit.format, 'FITTED_PREVIEW');
  assert.ok(Math.max(...data.unweighted_residuals_mm) < 1, 'synthetic fit < 1 mm');
  assert.ok(Math.abs(fit.at(30).world.frames.Hip[12] - tracks[0].positions[90]) < 0.001);
  assert.ok(Math.abs(data.q_rad[30][data.joint_names.indexOf('LEInput')]) > 0.02);
  await assert.rejects(previewSidecar(driver, { ...capture, rate: null }));
});

test('cold starts converge from the demo address pose after a discontinuity', () => {
  const parsed = parseRW3(generateDemoRW3(), 'demo.rw3');
  const demo = parsed.items.filter(item => Object.hasOwn(FIT_LANDMARKS, item)).map(item => buildTrack(parsed, item));
  const step = compilePreview(driver, { tracks: demo, last: parsed.rows.length - 1 });
  const out = new Float64Array(size);
  const first = step(0, out);
  assert.ok(first > 0 && first < 200, 'demo RMS ' + first + ' mm');
  step(1, out);
  assert.equal(step(0, out), first);
});

test('no extrapolation or use of filled positions during dropouts', async () => {
  const missing = tracks.map(track => ({ ...track, valid: Uint8Array.of(1,0,1) }));
  const short = { tracks: missing, rate: 120, last: 2 };
  const sidecar = await previewSidecar(driver, short);
  assert.equal(fittedTrajectory(sidecar, driver, short).at(1), null);
  assert.deepEqual(sidecar.observability_masks, ['fitted', 'masked', 'fitted']);
  assert.throws(() => compilePreview(driver, { ...short, tracks: [] }));
});

test('rejects incomplete tracks and never returns a fit for an unobservable capture', async () => {
  const empty = tracks.map(track => ({ ...track, valid: new Uint8Array(count) }));
  await assert.rejects(previewSidecar(driver, { ...capture, tracks: empty }), /No frame/);
  assert.throws(() => compilePreview(driver, { ...capture, last: count }), /Incomplete/);
  const bad = tracks.map(track => ({ ...track, positions: new Float32Array(2) }));
  assert.throws(() => compilePreview(driver, { ...capture, tracks: bad }), /Incomplete/);
  const step = compilePreview(driver, capture);
  assert.throws(() => step(0, new Uint8Array(size)), /output/);
});

test('steady-state DLS reuses caller buffers and fits within the 60 Hz compute budget', t => {
  const step = compilePreview(driver, capture), out = new Float64Array(size);
  const times = new Float64Array(count);
  for (let i = 0; i < 50; i++) step(i, out);
  for (let i = 0; i < count; i++) {
    const start = performance.now();
    const residual = step(i, out);
    times[i] = performance.now() - start;
    assert.ok(Number.isFinite(residual));
  }
  times.sort();
  const p95 = times[Math.ceil(0.95 * count) - 1];
  t.diagnostic('DLS p95 ' + p95.toFixed(3) + ' ms');
  assert.ok(p95 < 1000 / 60);
  const kernel = src('preview.mjs').split('// Begin solver loop')[1].split('// End solver loop')[0];
  assert.doesNotMatch(kernel, /new (?:THREE|Array|Float|Uint)|\.(?:slice|map|filter|subarray|clone|push)\(/);
  assert.throws(() => step(count, out));
  assert.throws(() => step(0, []));
});
