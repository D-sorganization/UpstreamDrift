import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash, webcrypto } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { avatarDriver } from '../../../src/motion_capture/swinglab_viewer/avatar.mjs';
import { fittedTrajectory, residualOverlay } from '../../../src/motion_capture/swinglab_viewer/sidecar.mjs';

globalThis.THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const raw = readFileSync(new URL('../../../src/motion_capture/swinglab_viewer/driver.json', import.meta.url), 'utf8').trim();
const driver = await avatarDriver(raw, createHash('sha256').update(raw).digest('hex'));
const capture = { rate: 120, last: 3, tracks: [{ item: 'Pelvis', valid: [1, 0, 1, 1],
  positions: Float32Array.of(0.003, 0.004, 0, 0,0,0, 0,0,0, 0,0,0) }] };
function fixture() {
  return { format_id: 'FITTED_CANONICAL', schema_version: '1.0', manifest_hash: driver.hash,
    calibration_id: 'synthetic', calibration_summary: {}, solver_settings: { soft_tissue_weights: { pelvis: 1 } },
    frame_rate_hz: 120, timestamps_s: [0, 0.008333, 0.025], joint_names: Object.keys(driver.rest),
    q_rad: [0, 0.03, 0.4].map(TranslationInputX => Object.values({ ...driver.rest, TranslationInputX })),
    unweighted_residuals_mm: [3, 42.5, 17], observability_masks: ['fitted', 'interpolated', 'masked'] };
}

test('native frame clock, preview and canonical tags, missing samples and masks', () => {
  for (const format_id of ['FITTED_PREVIEW', 'FITTED_CANONICAL']) {
    const fit = fittedTrajectory({ ...fixture(), format_id }, driver, capture);
    assert.equal(fit.format, format_id);
    assert.equal(fit.at(1).world.frames.Hip[12], 0.03);
    assert.equal(fit.at(1).mask, 'interpolated');
    assert.equal(fit.at(1).residualMm, 42.5);
    for (const frame of [-1, 2, 3, 4]) assert.equal(fit.at(frame), null);
  }
});

test('reject incompatible clocks, coordinates, metadata, hash and residuals before display', () => {
  for (const mutate of [
    d => d.joint_names.reverse(), d => d.q_rad[1].pop(), d => d.q_rad[1][1] = null,
    d => d.format_id = 'MEASURED', d => d.schema_version = 1, d => d.manifest_hash = 'b'.repeat(64),
    d => d.calibration_id = '', d => d.solver_settings.soft_tissue_weights = {},
    d => d.calibration_summary.x = true, d => d.frame_rate_hz = 60, d => d.timestamps_s[1] = 0.009,
    d => d.timestamps_s[1] = 0, d => d.timestamps_s[2] = 120, d => d.observability_masks.pop(),
    d => d.observability_masks[0] = 'assumed', d => d.unweighted_residuals_mm[1] = -1,
  ]) {
    const data = fixture(); mutate(data);
    assert.throws(() => fittedTrajectory(data, driver, capture), Error, String(mutate));
  }
  assert.throws(() => fittedTrajectory(fixture(), driver, { ...capture, rate: null }));
});

test('raw and FK overlay shows unweighted distances, excludes fills, and clears stale geometry', () => {
  const src = fittedTrajectory(fixture(), driver, capture);
  const overlay = residualOverlay(capture.tracks);
  const lines = overlay.object.children.find(child => child.isLineSegments);
  assert.match(overlay.show(0, src.at(0))[0], /Pelvis 5\.0 mm/);
  assert.equal(lines.geometry.drawRange.count, 2);
  const saved = lines.geometry.attributes.position;
  assert.match(overlay.show(1, src.at(1))[0], /No measured/);
  assert.equal(lines.geometry.drawRange.count, 0);
  overlay.show(0, src.at(0));
  overlay.show(2, null);
  assert.equal(lines.geometry.drawRange.count, 0);
  assert.equal(lines.geometry.attributes.position, saved);
  overlay.dispose();
});
