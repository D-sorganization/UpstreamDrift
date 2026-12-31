/** Exercise the actual offline Three.js transforms without a WebGL context. */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { createStudio } from '../../../src/motion_capture/swinglab_viewer/studio.mjs';
import { BACKDROP_MODES, resolveBackdrop } from '../../../src/motion_capture/swinglab_viewer/backdrop.mjs';

const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
const vector = (x, y, z) => new THREE.Vector3(x, y, z);
const track = (item, ...samples) => ({
  item, frames: samples.length, valid: samples.map(Boolean),
  positions: samples.flatMap((sample) => sample ?? [0, 0, 0]),
});
const bounds = new THREE.Box3(vector(4, -9, -1), vector(10, -5, 3));

test('proportions use head-to-foot height, never the club arc or a missing foot', () => {
  for (const [height, expected] of [[1.65, 0.22], [0.5, 0.18], [3, 0.27]]) {
    const studio = createStudio(THREE, [
      track('Head', [7, -7, height], null), track('RFoot', [7, -7, 0], [7, -7, -5]),
    ], bounds, 0);
    studio.show(0);
    studio.object.updateMatrixWorld(true);
    const head = studio.object.getObjectByName('Head');
    assert.ok(head.scale.distanceTo(vector(0.75, 1, 0.85).multiplyScalar(expected / 2)) < 1e-8);
    assert.deepEqual(head.position.toArray(), [7, -7, height]);
    assert.equal(head.getObjectByName('Cap').parent, head);
    assert.equal(head.getObjectByName('Brim').parent.name, 'Cap');
    assert.ok(head.localToWorld(vector(0, 1, 0)).z > height);
    studio.show(1);
    assert.equal(head.visible, false);
    studio.dispose();
  }
});

test('taper follows both endpoints, suppresses gaps and degeneracies, and reuses the mesh', () => {
  const a = [1, 2, 3], b = [1, 1, 3];
  const studio = createStudio(THREE, [
    track('LUprArm', a, a, a, b), track('LHand', b, null, a, a),
  ], bounds, 0);
  const arm = studio.object.getObjectByName('LUprArm-LHand');
  studio.show(0);
  assert.ok(arm.geometry.parameters.radiusBottom > arm.geometry.parameters.radiusTop);
  assert.equal(arm.material.color.getHex(), 0x3a4350);
  assert.equal(arm.castShadow, true);
  for (const frame of [0, 1, 2, 3]) {
    studio.show(frame);
    studio.object.updateMatrixWorld(true);
    assert.equal(arm.visible, frame === 0 || frame === 3);
    if (!arm.visible) continue;
    assert.ok(arm.localToWorld(vector(0, -0.5, 0)).distanceTo(vector(...(frame ? b : a))) < 1e-7);
    assert.ok(arm.localToWorld(vector(0, 0.5, 0)).distanceTo(vector(...(frame ? a : b))) < 1e-7);
  }
  studio.tint(true);
  assert.notEqual(arm.material.color.getHex(), 0x3a4350);
  studio.tint(false);
  assert.equal(arm.material.color.getHex(), 0x3a4350);
  let disposed = 0;
  arm.geometry.addEventListener('dispose', () => disposed++);
  studio.dispose();
  assert.equal(disposed, 1);
});

test('the shadow frustum contains a translated swing and its floor, including empty captures', () => {
  for (const box of [bounds, new THREE.Box3()]) {
    const studio = createStudio(THREE, [], box, -1);
    const key = studio.object.getObjectByName('Key');
    assert.ok(key.castShadow && studio.object.getObjectByName('Floor').receiveShadow);
    studio.object.updateMatrixWorld(true);
    key.shadow.updateMatrices(key);
    const camera = key.shadow.camera;
    assert.ok(Number.isFinite(camera.far) && camera.far > camera.near);
    for (const x of [4, 10]) for (const y of [-9, -5]) for (const z of [-1, 3]) {
      if (!box.isEmpty()) assert.ok(vector(x, y, z).project(camera).toArray().every((n) => Math.abs(n) <= 1));
    }
    studio.dispose();
  }
});

test('a partial recording keeps a neutral torso, a stable head size and distinct sides', () => {
  const studio = createStudio(THREE, [
    track('Head', [0, 0, 2]), track('Pelvis', [0, 0, 1]), track('UprBody', [0, 0, 1.7]),
    track('RUprArm', [0, -0.2, 1.6]), track('LUprArm', [0, 0.2, 1.6]),
  ], bounds, 0);
  studio.show(0);
  studio.tint(true);
  const part = (name) => studio.object.getObjectByName(name);
  assert.equal(part('Head').scale.y, 0.11);
  assert.equal(part('Pelvis-UprBody').material.color.getHex(), 0x8a94a3);
  assert.ok(part('UprBody').scale.z < 0.5, 'shoulder rounding leaves the neck visible');
  assert.notEqual(part('RUprArm').material.color.getHex(), part('LUprArm').material.color.getHex());
  studio.dispose();
});

test('losing the pelvis leaves no shoulder orientation from the last rendered frame', () => {
  const studio = createStudio(THREE, [
    track('UprBody', [1, 0, 1], [1, 0, 1]), track('Pelvis', [0, 0, 0], null),
  ], bounds, 0);
  const shoulder = studio.object.getObjectByName('UprBody');
  studio.show(1);
  const direct = shoulder.quaternion.clone();
  studio.show(0);
  studio.show(1);
  assert.equal(studio.object.getObjectByName('Pelvis-UprBody').visible, false);
  assert.ok(shoulder.quaternion.equals(direct));
  studio.dispose();
});

test('the same shadow key and fill follow each backdrop without accumulating lights', () => {
  const studio = createStudio(THREE, [], bounds, 0);
  const key = studio.object.getObjectByName('Key');
  const fill = studio.object.children.find((part) => part.isHemisphereLight);
  for (const mode of BACKDROP_MODES) {
    const spec = resolveBackdrop(mode);
    studio.setBackdrop(spec);
    assert.equal(studio.object.children.filter((part) => part.isLight).length, 2);
    assert.equal(key.intensity, spec.lighting.sunIntensity);
    assert.equal(fill.intensity, spec.lighting.hemisphereIntensity);
    assert.equal(studio.object.getObjectByName('Floor').visible, !spec.fairway.visible);
  }
  studio.dispose();
});
