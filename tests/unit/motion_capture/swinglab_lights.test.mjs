import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { BACKDROP_MODES, resolveBackdrop } from '../../../src/motion_capture/swinglab_viewer/backdrop.mjs';
import { applyBackdropLighting, studioLights } from '../../../src/motion_capture/swinglab_viewer/lights.mjs';
const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
const vector = (x, y, z) => new THREE.Vector3(x, y, z);
const bounds = new THREE.Box3(vector(4, -9, -1), vector(10, -5, 3));
test('the shadow frustum contains a translated swing and its floor, including empty captures', () => {
  for (const box of [bounds, new THREE.Box3()]) {
    const object = new THREE.Group();
    const {key, ground} = studioLights(THREE, object, box, -1);
    assert.ok(key.castShadow && ground.receiveShadow);
    object.updateMatrixWorld(true);
    key.shadow.updateMatrices(key);
    const camera = key.shadow.camera;
    assert.ok(Number.isFinite(camera.far) && camera.far > camera.near);
    for (const x of [4, 10]) for (const y of [-9, -5]) for (const z of [-1, 3]) {
      if (!box.isEmpty()) assert.ok(vector(x, y, z).project(camera).toArray().every((n) => Math.abs(n) <= 1));
    }
    ground.geometry.dispose(); ground.material.dispose();
  }
});
test('the same shadow key and fill follow each backdrop without accumulating lights', () => {
  const object = new THREE.Group();
  const lights = studioLights(THREE, object, bounds, 0);
  for (const mode of BACKDROP_MODES) {
    const spec = resolveBackdrop(mode);
    applyBackdropLighting(lights, spec);
    assert.equal(object.children.filter((part) => part.isLight).length, 2);
    assert.equal(lights.key.intensity, spec.lighting.sunIntensity);
    assert.equal(lights.fill.intensity, spec.lighting.hemisphereIntensity);
    assert.equal(lights.ground.visible, !spec.fairway.visible);
  }
  lights.ground.geometry.dispose(); lights.ground.material.dispose();
});
