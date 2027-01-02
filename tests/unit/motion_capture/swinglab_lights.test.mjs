/** Exercise the shared studio lights without a WebGL context. */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { studioLights } from '../../../src/motion_capture/swinglab_viewer/lights.mjs';

const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
const vector = (x, y, z) => new THREE.Vector3(x, y, z);

test('the shadow frustum contains a translated swing and its floor, including empty captures', () => {
  const bounds = new THREE.Box3(vector(4, -9, -1), vector(10, -5, 3));
  for (const box of [bounds, new THREE.Box3()]) {
    const group = new THREE.Group();
    const { key, ground } = studioLights(THREE, group, box, -1);
    assert.ok(key.castShadow && ground.receiveShadow);
    assert.equal(group.children.filter((part) => part.isLight).length, 2);
    group.updateMatrixWorld(true);
    key.shadow.updateMatrices(key);
    const camera = key.shadow.camera;
    assert.ok(Number.isFinite(camera.far) && camera.far > camera.near);
    for (const x of [4, 10]) for (const y of [-9, -5]) for (const z of [-1, 3]) {
      if (!box.isEmpty()) assert.ok(vector(x, y, z).project(camera).toArray().every((n) => Math.abs(n) <= 1));
    }
  }
});
