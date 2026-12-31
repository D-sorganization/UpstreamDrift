import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { createCenterOverlay } from '../../../src/motion_capture/swinglab_viewer/planes.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';

const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
const tracks = ['Pelvis', 'UprBody'].map(item => buildTrack({
  itemMap: { [item]: { X: 0, Y: 1, Z: 2 } }, unitScaleMeters: 1,
  rows: item === 'Pelvis' ? [[1,2,3], [2,3,4], [3,4,5], [4,5,6]]
    : [[3,4,5], [1,4,6], [NaN,4,5], [5,6,7]],
}, item));
const settings = { confirmed: true, floor: -0.5, address: 1 };

test('require a confirmed scene, a finite floor and both measured address samples', () => {
  for (const invalid of [{confirmed: false}, {confirmed: 1}, {floor: Infinity}, {address: true},
    {address: 0.5}, {address: 2}, {address: 4}]) {
    assert.equal(createCenterOverlay(THREE, tracks, {...settings, ...invalid}), null);
  }
  assert.equal(createCenterOverlay(THREE, tracks.slice(1), settings), null);
  const overflow = tracks[0].positions.slice();
  overflow[0] = Number.MAX_VALUE;
  assert.equal(createCenterOverlay(THREE, [{...tracks[0], positions: overflow}, tracks[1]], settings), null);
});

test('anchor depth and height at address and pool measured ground geometry across seeks', () => {
  const view = createCenterOverlay(THREE, tracks, settings);
  const find = name => view.object.getObjectByName(name);
  view.show(0, 0);
  for (const [name, anchor] of [['Pelvis', [2,3,4]], ['UprBody', [1,4,6]]]) {
    const depth = find(name+' Depth'), height = find(name+' Height');
    assert.deepEqual(depth.position.toArray(), anchor);
    assert.deepEqual(height.position.toArray(), anchor);
    const normal = mesh => new THREE.Vector3(0,0,1).applyQuaternion(mesh.quaternion);
    assert.ok(Math.abs(normal(depth).y) > 0.999999);
    assert.equal(normal(height).z, 1);
  }
  const vertices = name => [...find(name).geometry.attributes.position.array];
  assert.deepEqual(vertices('Pelvis Drop'), [1,2,3, 1,2,-0.5]);
  assert.deepEqual(vertices('Gap'), [1,2,-0.5, 3,4,-0.5]);
  const buffers = new Map();
  view.object.traverse(child => { if (child.geometry) buffers.set(child, child.geometry.attributes.position.array); });
  view.show(0, 1);
  assert.deepEqual(vertices('Gap'), [2,3,-0.5, 1,4,-0.5]);
  view.show(1, 2);
  assert.ok(!find('Gap').visible && !find('UprBody Drop').visible && find('Pelvis Drop').visible);
  view.show(1, 3);
  assert.equal(find('Gap').visible, true);
  const trail = find('UprBody Trail').children;
  assert.deepEqual(trail.map(line => line.geometry.drawRange), [{start:1,count:1}, {start:3,count:1}]);
  assert.equal(trail[1].geometry.attributes.position.getZ(3), -0.5);
  view.show(0, 0);
  assert.equal(trail[1].visible, false);
  let count = 0;
  view.object.traverse(child => {
    if (child.geometry) { count++; assert.equal(child.geometry.attributes.position.array, buffers.get(child)); }
  });
  assert.equal(count, buffers.size);
  view.dispose();
});
