import assert from 'node:assert/strict';
import test from 'node:test';
import { parseCoaching, shaftNormal, stretchLine } from '../../../src/motion_capture/swinglab_viewer/coaching.mjs';

const plane = { kind: 'plane', at: [1, 2, 3], vector: [0, 0, 1], text: '<img onerror=alert(1)>', color: '#ff7040', frame: 2, persistent: false, visible: true, landmark: 'P4' };
const session = { version: 1, captureId: 'swinglab-demo-v1', frames: 5, entries: [plane, { ...plane, kind: 'note', at: null, vector: null, persistent: true, landmark: '' }] };
test('frame geometry and swing notes survive JSON without interpreting labels', () => {
  assert.deepEqual(parseCoaching(JSON.stringify(session), 5, session.captureId), session);
});
test('reject malformed, out-of-range and degenerate sessions before replacing the scene', () => {
  for (const patch of [{ at: [NaN, 2, 3] }, { at: [Infinity, 0, 0] }, { at: ['1', 0, 0] },
    { vector: [0, 0, 0] }, { vector: [1, 2] }, { kind: 'line', vector: [0, 0, 0] },
    { frame: 5 }, { frame: -1 }, { persistent: 1 }, { color: 'red' }, { landmark: 'P11' }, { kind: 'html' }]) {
    assert.throws(() => parseCoaching(JSON.stringify({ ...session, entries: [{ ...plane, ...patch }] }), 5, session.captureId));
  }
  for (const bad of ['{', 'null', '[]', JSON.stringify(session).replace('[1,2,3]', '[1e999,2,3]')]) assert.throws(() => parseCoaching(bad, 5, session.captureId));
  assert.throws(() => parseCoaching(JSON.stringify(session), 6, session.captureId));
  assert.throws(() => parseCoaching(JSON.stringify(session), 5, 'another-capture'));
  assert.throws(() => parseCoaching(JSON.stringify({ ...session, captureId: undefined }), 5, session.captureId));
});

test('a shaft plane contains the shaft and the target line', () => {
  const shaft = [0.3, -0.6, 0.8], normal = shaftNormal(shaft), dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
  assert.ok(Math.abs(Math.hypot(...normal) - 1) < 1e-12);
  assert.ok(Math.abs(dot(normal, shaft)) < 1e-12 && Math.abs(dot(normal, [1, 0, 0])) < 1e-12);
  for (const bad of [[1, 0, 0], [0, 0, 0], [NaN, 0, 1], [1, 1e-12, 0]]) assert.throws(() => shaftNormal(bad), RangeError);
});
test('an extended line keeps its direction and passes one length beyond both points', () => {
  assert.deepEqual(stretchLine([1, 2, 3], [0.5, 0, -1]), { at: [0.5, 2, 4], vector: [1.5, 0, -3] });
});

test('guides reuse shapes and dispose only after the final instance is removed', async () => {
  const { createRequire } = await import('node:module');
  const three = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
  const { coachingLayer } = await import('../../../src/motion_capture/swinglab_viewer/coaching.mjs');
  const scene = new three.Scene(), layer = coachingLayer(three, scene);
  const line = { ...plane, kind: 'line', vector: [1, 0, 0], persistent: true };
  const entries = [plane, { ...plane }, line, { ...plane, kind: 'pin', vector: null }];
  entries.forEach(layer.add);
  const [a, b, segment] = scene.children;
  assert.equal(a.geometry, b.geometry);
  assert.deepEqual(segment.position.toArray(), [1.5, 2, 3]);
  layer.show(0);
  assert.deepEqual(scene.children.map(c => c.visible), [false, false, true, false]);
  layer.show(2);
  assert.ok(scene.children.every(c => c.visible));
  let freed = 0;
  a.geometry.addEventListener('dispose', () => freed++);
  layer.remove(plane);
  assert.equal(freed, 0);
  entries.slice(1).forEach(layer.remove);
  assert.equal(freed, 1);
  assert.equal(scene.children.length, 0);
});
