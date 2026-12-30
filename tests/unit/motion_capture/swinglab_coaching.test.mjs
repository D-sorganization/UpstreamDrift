import assert from 'node:assert/strict';
import test from 'node:test';
import { parseCoaching } from '../../../src/motion_capture/swinglab_viewer/coaching.mjs';

const plane = { kind: 'plane', at: [1, 2, 3], vector: [0, 0, 1], text: '<img onerror=alert(1)>', color: '#ff7040', frame: 2, persistent: false, visible: true, landmark: 'P4' };
const session = { version: 1, frames: 5, entries: [plane, { ...plane, kind: 'note', at: null, vector: null, persistent: true, landmark: '' }] };
test('frame geometry and swing notes survive JSON without interpreting labels', () => {
  assert.deepEqual(parseCoaching(JSON.stringify(session), 5), session);
});
test('reject malformed, out-of-range and degenerate sessions before replacing the scene', () => {
  for (const patch of [{ at: [NaN, 2, 3] }, { at: [Infinity, 0, 0] }, { at: ['1', 0, 0] },
    { vector: [0, 0, 0] }, { vector: [1, 2] }, { kind: 'line', vector: [0, 0, 0] },
    { frame: 5 }, { frame: -1 }, { persistent: 1 }, { color: 'red' }, { landmark: 'P11' }, { kind: 'html' }]) {
    assert.throws(() => parseCoaching(JSON.stringify({ ...session, entries: [{ ...plane, ...patch }] }), 5));
  }
  for (const bad of ['{', 'null', '[]', JSON.stringify(session).replace('[1,2,3]', '[1e999,2,3]')]) assert.throws(() => parseCoaching(bad, 5));
  assert.throws(() => parseCoaching(JSON.stringify(session), 6));
});
