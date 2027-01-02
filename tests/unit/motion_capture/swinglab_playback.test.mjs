import assert from 'node:assert/strict';
import test from 'node:test';
import { playbackAdvance } from '../../../src/motion_capture/swinglab_viewer/playback.mjs';

test('playback follows its clock and does not catch up a blocked main thread', () => {
  assert.equal(playbackAdvance(500, 240, 0.1), 12);
  assert.equal(playbackAdvance(1000, 240, 0.1), 12);
  assert.equal(playbackAdvance(-5, 240, 1), 0);
  assert.equal(playbackAdvance(20, 240, 1), 4.8);
});
