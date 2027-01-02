import assert from 'node:assert/strict';
import test from 'node:test';
import { createPlaybackStep, playbackAdvance } from '../../../src/motion_capture/swinglab_viewer/playback.mjs';

test('playback follows its clock and does not catch up a blocked main thread', () => {
  assert.equal(playbackAdvance(500, 240, 0.1), 12);
  assert.equal(playbackAdvance(1000, 240, 0.1), 12);
  assert.equal(playbackAdvance(-5, 240, 1), 0);
  assert.equal(playbackAdvance(20, 240, 1), 4.8);
});

test('playback loop preserves wall-clock speed across synchronous frame work and caps long stalls', () => {
  let clock = 1000;
  const frames = [];
  let ended = 0;
  const step = createPlaybackStep({
    startTime: clock,
    startFrame: 0,
    lastFrame: 240,
    sampleRate: 240,
    speed: 1,
    onFrame: (frame) => {
      frames.push(frame);
      // Simulate synchronous fitting/skinning work taking half of the frame interval.
      clock += 50;
    },
    onEnd: () => { ended += 1; },
  });

  // Two 100 ms intervals (24 frames each at 240 Hz, 1x), despite 50 ms spent inside onFrame.
  assert.equal(step(1100), true);
  assert.equal(step(1200), true);
  assert.deepEqual(frames, [24, 48]);

  // A 1000 ms stall is capped at 500 ms (120 frames, not 240).
  assert.equal(step(2200), true);
  assert.equal(frames.at(-1), 168);

  // Reaching or passing lastFrame ends playback.
  assert.equal(step(2600), false);
  assert.equal(ended, 1);
});

test('playback loop wraps from lastFrame to 0 when started at the end', () => {
  const frames = [];
  const step = createPlaybackStep({
    startTime: 0,
    startFrame: 100,
    lastFrame: 100,
    sampleRate: 240,
    speed: 0.25,
    onFrame: (frame) => frames.push(frame),
    onEnd: () => assert.fail('should not end immediately'),
  });
  assert.equal(step(500), true);
  assert.deepEqual(frames, [30]);
});

