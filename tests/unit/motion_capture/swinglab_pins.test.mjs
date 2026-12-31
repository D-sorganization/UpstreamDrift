import assert from 'node:assert/strict';
import test from 'node:test';

import { eventPins, ghostFrame } from '../../../src/motion_capture/swinglab_viewer/pins.mjs';

test('ten ordered guides, including movable address and finish, reset to their original frames', () => {
  const pins = eventPins(91);
  const defaults = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90];
  assert.deepEqual(pins.frames, defaults);
  pins.set(3, 50);
  pins.set(6, 53);
  assert.deepEqual(pins.frames.slice(3, 7), [50, 51, 52, 53]);
  assert.deepEqual(pins.bounds(3), [3, 50]);
  assert.throws(() => pins.set(3, 51), RangeError);
  assert.equal(pins.frames[3], 50);
  pins.set(0, 12);
  pins.set(9, 79);
  assert.equal(pins.edited(0), true);
  assert.equal(pins.edited(1), false);
  pins.reset();
  assert.deepEqual(pins.frames, defaults);
  assert.equal(pins.edited(3), false);
});

test('invalid edits never corrupt the timeline and short clips cannot invent ten events', () => {
  for (const size of [9, NaN, 10.5]) assert.throws(() => eventPins(size), RangeError);
  const pins = eventPins(10);
  for (const [i, f] of [[-1, 0], [10, 10], [0, -1], [1, 1.5], [2, NaN], [9, 10]]) {
    assert.throws(() => pins.set(i, f), RangeError);
  }
  assert.deepEqual(pins.frames, Array.from({ length: 10 }, (_, i) => i));
});

test('playback maps every paired pin exactly, rounds only at display and never extrapolates', () => {
  const a = eventPins(101), b = eventPins(301);
  a.set(0, 5); a.set(3, 40); a.set(6, 70); a.set(9, 98);
  b.set(3, 90); b.set(6, 240);
  const source = [...a.frames], target = [...b.frames];
  assert.deepEqual(source.map((f) => ghostFrame(a, b, f)), target);
  assert.equal(ghostFrame(a, b, 45), 115);
  assert.equal(ghostFrame(a, b, 4), null);
  assert.equal(ghostFrame(a, b, 99), null);
  assert.deepEqual(a.frames, source);
  assert.deepEqual(b.frames, target);
});
