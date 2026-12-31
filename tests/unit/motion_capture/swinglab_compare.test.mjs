/** Two-player comparison: phase alignment, landmark deltas and the split view (#17937). */
import assert from 'node:assert/strict';
import test from 'node:test';

import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { eventPins, ghostFrame } from '../../../src/motion_capture/swinglab_viewer/pins.mjs';
import {
  COMPARE_METRICS, landmarkDeltas, renderViews, splitViewports, syntheticReferenceRW3,
} from '../../../src/motion_capture/swinglab_viewer/compare.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';

/** A club moving at a constant speed along x, plus a lead wrist bent by `bendDeg`. */
function side(count, rate, speed, bendDeg) {
  const a = bendDeg * Math.PI / 180, items = ['Club', 'LForeArm', 'LHand'];
  const subs = ['X', 'Y', 'Z', 'Xx', 'Xy', 'Xz', 'Yx', 'Yy', 'Yz'];
  const rows = Array.from({ length: count }, (_, f) => [
    f * speed / rate, 0, 1, 1, 0, 0, 0, 1, 0,
    0, 0, 1, 1, 0, 0, 0, 1, 0,
    0, 0, 1, Math.cos(a), Math.sin(a), 0, -Math.sin(a), Math.cos(a), 0,
  ].join('\t'));
  const header = items.flatMap((i) => subs.map((s) => `${i}|${s}`)).join('\t');
  const parsed = parseRW3(['[Units]', 'm', '[Sample Rate]', String(rate), '[Data]', header, ...rows].join('\n'));
  return { parsed, tracks: items.map((i) => buildTrack(parsed, i)), pins: eventPins(count).frames };
}
const row = (table, key) => table.find((entry) => entry.key === key);

test('landmarks and phases align across durations and sample rates', () => {
  for (const [countB, rateB] of [[120, 120], [250, 250]]) {
    const a = eventPins(481), b = eventPins(countB); // 2 s at 240 Hz
    b.set(3, Math.round(rateB * 0.4));
    a.frames.forEach((frame, i) => assert.equal(ghostFrame(a, b, frame), b.frames[i], `P${i + 1} at ${rateB} Hz`));
    const middle = Math.round((a.frames[3] + a.frames[4]) / 2);
    assert.ok(Math.abs(ghostFrame(a, b, middle) - (b.frames[3] + b.frames[4]) / 2) <= 1);
  }
});

test('signed deltas are Player A minus reference at all ten landmarks', () => {
  const table = landmarkDeltas(side(481, 240, 30, 40), side(120, 120, 25, 15));
  const speed = row(table, 'speed'), wrist = row(table, 'leadWrist');
  assert.equal(speed.cells.length, 10);
  for (const cell of speed.cells) assert.ok(Math.abs(cell.delta - 5) < 1e-3, `speed delta ${cell.delta}`);
  for (const cell of wrist.cells) assert.ok(Math.abs(cell.delta - 25) < 1e-6, `wrist delta ${cell.delta}`);
  assert.ok(row(table, 'trailWrist').cells.every((c) => c.a === null && c.b === null && c.delta === null));
});

test('ISP force rows stay unavailable until a source is supplied', () => {
  const a = side(20, 100, 10, 10), b = side(20, 100, 10, 10);
  const forces = landmarkDeltas(a, b).filter(({ key }) => key.startsWith('isp'));
  assert.equal(forces.length, 3);
  assert.ok(forces.every((r) => r.cells.every((c) => c.delta === null)));
  const supplied = landmarkDeltas(a, b, [{ key: 'ispX', label: 'ISP Fx', unit: 'N', read: (s) => () => (s === a ? 7 : 3) }]);
  assert.equal(supplied[0].cells[6].delta, 4);
  assert.ok(COMPARE_METRICS.some(({ key }) => key === 'fsp'));
});

test('invalid sides are refused', () => {
  const good = side(20, 100, 10, 10);
  assert.throws(() => landmarkDeltas(good, { ...good, pins: [0, 1] }), RangeError);
  assert.throws(() => landmarkDeltas(null, good), TypeError);
});

test('the synthetic reference differs in duration and rate from the demo and says so', () => {
  const reference = parseRW3(syntheticReferenceRW3());
  assert.equal(reference.rows.length, 120);
  assert.equal(reference.sampleRate, 100);
  assert.match(syntheticReferenceRW3(), /Synthetic/);
});

test('views split by aspect and one renderer is restored after drawing both', () => {
  const wide = splitViewports(1000, 500), tall = splitViewports(400, 700);
  assert.deepEqual(wide.map((v) => [v.x, v.y, v.w, v.h]), [[0, 0, 500, 500], [500, 0, 500, 500]]);
  assert.deepEqual(tall.map((v) => [v.x, v.y, v.w, v.h]), [[0, 0, 400, 350], [0, 350, 400, 350]]);
  assert.throws(() => splitViewports(0, 10), RangeError);
  const calls = [], record = (name) => (...args) => calls.push([name, ...args]);
  const renderer = { setScissorTest: record('test'), setViewport: record('viewport'), setScissor: record('scissor') };
  const a = { visible: true }, b = { visible: false };
  const seen = [];
  renderViews(renderer, 700, [{ ...tall[0], hide: [a, b] }, { ...tall[1], hide: [] }], () => seen.push([a.visible, b.visible]));
  assert.deepEqual(seen, [[false, false], [true, false]]);
  assert.deepEqual([a.visible, b.visible], [true, false]);
  assert.deepEqual(calls.filter(([n]) => n === 'viewport')[0], ['viewport', 0, 350, 400, 350]);
  assert.deepEqual(calls.slice(-3), [['test', false], ['viewport', 0, 0, 400, 700], ['scissor', 0, 0, 400, 700]]);
});
