/** Trace segmentation, status rail and hover diagnostics (#17960). */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';

import * as traces from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { createTraceView } from '../../../src/motion_capture/swinglab_viewer/trace_view.mjs';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';

const { FRAME_STATUS: S } = traces;

/** One item moving 1 cm per frame along X; `missing` frames are blank cells. */
function capture(n, missing = [], { item = 'Club', units = 'cms', rate = 100 } = {}) {
  const rows = Array.from({ length: n }, (_, f) => (missing.includes(f) ? '\t\t' : `${f}\t0\t100`));
  return parseRW3([
    '[Units]', units, '[Sample Rate]', String(rate), '[Samples]', String(n),
    '[Data]', `${item}|X\t${item}|Y\t${item}|Z`, ...rows,
  ].join('\n'));
}
const span = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

test('a trace breaks at every invalid frame and restarts on recovery', () => {
  const track = traces.buildTrack(capture(20, [5, 6, 12]), 'Club');
  assert.deepEqual(track.segments, [{ start: 0, end: 4 }, { start: 7, end: 11 }, { start: 13, end: 19 }]);
  assert.ok(Math.abs(track.positions[3 * 19] - 0.19) < 1e-6, 'positions are metres');
});

test('no drawn edge ever joins samples from the two sides of a gap', () => {
  const missing = [3, 9, 10, 11, 12, 13, 14, 15];
  const track = traces.buildTrack(capture(30, missing), 'Club');
  const range = { start: 0, count: 0 };
  for (let to = 0; to < 30; to++) {
    for (const from of [0, Math.max(0, to - 8)]) {
      for (const segment of track.segments) {
        traces.clipSegment(segment, from, to, range);
        for (let i = range.start; i + 1 < range.start + range.count; i++) {
          assert.ok(track.valid[i] && track.valid[i + 1], `edge ${i}-${i + 1} touches a gap`);
          assert.ok(i >= from && i + 1 <= to, 'edge outside the playback window');
        }
      }
    }
  }
});

test('a single recovered sample is kept as an isolated point, not an edge', () => {
  const track = traces.buildTrack(capture(9, [3, 5]), 'Club');
  assert.deepEqual(track.segments[1], { start: 4, end: 4 });
});

test('one to five interior frames are a short gap; longer or edge gaps are dropouts', () => {
  const five = traces.buildTrack(capture(30, span(10, 14)), 'Club');
  assert.deepEqual(five.gaps, [{ start: 10, end: 14, status: S.SHORT_GAP }]);
  const six = traces.buildTrack(capture(30, span(10, 15)), 'Club');
  assert.deepEqual(six.gaps, [{ start: 10, end: 15, status: S.DROPOUT }]);
  const edges = traces.buildTrack(capture(30, [0, 1, 29]), 'Club');
  assert.deepEqual(edges.gaps.map((g) => g.status), [S.DROPOUT, S.DROPOUT]);
  assert.equal(five.status[9], S.TRACKED);
  assert.equal(five.status[10], S.SHORT_GAP);
});

test('a track with no valid frame is one dropout and draws nothing', () => {
  const track = traces.buildTrack(capture(4, [0, 1, 2, 3]), 'Club');
  assert.deepEqual(track.segments, []);
  assert.deepEqual(track.gaps, [{ start: 0, end: 3, status: S.DROPOUT }]);
});

test('the rail shows the worst joint and never loses a one-frame dropout', () => {
  const a = traces.buildTrack(capture(1000, [500]), 'Club');
  const b = traces.buildTrack(capture(1000, span(700, 720)), 'Club');
  const worst = traces.worstStatus([a, b]);
  assert.equal(worst[500], S.SHORT_GAP);
  assert.equal(worst[710], S.DROPOUT);
  const columns = traces.railColumns(worst, 50);
  assert.equal(columns.length, 50);
  assert.equal(columns[25], S.SHORT_GAP);
  assert.equal(columns[35], S.DROPOUT);
  assert.equal(columns[0], S.TRACKED);
  assert.equal(traces.railColumns(new Uint8Array(3), 10).length, 10);
});

test('next gap moves forward, then wraps, and is null for a clean capture', () => {
  const { gaps } = traces.buildTrack(capture(40, [5, 6, 20]), 'Club');
  assert.equal(traces.nextGap(gaps, 0).start, 5);
  assert.equal(traces.nextGap(gaps, 5).start, 20);
  assert.equal(traces.nextGap(gaps, 20).start, 5);
  assert.equal(traces.nextGap([], 3), null);
});

test('hover text states what was measured and names the gap', () => {
  const track = traces.buildTrack(capture(30, span(10, 12)), 'Club');
  assert.equal(traces.describeFrame(track, 4, 100), 'Club · frame 4 · 0.0400 s · tracked · 0.040, 0.000, 1.000 m · trace 1 of 2');
  assert.equal(traces.describeFrame(track, 11, 100), 'Club · frame 11 · 0.1100 s · short gap, no measurement · frames 10–12 (3)');
  assert.match(traces.describeFrame(track, 11, null), /no clock/);
});

test('hover picks the nearest visible sample inside the radius only', () => {
  const track = traces.buildTrack(capture(30, [10]), 'Club');
  const project = (x, y, z, out) => { out.x = x * 1000; out.y = 0; return true; };
  const hit = traces.pickSample([track], project, { x: 121, y: 3, radius: 12, from: 0, to: 29 });
  assert.equal(hit.frame, 12);
  assert.equal(hit.track, track);
  assert.equal(traces.pickSample([track], project, { x: 121, y: 50, radius: 12, from: 0, to: 29 }), null);
  assert.notEqual(traces.pickSample([track], project, { x: 100, y: 0, radius: 12, from: 0, to: 29 }).frame, 10);
});

test('preconditions fail with a reason', () => {
  const parsed = capture(5);
  assert.throws(() => traces.buildTrack(parsed, 'Nope'), /lacks X, Y, Z/);
  assert.throws(() => traces.buildTrack(capture(5, [], { units: 'furlongs' }), 'Club'), /units/);
  assert.throws(() => traces.buildTrack({ ...parsed, unitScaleMeters: 0 }, 'Club'), /units/);
  for (const radius of [-1, NaN, Infinity, true, false, null, '', '12', undefined]) {
    assert.throws(() => traces.pickSample([], () => null, { x: 0, y: 0, radius, from: 0, to: 0 }), RangeError, String(radius));
  }
  assert.throws(() => traces.railColumns(new Uint8Array(4), 0), RangeError);
  assert.throws(() => traces.worstStatus([]), RangeError);
  const track = traces.buildTrack(parsed, 'Club');
  assert.throws(() => traces.describeFrame(track, 5, 100), RangeError);
});

test('the scene gets one THREE.Line per measured run, clipped to playback', () => {
  const THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
  const track = traces.buildTrack(capture(20, [5, 7, 12]), 'Club');
  const view = createTraceView(THREE, track, 0xffb454);
  assert.deepEqual(view.object.children.map((child) => child.type), ['Line', 'Points', 'Line', 'Line']);
  assert.equal(new Set(view.object.children.map((c) => c.geometry.attributes.position)).size, 1, 'one shared buffer');
  assert.deepEqual(view.object.children.map((c) => c.geometry.drawRange.count), [5, 1, 4, 7], 'no gap is bridged before the first show()');
  view.show(2, 9);
  const drawn = view.object.children.filter((c) => c.visible).map((c) => c.geometry.drawRange);
  assert.deepEqual(drawn, [{ start: 2, count: 3 }, { start: 6, count: 1 }, { start: 8, count: 2 }]);
  view.dispose();
});
