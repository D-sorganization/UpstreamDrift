import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import * as core from '../../../src/motion_capture/rw3_viewer/core.mjs';
import * as tr from '../../../src/motion_capture/rw3_viewer/traces_rail.mjs';

const THREE_VENDOR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../src/apps/putting_studio/vendor/three.min.js');

function loadVendoredThree() {
  const sandbox = { self: null, window: null };
  sandbox.self = sandbox.window = sandbox;
  vm.runInNewContext(fs.readFileSync(THREE_VENDOR, 'utf8'), sandbox, { filename: THREE_VENDOR });
  return sandbox.THREE;
}

function makeGapCapture() {
  const rows = [];
  for (let f = 0; f < 30; f++) {
    if (f >= 6 && f <= 8) rows.push(`NaN\tNaN\tNaN\t${f}\t5\t50`); // 3f short gap (<=5f)
    else if (f === 12) rows.push(`NaN\tNaN\tNaN\t${f}\t5\t50`); // 1f gap before isolated frame 13
    else if (f >= 14 && f <= 20) rows.push('NaN\tNaN\tNaN\tNaN\tNaN\tNaN'); // 7f dropout (>5f)
    else rows.push(`${f * 2}\t${f}\t${10 + f}\t${f}\t5\t50`);
  }
  return core.parseRW3([
    '[Units]', 'cms', '[Sample Rate]', '200.00', '[Samples]', '30', '[Items]', '2', '[Subitems]', '3',
    '[Data]', 'Club|X\tClub|Y\tClub|Z\tLHand|X\tLHand|Y\tLHand|Z\t', ...rows,
  ].join('\n'), 'gap_unit.rw3');
}

test('WP1: segmented traces break on invalid/dropped frames and emit separate THREE.Line instances', () => {
  const THREE = loadVendoredThree();
  const [clubTrace, handTrace] = tr.buildSegmentedJointTraces(makeGapCapture(), ['Club', 'LHand']);
  assert.deepEqual(clubTrace.segments.map((s) => [s.startFrame, s.endFrame]), [[0, 5], [9, 11], [21, 29]]);
  assert.deepEqual(clubTrace.isolatedFrames, [13]);
  assert.equal(clubTrace.droppedFrames, 11);
  assert.deepEqual(handTrace.segments.map((s) => [s.startFrame, s.endFrame]), [[0, 13], [21, 29]]);

  const group = tr.buildThreeSegmentedTraceGroup(THREE, clubTrace, { color: 0xffc461 });
  assert.equal(group.children.length, 3);
  clubTrace.segments.forEach((seg, i) => {
    const line = group.children[i];
    assert.ok(line instanceof THREE.Line);
    assert.equal(line.geometry.getAttribute('position').count, seg.points.length);
    for (let k = 1; k < seg.frames.length; k++) assert.equal(seg.frames[k], seg.frames[k - 1] + 1);
    assert.deepEqual([line.userData.joint, line.userData.startFrame, line.userData.endFrame], ['Club', seg.startFrame, seg.endFrame]);
  });
});

test('WP1: no-lerp guard rejects tampered non-contiguous segments and enforces DbC preconditions', () => {
  const THREE = loadVendoredThree();
  assert.throws(() => tr.buildThreeSegmentedTraceGroup(THREE, {
    joint: 'Club', segments: [{ segmentIndex: 0, startFrame: 0, endFrame: 5, frames: [0, 5], points: [[0, 0, 0], [10, 0, 0]] }],
  }), /no-lerp-across-gap/i);
  assert.throws(() => tr.buildThreeSegmentedTraceGroup({}, { joint: 'Club', segments: [] }), TypeError);
  assert.throws(() => tr.classifyJointFrameStates(null, 'Club'), TypeError);
  assert.throws(() => tr.classifyCaptureStatusRail(makeGapCapture(), { maxInterpGap: -1 }), RangeError);
  assert.throws(() => tr.findNextGapFrame({ gaps: [] }, -1), RangeError);
});

test('WP1: status rail classifies tracked, <=5f interpolated, and >5f/edge dropout runs with next-gap jump', () => {
  const rail = tr.classifyCaptureStatusRail(makeGapCapture());
  assert.deepEqual([rail.trackedCount, rail.interpolatedCount, rail.dropoutCount], [19, 4, 7]);
  assert.deepEqual(
    rail.gaps.map((g) => [g.state, g.startFrame, g.endFrame, g.length]),
    [['interpolated', 6, 8, 3], ['interpolated', 12, 12, 1], ['dropout', 14, 20, 7]],
  );
  assert.deepEqual([0, 6, 12, 14].map((f) => tr.findNextGapFrame(rail, f)), [6, 12, 14, 6]);
  assert.equal(tr.findNextGapFrame(rail, 14, { wrap: false }), -1);
  assert.equal(tr.findNextGapFrame(rail, 0, { includeInterpolated: false }), 14);

  const edgeDrop = core.parseRW3('[Units]\ncms\n[Sample Rate]\n200\n[Data]\nA|X\tA|Y\tA|Z\nNaN\tNaN\tNaN\nNaN\tNaN\tNaN\n1\t2\t3\n');
  assert.deepEqual(tr.classifyJointFrameStates(edgeDrop, 'A'), ['dropout', 'dropout', 'tracked']);
  assert.deepEqual(tr.classifyJointFrameStates(edgeDrop, 'A', { qualityStates: ['tracked', 'interpolated', 'tracked'] }), ['dropout', 'interpolated', 'tracked']);
});

test('WP1: hover diagnostics cover scrubber and trace segment hit-tests cleanly', () => {
  const projected = [{
    joint: 'Club', segmentIndex: 1, startFrame: 9, endFrame: 11, frames: [9, 10, 11],
    states: ['tracked', 'tracked', 'tracked'],
    projected: [{ sx: 100, sy: 100 }, { sx: 140, sy: 100 }, { sx: 180, sy: 100 }],
  }];
  const hit = tr.hitTestProjectedTraces(projected, 122, 103, 10);
  assert.equal(hit?.joint, 'Club');
  assert.equal(hit?.frame, 10);
  assert.equal(tr.hitTestProjectedTraces(projected, 122, 130, 10), null);
  assert.match(tr.formatHoverDiagnostic(hit, { sampleRate: 200 }).text, /Club seg #2.*frames 9–11/);
  const scrub = tr.formatHoverDiagnostic(
    { kind: 'scrubber', frame: 7, state: 'interpolated', gap: { startFrame: 6, endFrame: 8, length: 3 }, affectedJoints: ['Club'] },
    { sampleRate: 200 },
  );
  assert.match(scrub.text, /Frame #7.*interpolated \(<=5f\).*gap 6–8 \(3f\).*Club/);
});
