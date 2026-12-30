import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { describeFrame } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('offline +Y anatomy overrides Y_SCREEN=+Z and warns', () => {
  const page = readFileSync(buildSwingLabHtml({baseDir:mkdtempSync(join(tmpdir(),'frame-'))}), 'utf8');
  assert.ok(page.includes('Validation Inspector'));
  const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
  const resolve = Function(code + ';return resolveFrame')();
  const track = (item, y) => ({ item, positions:[0,y,0], valid:[1], frames:1 });
  const state = resolve([track('Head',1.8),track('LFoot',0)], {Y_SCREEN:'+Z'});
  const fallback = resolve([track('Head',1.8),track('LFoot',0)], {});
  assert.equal(fallback.matrix[1][1],1);
  assert.equal(state.matrix[1][1],1);
  assert.match(state.warnings.join(' '),/Y_SCREEN.*\+Z.*\+Y/);
});

test('rotated +Z-up render frame keeps original source coordinates in describeFrame', () => {
  const page = readFileSync(buildSwingLabHtml({baseDir:mkdtempSync(join(tmpdir(),'frame-'))}), 'utf8');
  const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
  const { resolveFrame, applyFrameRotation } = Function(code + ';return { resolveFrame, applyFrameRotation }')();
  const mk = (item, xyz) => ({
    item,
    positions: new Float32Array(xyz),
    valid: new Uint8Array([1]),
    status: new Uint8Array([0]),
    segments: [{ start: 0, end: 0 }],
    gaps: [],
    frames: 1,
  });
  const tracks = [mk('Head', [0.2, -0.3, 1.8]), mk('LFoot', [0.2, -0.3, 0.0]), mk('RFoot', [-0.2, -0.3, 0.0])];
  const state = resolveFrame(tracks, { Y_SCREEN: '+Z', X_SCREEN: '+X' });
  applyFrameRotation(tracks, state.matrix);
  assert.ok(Math.abs(tracks[0].positions[1] - 1.8) < 1e-6);
  const summary = describeFrame(tracks[0], 0, 120);
  assert.match(summary, /0\.200, -0\.300, 1\.800 m/);
});

test('resolveFrame recognizes upper-arm, ball-of-foot, and namespaced labels', () => {
  const page = readFileSync(buildSwingLabHtml({baseDir:mkdtempSync(join(tmpdir(),'frame-'))}), 'utf8');
  const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
  const resolve = Function(code + ';return resolveFrame')();
  const track = (item, xyz) => ({ item, positions: xyz, valid: [1], frames: 1 });
  const state = resolve([
    track('Golfer:Head', [0, 0, 1.8]),
    track('Golfer:LeftBallOfFoot', [0, 0, 0]),
    track('Golfer:LUprArm', [0, 0.25, 1.4]),
    track('Golfer:RUprArm', [0, -0.25, 1.4]),
  ], {});
  assert.equal(state.up, '+Z');
  assert.equal(state.target, '+Y');
});

test('resolveFrame falls back across full capture when opening window has marker dropout', () => {
  const page = readFileSync(buildSwingLabHtml({ baseDir: mkdtempSync(join(tmpdir(), 'frame-')) }), 'utf8');
  const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
  const resolve = Function(code + ';return resolveFrame')();
  const makeTrack = (item, frames, xyz, dropoutFrames = 0, badValue = Number.NaN) => {
    const positions = new Float32Array(frames * 3);
    const valid = new Uint8Array(frames);
    for (let f = 0; f < frames; f++) {
      if (f < dropoutFrames) {
        positions[3 * f] = badValue;
        positions[3 * f + 1] = badValue;
        positions[3 * f + 2] = badValue;
        valid[f] = Number.isFinite(badValue) ? 0 : 1;
      } else {
        positions[3 * f] = xyz[0];
        positions[3 * f + 1] = xyz[1];
        positions[3 * f + 2] = xyz[2];
        valid[f] = 1;
      }
    }
    return { item, positions, valid, frames };
  };

  // 300-frame capture: Head blank for the entire 30-frame opening window, contradictory Y_SCREEN=+Z
  const state300 = resolve([
    makeTrack('Head', 300, [0, 1.8, 0], 30, 0),
    makeTrack('LeftFoot', 300, [0.2, 0, 0], 0),
    makeTrack('RightFoot', 300, [-0.2, 0, 0], 0),
  ], { Y_SCREEN: '+Z' });
  assert.equal(state300.up, '+Y');
  assert.equal(state300.matrix[1][1], 1);
  assert.match(state300.warnings.join(' '), /Y_SCREEN.*\+Z.*\+Y/);

  // 100-frame capture: Head has non-finite values in opening 10 frames, no Y_SCREEN
  const tracks100 = [
    makeTrack('Head', 100, [0, 1.8, 0], 10, Number.NaN),
    makeTrack('LeftFoot', 100, [0.2, 0, 0], 0),
    makeTrack('RightFoot', 100, [-0.2, 0, 0], 0),
  ];
  const state100 = resolve(tracks100, {});
  assert.equal(state100.up, '+Y');
  assert.match(state100.warnings.join(' '), /Y_SCREEN missing/);
  const confirmed = resolve(tracks100, {}, { up: '+Y', target: '+X', confirmed: true });
  assert.deepEqual(confirmed.warnings, []);

  // Missing head/foot markers with no Y_SCREEN defaults to (+Z, +X) matching Python
  const fallback = resolve([
    makeTrack('LSHO', 10, [0, 0.25, 1.4], 0),
    makeTrack('RSHO', 10, [0, -0.25, 1.4], 0),
  ], { X_SCREEN: '-Y' });
  assert.equal(fallback.up, '+Z');
  assert.equal(fallback.target, '+X');
});
