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
