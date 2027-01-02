import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync } from 'node:fs';
import { buildSwingLabHtml } from '../../../src/motion_capture/swinglab_viewer/build.mjs';
import { resolveSwingLabHtml } from './swinglab_browser_controls.mjs';
import { FRAME_STATUS, buildTrack, describeFrame } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { fillTrack } from '../../../src/motion_capture/swinglab_viewer/gap_fill.mjs';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const page = readFileSync(resolveSwingLabHtml(buildSwingLabHtml, {baseDir:mkdtempSync(join(tmpdir(),'frame-'))}), 'utf8');
const code = page.split('/* frame-start */')[1].split('/* frame-end */')[0];
const {resolveFrame: resolve, applyFrameRotation: rotate} = Function(code+';return {resolveFrame,applyFrameRotation}')();
const track = (item,x,y,z) => ({item,positions:Float32Array.of(x,y,z),valid:[1],frames:1,status:[0],segments:[{end:0}]});

test('signed screen axes and overrides', () => {
  assert.equal(resolve([], {y_screen:'Y',x_screen:'Z'}).target,'+Z');
  for (const up of ['bad','-X']) assert.throws(()=>resolve([], {}, {up,target:'+X'}), RangeError);
  const state = resolve([], {Y_SCREEN:'+Z'}, {up:'+Y',target:'+X',confirmed:true});
  assert.match(state.warnings.join(' '),/Y_SCREEN.*\+Z.*\+Y/);
});

test('segment weighting and handedness', () => {
  const tracks = [track('Head',0,1.8,0),track('Golfer:LUprArm',.4,1,0),track('LSHO',.4,1,0),
    track('RUprArm',-.4,1,0),track('LeftBallOfFoot',0,0,.45),track('RANK',0,0,-.45)];
  assert.equal(resolve(tracks,{}).target,'+Z');
  assert.equal(resolve(tracks,{golfer_handedness:'left'}).target,'-Z');
});

test('opening dropout, fallback, warning and confirmation', () => {
  const head = {...track('Head',0,0,0),frames:2,valid:[0,1],positions:[0,0,0,0,1.8,0]};
  const tracks = [head,track('LFoot',0,0,0)];
  assert.match(resolve(tracks,{Y_SCREEN:'+Z'}).warnings.join(),/\+Z.*\+Y/);
  head.valid[0]=1;
  head.positions[0]=NaN;
  assert.match(resolve(tracks,{}).warnings.join(),/Y_SCREEN missing/);
  assert.deepEqual(resolve(tracks,{}, {up:'+Y',target:'+X',confirmed:true}).warnings,[]);
  assert.equal(resolve([], {X_SCREEN:'-Y'}).target,'+X');
});

test('render rotation preserves the original sample', () => {
  const src = track('Head',.2,-.3,1.8);
  const [out] = rotate([src],resolve([],{}).matrix);
  assert.ok(Math.abs(out.positions[1]-1.8)<1e-6);
  assert.notEqual(out.positions,src.positions);
  assert.match(describeFrame(out,0,120),/0\.200, -0\.300, 1\.800 m/);
});

test('an interpolated sample is rotated for the scene but read out in source axes', () => {
  const rows = Array.from({length:20},(_,f)=>f===10 ? '\t\t' : `${f/100}\t-0.3\t1.8`);
  const parsed = parseRW3(['[Units]','m','[Data]','Head|X\tHead|Y\tHead|Z',...rows].join('\n'));
  const filled = fillTrack(buildTrack(parsed,'Head'),240);
  const [out] = rotate([filled],resolve([filled],{}).matrix);
  assert.equal(out.status[10],FRAME_STATUS.INTERPOLATED);
  assert.equal(out.valid[10],0);
  assert.ok(Math.abs(out.positions[31]-1.8)<1e-6);
  assert.match(describeFrame(out,10,240),/interpolated, not measured · 0\.100, -0\.300, 1\.800 m · frames 10–10 \(1\) · confidence/);
});
