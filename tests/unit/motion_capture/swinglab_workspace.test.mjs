import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const read=name=>readFileSync(new URL('../../../src/motion_capture/swinglab_viewer/'+name,import.meta.url),'utf8');
test('isolation and comparison retain native materials',()=>{
  const source=read('canonical.mjs');
  assert.doesNotMatch(source,/0xb46289|0x53dac8|0xffb358|paint\(layered/);
  assert.match(source,/material.transparent\s*=\s*!splitOn/);
});
test('one workspace retains analytics and covers first paint',()=>{
  const html=read('swinglab.html');
  assert.doesNotMatch(html,/id="closeMix"|\.mixing :is\(header/);
  assert.match(html,/id="startup"/);
  assert.match(read('app.mjs'),/requestAnimationFrame.*startup/);
});
test('grip controls drive the native fit and both hand meshes',()=>{
  for(const id of ['leadGrip','trailGrip','clubRoll','squareFace','gripEvents','saveGrip','reloadGrip','resetGrip'])
    assert.ok(read('swinglab.html').includes('id="'+id+'"'),id);
  assert.match(read('canonical.mjs'),/fitGripFrame\(/);
  assert.match(read('canonical.mjs'),/gripRig.handMatrix\(/);
});
test('startup waits for GPU completion and keeps the first frame available',()=>{
  const app=read('app.mjs');
  assert.ok(app.includes('preserveDrawingBuffer: true'));
  assert.ok(app.indexOf('gl.readPixels(')>app.indexOf('setupLibrary();'));
});
test('the workspace opens compact and reframes isolated arms',()=>{
  assert.ok(read('library.mjs').includes('setCompact(true)'));
  assert.ok(read('app.mjs').includes('studio?.armBounds'));
  assert.ok(read('canonical.mjs').includes('shoulderCaps'));
});
