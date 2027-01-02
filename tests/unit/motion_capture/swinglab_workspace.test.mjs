import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {defaultGrip,validateGrip,saveGrip,reloadGrip,faceAngle} from '../../../src/motion_capture/swinglab_viewer/grip.mjs';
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
test('Reset Grip leaves the saved settings until Save',()=>{
  const ids=new Map(), writes=[];
  const $=id=>ids.get(id)??ids.set(id,{options:[],add(){},value:'',open:false}).get(id);
  const context={$,Option:class{},defaultGrip,validateGrip,saveGrip,reloadGrip,faceAngle:()=>null,
    localStorage:{getItem:()=>null,setItem:(...args)=>writes.push(args)},show(){},swing:{},mixer:{}};
  runInNewContext(read('grip_controls.mjs')+'\nsetupGrip();',context);
  $('resetGrip').onclick();
  assert.deepEqual(writes,[]);
  assert.match($('gripMessage').textContent,/saved settings unchanged/i);
});
test('measured data and fit status are visible by default',()=>{
  const html=read('swinglab.html');
  assert.match(html,/id="markers" type="checkbox" checked/);
  const inspector=html.slice(html.indexOf('id="inspector"'),html.indexOf('</details>',html.indexOf('id="inspector"')));
  assert.doesNotMatch(inspector,/id="(markers|fitStatus)"/);
  assert.match(html,/Kinematic replay<\/small>\s*\n?\s*<div id="libraryRow"|class="mixNotice">Kinematic replay/);
});
test('a slow frame neither jumps playback nor restarts the fit from the seed',()=>{
  assert.match(read('app.mjs'),/Math\.min\(PLAY_STEP_MS, now - previous\)/);
  assert.match(read('canonical.mjs'),/nearestPrior\(cache,\s*key\)/);
  const context={};
  runInNewContext(read('canonical.mjs').match(/function nearestPrior[\s\S]*?\n}/)[0]+'\nthis.find=nearestPrior;',context);
  const cache=new Map([[10,'ten'],[12,'twelve']]);
  assert.equal(context.find(cache,20),'twelve');
  assert.equal(context.find(cache,11),'ten');
  assert.equal(context.find(cache,200),undefined);
  assert.equal(context.find(cache,'{"pose":1}'),undefined);
});
