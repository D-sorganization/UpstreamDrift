import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { defaultGrip, saveGrip, reloadGrip, resetGrip, faceAngle, squareClub, createGripRig } from '../../../src/motion_capture/swinglab_viewer/grip.mjs';

test('independent settings round trip and reset without aliasing or stale values', () => {
  const store = new Map(), storage = {getItem:k=>store.get(k)??null,setItem:(k,v)=>store.set(k,v)};
  const settings={...defaultGrip(),lead:15,trail:-15,club:23};
  saveGrip(storage,settings);
  assert.deepEqual(reloadGrip(storage),settings);
  assert.deepEqual(defaultGrip(),{version:1,lead:0,trail:0,club:0});
  assert.notEqual(defaultGrip(),defaultGrip());
  assert.deepEqual(reloadGrip({getItem:()=>null}),defaultGrip());
  assert.deepEqual(resetGrip(storage),defaultGrip());
  assert.deepEqual(reloadGrip(storage),defaultGrip());
});

test('reject invalid persisted and live controls without changing storage', () => {
  for(const patch of [{lead:NaN},{trail:31},{club:181},{lead:true},{version:2},{trail:'15'},{unknown:0}]) {
    let writes=0;
    assert.throws(()=>saveGrip({setItem:()=>writes++},{...defaultGrip(),...patch}),/grip/i);
    assert.equal(writes,0);
  }
  for(const text of ['null','{}','{"version":2}', 'bad', '{"version":1,"lead":0,"trail":0,"club":null}'])
    assert.throws(()=>reloadGrip({getItem:()=>text}),/grip/i);
});

test('face azimuth uses target direction, preserves sign, rejects vertical faces', () => {
  assert.equal(faceAngle([1,0,0],[1,0,0]),0);
  assert.ok(Math.abs(faceAngle([1,1,0],[1,0,0])-45)<1e-10);
  assert.ok(Math.abs(faceAngle([1,-1,0],[1,0,0])+45)<1e-10);
  assert.equal(faceAngle([0,0,1],[1,0,0]),null);
  assert.throws(()=>faceAngle([NaN,0,0],[1,0,0]),/finite/i);
});

test('square solution uses the shaft axis and reports unreachable forward face', () => {
  assert.ok(Math.abs(squareClub([1,1,0],[0,0,1],[1,0,0])+45)<1e-10);
  assert.ok(Math.abs(squareClub([1,0,0],[0,0,1],[0,1,0])-90)<1e-10);
  assert.equal(squareClub([0,0,1],[0,0,1],[1,0,0]),null);
  assert.throws(()=>squareClub([1,0,0],[0,0,0],[1,0,0]),/shaft/i);
});

test('grip transforms keep shaft points fixed and rotate each hand independently', () => {
  const ctx={};
  runInNewContext(readFileSync(new URL('../../../src/apps/putting_studio/vendor/three.min.js',import.meta.url),'utf8'),ctx);
  const T=ctx.THREE, identity=new T.Matrix4().toArray();
  const manifest={bodies:[{name:'club',joints:[{name:'LWInputX'}]}, {name:'shaft',parent:1,pos:[0,0,0],quat:[1,0,0,0],joints:[{name:'shaft_bend_x_0'}]}],frames:{Grip:{body:1,pos:[0,0,0]},LW:{body:1,pos:[0,0,0],quat:[1,0,0,0]}}};
  const native=(pose,offsets={})=>({bodies:{club:offsets.club?.toArray()||identity},frames:{LW:identity}});
  const rig=createGripRig(T,manifest,native), settings={...defaultGrip(),lead:15,trail:-15,club:20};
  const world=rig.evaluate({},settings);
  const point=new T.Vector3(0,2,0).applyMatrix4(new T.Matrix4().fromArray(world.bodies.club));
  assert.ok(point.distanceTo(new T.Vector3(0,2,0))<1e-12);
  const lead=rig.handMatrix(world,'lead',settings), trail=rig.handMatrix(world,'trail',settings);
  assert.ok(lead.elements.every((v,i)=>Math.abs(v-identity[i])<1e-12));
  const relative=lead.clone().invert().multiply(trail);
  assert.ok(Math.abs(new T.Vector3(1,0,0).applyMatrix4(relative).z+.5)<1e-12);
  assert.ok(world.frames.LW.every((v,i)=>Math.abs(v-identity[i])<1e-12));
  assert.throws(()=>rig.evaluate({},{...settings,lead:Infinity}),/grip/i);
});
test('the digitized face keeps its address polarity through a half turn',async()=>{
  const {planeDirection}=await import('../../../src/motion_capture/swinglab_viewer/grip.mjs');
  assert.deepEqual(planeDirection([0,0,0],[0,1,0],[0,0,1],1),[1,0,0]);
  assert.equal(planeDirection([0,0,0],[0,-1,0],[0,0,1],1)[0],-1);
  assert.equal(planeDirection([0,0,0],[0,0,0],[0,0,1],1),null);
});
