import assert from 'node:assert/strict';
import test from 'node:test';
import {readCapture} from '../../../src/motion_capture/swinglab_viewer/capture.mjs';

test('club face is offset from its sensor and gaps stay missing', () => {
  const points = ['0 0 0 0 0 0','0 0 0 0 0 -95',...Array(4).fill('0 0 0 0 0 -100')].join(' ').replaceAll(' ','\t');
  const header = 'X Y Z Xx Xy Xz Yx Yy Yz'.split(' ').map(k=>'Club|'+k).join('\t');
  const row = '0\t0\t100\t1\t0\t0\t0\t1\t0';
  const text = '[Units]\ncm\n[Digitize Points]\n'+points+'\n[Data]\n'+header+'\n'+row+'\nNaN'+row.slice(1);
  const {frames} = readCapture(new TextEncoder().encode(text).buffer);
  assert.deepEqual(frames[0].Clubhead,[0,0,0]);
  assert.equal(frames[1].Clubhead,undefined);
});

test('reject a truncated C3D', () => {
  assert.throws(()=>readCapture(new Uint8Array([2,80]).buffer), /C3D/);
});

test('C3D retains extra channels and masks occluded samples', () => {
  const bytes=new Uint8Array(1056), d=new DataView(bytes.buffer);
  bytes.set([2,80,2,0,0,0,1,0,1]);bytes[515]=84;
  d.setFloat32(12,-1,true);d.setUint16(16,3,true);d.setFloat32(20,120,true);
  bytes.set([5,255,80,79,73,78,84,2,0,6,1,76,65,66,69,76,83,0,0,255,2,4,2],516);
  bytes.set(new TextEncoder().encode('WEP3TEST'),539);
  d.setFloat32(1024,123,true);d.setFloat32(1052,-1,true);
  const {data,frames}=readCapture(bytes.buffer);
  assert.deepEqual(data.items,['WEP3','TEST']);
  assert.equal(frames[0].Clubhead[0],.123);
  assert.ok(Number.isNaN(data.rows[0][3]));
});
