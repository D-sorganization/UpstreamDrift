import assert from 'node:assert/strict';
import test from 'node:test';
import {readCapture} from '../../../src/motion_capture/swinglab_viewer/capture.mjs';

function syntheticC3D() {
  const bytes = new Uint8Array(1040), d = new DataView(bytes.buffer);
  bytes.set([2,80,1,0,0,0,1,0,1]); bytes[515] = 84;
  d.setFloat32(12,-1,true); d.setUint16(16,3,true); d.setFloat32(20,120,true);
  return bytes;
}

for (const section of ['Player','Project Name','Program']) {
  test(`RW3 starting with [${section}] remains text`, () => {
    const text = `[${section}]\nSynthetic\n[Units]\ncm\n[Data]\nClub|X\tClub|Y\tClub|Z\n0\t0\t100`;
    assert.equal(readCapture(new TextEncoder().encode(text).buffer).frames.length,1);
  });
}

function parameter(bytes, name, payload, position=525) {
  bytes.set([5,255,80,79,73,78,84],516);
  new DataView(bytes.buffer).setUint16(523,position-523,true);
  bytes.set([name.length,1,...new TextEncoder().encode(name),0,0,...payload],position);
}

for (const [name, mutate] of [
  ['record name and offset', b => { b[516]=127; new DataView(b.buffer).setUint16(645,378,true); b[1023]=1; }],
  ['offset outside parameters', b => { b[516]=1; new DataView(b.buffer).setUint16(519,600,true); }],
  ['parameter header', b => parameter(b,'A',[],1019)],
  ['dimensions', b => parameter(b,'A',[255,255],1017)],
  ['LONG_FRAMES value', b => parameter(b,'LONG_FRAMES',[4,1,1],1005)],
  ['LABELS payload', b => parameter(b,'LABELS',[255,2,255,255])],
  ['UNITS payload', b => parameter(b,'UNITS',[255,1,255],998)],
  ['payload crossing record boundary', b => { parameter(b,'UNITS',[255,1,20]); new DataView(b.buffer).setUint16(532,5,true); }],
]) {
  test(`C3D validates truncated ${name}`, () => {
    const bytes = syntheticC3D(); mutate(bytes);
    assert.throws(() => readCapture(bytes.buffer), error => error instanceof Error && !(error instanceof RangeError) && /C3D parameters/.test(error.message));
  });
}

for (const offset of [12,20]) for (const value of [Infinity,-Infinity,NaN]) {
  test(`C3D rejects non-finite header ${offset}: ${value}`, () => {
    const bytes = syntheticC3D(); new DataView(bytes.buffer).setFloat32(offset,value,true);
    assert.throws(() => readCapture(bytes.buffer), /C3D|rate/);
  });
}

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
