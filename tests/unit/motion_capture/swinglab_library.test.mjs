import test from 'node:test';
import assert from 'node:assert/strict';
import {comparisonPins} from '../../../src/motion_capture/swinglab_viewer/library.mjs';
import {eventPins,ghostFrame} from '../../../src/motion_capture/swinglab_viewer/pins.mjs';

test('comparison aligns distinct estimated top and impact frames without editing source pins',()=>{
  function capture(top,impact) {
    const positions = new Float32Array(120), valid = new Uint8Array(40).fill(1);
    for(let i=0;i<40;i++){
      positions[3*i]=i>=impact?1:0;
      positions[3*i+2]=Math.max(0,1-Math.abs(top-i)/8);
    }
    return {pins:eventPins(40),tracks:[{item:'Club',positions,valid,frames:40}]};
  }
  const a=capture(10,23),b=capture(16,32);
  const x=comparisonPins(a),y=comparisonPins(b);
  assert.equal(ghostFrame(x,y,10),16);
  assert.equal(ghostFrame(x,y,23),32);
  assert.equal(a.pins.edited(6),false);
  a.pins.set(6,25);
  assert.equal(comparisonPins(a).frames[6],25);
  assert.equal(comparisonPins({...b,tracks:[]}),b.pins);
});
