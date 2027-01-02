import test from 'node:test';
import assert from 'node:assert/strict';
import {readCapture} from '../../../src/motion_capture/swinglab_viewer/capture.mjs';

function markers(points){
  const header=Object.keys(points).flatMap(k=>['X','Y','Z'].map(a=>k+'|'+a));
  const text='[Units]\nm\n[Data]\n'+header.join('\t')+'\n'+Object.values(points).flat().join('\t');
  return readCapture(new TextEncoder().encode(text).buffer).frames[0];
}

test('use the distal cluster without extending the club through the floor',()=>{
  const f=markers({'Marker_2:2:1':[0,0,.02],'Marker_3:3:1':[0,0,.4],LWristTop:[0,0,.9]});
  assert.deepEqual(f.Clubhead,[0,0,.02]);
});

test('paired styloids take precedence over dorsal and hand markers',()=>{
  const f=markers({LWRA:[0,0,1],LWRB:[.1,0,1],LHand:[1,0,1],LWristTop:[1,1,1]});
  assert.deepEqual(f.LW,[.05,0,1]);
});

test('surface targets identify body-local offsets only for the available markers',()=>{
  const f=markers({HeadTop:[1,2,3],WaistLeft:[1,1,1],WaistRight:[1,-1,1]});
  assert.deepEqual(f.surfaceMarkers.Head,['HeadTop']);
  assert.deepEqual(f.surfaceMarkers.Hip,['WaistLeft','WaistRight']);
});
