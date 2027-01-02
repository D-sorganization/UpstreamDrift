import test from 'node:test';
import assert from 'node:assert/strict';
import { digitizedClub, clubSegments } from '../../../src/motion_capture/swinglab_viewer/club.mjs';
import { parseRW3, generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';

test('digitized points follow the RW3 basis and vanish without orientation', () => {
  const data = parseRW3(generateDemoRW3());
  data.extraSections['Digitize Points'] = ['0 0 0 -90 0 0  0 0 0 0 0 0  0 0 0 0 3 0'];
  const map = data.itemMap.Club, row = data.rows[0];
  const points = digitizedClub(data);
  assert.equal(points.length, 3);
  assert.ok(Math.abs(points[0].positions[0] - (row[map.X]-90*row[map.Xx])/100) < 1e-6);
  row[map.Yy] = NaN;
  assert.equal(digitizedClub(data)[0].valid[0], 0);
});

test('a sensor alone never implies a shaft or clubface', () => {
  const marker = item => ({item, valid:[1], positions:[0,1,2]});
  assert.deepEqual(clubSegments([marker('Club')],0), {shaft:[], face:[], hosel:[]});
  const tracks = ['Club_Grip','Golf_Club_Heel','Golf_Club_Toe_Top','Golf_Club_Toe_Bottom'].map(marker);
  tracks[1].positions = [0,0,0];
  tracks[2].positions = [1,0,0];
  tracks[3].positions = [1,1,0];
  assert.equal(clubSegments(tracks,0).face.length,3);
  assert.equal(clubSegments(tracks,0).shaft.length,2);
  tracks[2].valid[0] = 0;
  assert.equal(clubSegments(tracks,0).face.length,0);
  tracks[0].valid[0] = 0;
  assert.equal(clubSegments(tracks,0).shaft.length,0);
});

test('hosel joins the tip to the closest measured corner without rescaling the face', () => {
  const marker = positions => ({valid:[1], positions});
  const corners = [[.13,0,0],[.03,0,0],[.03,.05,0],[.13,.05,0]];
  const sensor = {item:'Club', valid:[1], club:[[0,0,1],[0,0,0],...corners].map(marker)};
  const data = clubSegments([sensor],0);
  assert.deepEqual(data.face,corners);
  assert.deepEqual(data.hosel,[data.shaft[1],corners[1]]);
  sensor.club[1].valid[0] = 0;
  assert.deepEqual(clubSegments([sensor],0).hosel,[]);
  sensor.club[1] = marker(corners[0]);
  assert.deepEqual(clubSegments([sensor],0).hosel,[]);
});

test('reference translation stays on shaft, hosel and face across redraws', async t => {
  const { createRequire } = await import('node:module');
  globalThis.THREE = createRequire(import.meta.url)('../../../src/apps/putting_studio/vendor/three.min.js');
  t.after(() => { delete globalThis.THREE; });
  const { createClubView } = await import('../../../src/motion_capture/swinglab_viewer/club.mjs');
  const club = [[0,0,1],[0,0,0],[.04,0,0],[.14,0,0],[.14,.05,0]]
    .map(positions=>({positions,valid:[1]}));
  const view = createClubView([{item:'Club',valid:[1],club}],true,{});
  const [shaft,face,hosel] = view.objects;
  for (const mesh of view.objects) mesh.position.set(2,-1,3);
  const endpoint = (mesh,y) => mesh.localToWorld(new THREE.Vector3(0,y,0));
  for (let i=0;i<2;i++) {
    view.show(0);
    for (const mesh of view.objects) mesh.updateMatrixWorld();
    assert.ok(endpoint(shaft,.5).distanceTo(endpoint(hosel,-.5))<1e-7);
    const corner = new THREE.Vector3().fromBufferAttribute(face.geometry.attributes.position,0);
    assert.ok(endpoint(hosel,.5).distanceTo(face.localToWorld(corner))<1e-7);
  }
  club[4].positions = [.24,0,0];
  assert.equal(view.show(0),'Shaft only');
  assert.equal(hosel.visible,false);
  assert.equal(face.geometry.drawRange.count,0);
  assert.equal(view.show(1),'Markers only');
  assert.equal(hosel.visible,false);
  assert.equal(face.geometry.drawRange.count,0);
});

test('unset RW3 face slots never turn the sensor origin into a corner', () => {
  const data = parseRW3(generateDemoRW3());
  const zero = [0,0,0];
  function segments(face) {
    const slots = [zero,[-95,0,0],...face];
    data.extraSections['Digitize Points'] = [slots.flatMap(p=>[0,0,0,...p]).join(' ')];
    return clubSegments([{item:'Club',valid:[1],club:digitizedClub(data)}],0);
  }
  for (const face of [Array(4).fill(zero), [[1,0,0],[1,1,0],zero,zero],
    [[1,0,0],[2,0,0],[3,0,0],[4,0,0]]]) {
    const result = segments(face);
    assert.equal(result.shaft.length,2);
    assert.deepEqual(result.face,[]);
    assert.deepEqual(result.hosel,[]);
  }
  assert.equal(segments([[1,0,0],[1,1,0],zero,[2,1,0]]).face.length,3);
});

test('collinear named markers cannot define a face', () => {
  const tracks = ['Golf_Club_Heel','Golf_Club_Toe_Top','Golf_Club_Toe_Bottom']
    .map((item,i)=>({item,positions:[i,i,i],valid:[1]}));
  assert.deepEqual(clubSegments(tracks,0),{shaft:[],face:[],hosel:[]});
});
