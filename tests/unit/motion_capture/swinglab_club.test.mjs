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
  assert.deepEqual(clubSegments([marker('Club')],0), {shaft:[], face:[]});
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
