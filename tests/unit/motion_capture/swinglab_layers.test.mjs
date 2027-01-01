/** Compare both browser capture routes against the real Python v1 record and pose oracle. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { parseRW3, generateDemoRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { parseC3D } from '../../../src/motion_capture/swinglab_viewer/capture.mjs';
import { buildTrack, FRAME_STATUS } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { fillTrack } from '../../../src/motion_capture/swinglab_viewer/gap_fill.mjs';
import {
  analyzeLayers, layerSequence, readLayerReplay, recomposeLayers, exportLayerData,
} from '../../../src/motion_capture/swinglab_viewer/motion_layers.mjs';

const directory = mkdtempSync(join(tmpdir(), 'layers-'));
test.after(() => rmSync(directory, { recursive: true }));
const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const cwd = fileURLToPath(new URL('../../../', import.meta.url));
execFileSync(python, ['-m', 'tests.unit.motion_capture.test_swinglab_layers', directory], { cwd });
execFileSync(python, ['-m', 'src.motion_capture.swinglab_viewer.replay_json', join(directory, 'input.npz'),
  join(directory, 'replay.json'), '--fps', '8'], { cwd });
const read = name => readFileSync(join(directory, name));
const record = JSON.parse(read('replay.json')), oracle = JSON.parse(read('oracle.json'));
const source = parsed => ({
  parsed, rate: parsed.sampleRate, last: parsed.rows.length - 1,
  tracks: parsed.items.map(item => fillTrack(buildTrack(parsed, item), parsed.sampleRate)),
});
const capture = name => source(parseC3D(read(name + '.c3d')));
const takes = ['arms', 'pivot', 'full'].map(preset => ({ preset, freeze: 3 }));

test('Intel C3D, integer and float, interleaved analog, residuals, occlusion and declaration checks', () => {
  for (const name of ['integers', 'rigid']) {
    const { parsed } = capture(name);
    const python = JSON.parse(read(name + '.json'));
    for (const [i, row] of parsed.rows.entries()) parsed.items.forEach((item,j) => {
      const map = parsed.itemMap[item];
      const xyz = ['X','Y','Z'].map(k => row[map[k]] * parsed.unitScaleMeters);
      xyz.forEach((v,k) => assert.ok(Math.abs(v-python.xyz[i][j][k]) < 1e-12));
      assert.equal(row[map.CameraMask], python.masks[i][j]);
      assert.ok(Math.abs(row[map.Residual]*parsed.unitScaleMeters - python.residuals[i][j]) < 1e-12);
    });
    assert.equal(parsed.sampleRate, 8);
    assert.equal(parsed.meta.Y_SCREEN, '+Z');
    assert.ok(Math.abs(parsed.rows[11][parsed.itemMap.C7.X] * parsed.unitScaleMeters - 0.33) < 1e-6);
    assert.ok(Math.abs(parsed.rows[0][parsed.itemMap.C7.Residual] * parsed.unitScaleMeters -
      (name === 'integers' ? 1e-4 : 1e-3)) < 1e-8);
  }
  assert.equal(capture('lost').tracks[1].valid[7], 0);
  assert.throws(() => capture('dec'), /Intel|processor/);
  assert.throws(() => parseC3D(read('rigid.c3d').subarray(0, -1)), /truncated/i);
});

for (const name of ['rigid', 'integers', 'rw3']) test(name + ' matches Python schedule, hard cuts and SE(3) carry for every point', () => {
  const s = name === 'rw3' ? source(parseRW3(read('rigid.rw3').toString())) : capture(name);
  const gate = analyzeLayers(s);
  assert.equal(gate.reason, null);
  assert.equal(gate.estimated, true);
  const original = structuredClone(s.tracks);
  const frames = layerSequence(s, takes);
  const imported = readLayerReplay(record, s);
  assert.equal(imported.fps, 8);
  for (const key of ['take', 'hard_cut', 'pivot_time_s', 'arm_time_s']) {
    assert.deepEqual(frames.map(f => f[key]), record.arrays[key]);
    assert.deepEqual(imported.frames.map(f => f[key]), record.arrays[key]);
  }
  assert.deepEqual(frames.map(f => f.sourceFrame), Array.from({length:36}, (_, i) => i % 12));
  const tracks = recomposeLayers(s, gate, imported.frames);
  const tol = name === 'integers' ? 0.0015 : 2e-6;
  tracks.forEach((track, j) => {
    assert.deepEqual(track.segments.map(run => [run.start, run.end]), [[0,11],[12,23],[24,35]]);
    oracle.forEach((frame, i) => frame[j].forEach((value, k) => {
      assert.ok(Math.abs(track.positions[3*i+k] - value) <= tol, track.item + ' frame ' + i + ' axis ' + k);
    }));
  });
  assert.deepEqual(s.tracks, original);
  const exported = exportLayerData({ ...imported, tracks, gate });
  assert.equal(exported.kinematic_replay, true);
  assert.equal(exported.notice, record.manifest.notice);
  assert.match(exported.registration, /estimate/i);
  assert.equal(exported.frames[12].hard_cut, true);
  assert.equal(exported.frames[11].grip_residual_m, record.arrays.grip_residual_m[11]);
  assert.match(JSON.stringify(exported), /not checked/);
  assert.doesNotMatch(JSON.stringify(exported), /input\.npz|fileName/);
});

test('one bad thorax frame blocks an entire split while unsplit playback remains possible', () => {
  for (const [name, reason] of [['poor', /rigid.*11/i], ['lost', /missing.*7/i]]) {
    const s = capture(name), gate = analyzeLayers(s);
    assert.match(gate.reason, reason);
    assert.throws(() => recomposeLayers(s, gate, layerSequence(s, takes)), reason);
    const full = recomposeLayers(s, gate, layerSequence(s, [{preset:'full'}]));
    assert.deepEqual(full[0].positions, s.tracks[0].positions);
  }
  const s = capture('rigid');
  for (const [i, track] of s.tracks.slice(0,4).entries()) track.positions.set([i,0,0]);
  assert.match(analyzeLayers(s).reason, /collinear/);
  assert.match(analyzeLayers({...s, tracks:s.tracks.slice(2)}).reason, /three|3/);
  assert.match(analyzeLayers({...s, rate:null}).reason, /clock|rate/i);
  assert.match(analyzeLayers({...s, parsed:{...s.parsed,duplicateColumns:true}}).reason, /duplicate/i);
});

test('RW3 sensor basis rotates the distal points and keeps the head on the pivot clock', () => {
  const s = source(parseRW3(generateDemoRW3()));
  const gate = analyzeLayers(s);
  assert.equal(gate.estimated, false);
  assert.equal(gate.reason, null);
  const tracks = recomposeLayers(s, gate, layerSequence(s, [takes[0]]));
  const xyz = (list, item, i) => [...list.find(t=>t.item===item).positions.slice(i*3,i*3+3)];
  for (const item of ['Pelvis','Head','UprBody']) assert.deepEqual(xyz(tracks,item,130), xyz(s.tracks,item,3));
  const row = i => s.parsed.rows[i], m = s.parsed.itemMap.UprBody;
  const turn = i => Math.atan2(row(i)[m.Xy], row(i)[m.Xx]);
  const theta = turn(3)-turn(130), c = Math.cos(theta), d = Math.sin(theta);
  const [x,y,z] = xyz(s.tracks,'Club',130).map((v,k)=>v-xyz(s.tracks,'UprBody',130)[k]);
  const expected = [c*x-d*y,d*x+c*y,z].map((v,k)=>v+xyz(s.tracks,'UprBody',3)[k]);
  assert.ok(Math.hypot(...xyz(tracks,'Club',130).map((v,k)=>v-expected[k])) < 2e-6);
  row(5)[m.Xx] = NaN;
  assert.match(analyzeLayers(s).reason, /orientation.*5/i);
});

test('reject incompatible, unsafe or inconsistent clock records', () => {
  const s = capture('rigid');
  for (const change of [
    d => d.kinematic_replay = false, d => d.notice = 'Live',
    d => d.manifest.schema = 'motion-layers/v2', d => d.manifest.kinematic_replay = false,
    d => d.manifest.units.time = 'ms', d => d.manifest.notice = 'Simulation',
    d => d.manifest.layers.cut_body = 'wrist', d => d.arrays.q[0] = [],
    d => d.arrays.take.pop(), d => d.arrays.hard_cut[12] = false,
    d => d.arrays.arm_time_s[1] = Infinity, d => d.arrays.arm_time_s[1] = 300,
    d => d.arrays.arm_time_s[3] = 0, d => d.arrays.grip_residual_m[1] = -1,
    d => d.fps = 0, d => d.manifest.diagnostics.grip_limit_m = 10,
    d => d.manifest.diagnostics.grip_flagged_frames = [],
  ]) {
    const data = structuredClone(record); change(data);
    assert.throws(() => readLayerReplay(data, s), RangeError, String(change));
  }
  assert.throws(() => layerSequence(s, [{preset:'arm',freeze:0}]));
  assert.throws(() => layerSequence(s, [{preset:'pivot',freeze:12}]));
});

test('named golfer cuts preserve the thorax clock contract and refuse unsupported edits', () => {
  const s = capture('rigid');
  const named = structuredClone(record);
  for (const body of ['chest', 'model/thoracic_segment']) {
    Object.assign(named.manifest.layers, {cut:'thorax', cut_body:body});
    assert.deepEqual(readLayerReplay(named, s), readLayerReplay(record, s));
  }
  for (const [edit, reason] of [
    [{cut:'lumbar'}, /thorax cut/i],
    [{cut:'left_shoulder', grip:'grip released', released_constraint:{name:'native_grip'}}, /grip released/i],
    [{released_constraint:{name:'native_grip'}}, /grip released/i],
    [{thorax_hold:{freeze_s:0, origin_local_m:[0,0,0], target_world_m:[1,2,3]}}, /position hold/i],
  ]) {
    const edited = structuredClone(record);
    Object.assign(edited.manifest.layers, {cut:'thorax'}, edit);
    assert.throws(() => readLayerReplay(edited, s), reason);
  }
});

test('source dropouts never become replay measurements or bridge a rewind', () => {
  const s = capture('rigid'), hand = s.tracks.find(t => t.item === 'RHand');
  hand.valid[6] = 0; hand.status[6] = FRAME_STATUS.DROPOUT;
  const frames = layerSequence(s, [takes[0], takes[0]]);
  const [track] = recomposeLayers(s, analyzeLayers(s), frames).filter(t => t.item === hand.item);
  assert.equal(track.valid[6], 0);
  assert.equal(track.status[18], FRAME_STATUS.DROPOUT);
  assert.deepEqual(track.segments.map(r => [r.start,r.end]), [[0,5],[7,11],[12,17],[19,23]]);
});

test('a poor tracking residual or ambiguous subject must not qualify as a rigid chest', () => {
  const s = capture('rigid');
  s.parsed.rows[8][s.parsed.itemMap.CLAV.Residual] = 12;
  assert.match(analyzeLayers(s).reason, /residual.*8/i);
  const other = capture('rigid');
  other.tracks[0].item = 'Second:C7';
  other.tracks[1].item = 'First:CLAV';
  assert.match(analyzeLayers(other).reason, /subject/i);
});

test('fractional sample clocks use the shortest rotation and cannot erase a source dropout', () => {
  const s = capture('rigid');
  const frames = [{pivot_time_s:0.5/s.rate,arm_time_s:0,hard_cut:false}];
  const tracks = recomposeLayers(s, analyzeLayers(s), frames);
  const wrist = tracks.find(t=>t.item==='LHand');
  // Translation is linear and the rotation is a half turn of the measured step.
  const fore = s.tracks.find(t=>t.item==='LHand').positions;
  const expectedX = (fore[0]*Math.cos(0.095)) + 0.015;
  assert.ok(Math.abs(wrist.positions[0]-expectedX) < 0.001);
  const hand = s.tracks.find(t=>t.item==='LHand');
  hand.valid[1] = 0;
  hand.status[1] = FRAME_STATUS.DROPOUT;
  const [out] = recomposeLayers(s, analyzeLayers(s), [{pivot_time_s:0,arm_time_s:0.5/s.rate}])
    .filter(t=>t.item==='LHand');
  assert.equal(out.status[0],FRAME_STATUS.DROPOUT);
});

test('fractional recomposition stays invariant under a change of lab axes and origin', () => {
  const s = capture('rigid'), moved = structuredClone(s);
  const relocate = ([x,y,z]) => [4-y, x-3, z+8];
  for (const track of moved.tracks) {
    for (let i=0; i<track.positions.length; i+=3) track.positions.set(relocate(track.positions.subarray(i,i+3)),i);
  }
  const frames = [{pivot_time_s:1.45/s.rate,arm_time_s:6.2/s.rate}, {pivot_time_s:9.5/s.rate,arm_time_s:6.3/s.rate}];
  const replay = source => recomposeLayers(source,analyzeLayers(source),frames);
  const baseline = replay(s);
  for (const [j,track] of replay(moved).entries()) {
    for (let i=0; i<track.positions.length; i+=3) {
      const expected = relocate(baseline[j].positions.subarray(i,i+3));
      assert.ok(expected.every((v,k) => Math.abs(v-track.positions[i+k]) < 1e-5), track.item);
    }
  }
});

test('preserve amber gap spans, cut rewinds and break traces over skipped dropouts', () => {
  const s = capture('rigid'), hand = s.tracks.find(t => t.item === 'RHand');
  hand.valid[6] = 0;
  hand.status[6] = FRAME_STATUS.INTERPOLATED;
  const take = recomposeLayers(s, analyzeLayers(s), layerSequence(s,[takes[0],takes[0]])).find(t => t.item === hand.item);
  assert.equal(take.valid[6],0);
  assert.deepEqual(take.bridges, [{start:5,end:7}, {start:17,end:19}]);
  const selected = layerSequence(s,[takes[0]]).filter(f => f.sourceFrame === 4 || f.sourceFrame === 8);
  hand.status[6] = FRAME_STATUS.DROPOUT;
  const skipped = recomposeLayers(s,analyzeLayers(s),selected).find(t => t.item === hand.item);
  assert.deepEqual(skipped.segments,[{start:0,end:0},{start:1,end:1}]);
});

test('float C3D residual rounding agrees with NumPy and rejects non-finite analog', () => {
  const bytes = read('rigid.c3d'), data = 3 * 512; // _make_c3d uses block 4.
  bytes.writeFloatLE(770.5, data+12);
  const p = parseC3D(bytes);
  assert.equal(p.rows[0][p.itemMap.C7.Residual],2);
  bytes.writeFloatLE(NaN, data + p.items.length*16);
  assert.throws(() => parseC3D(bytes), /analog/i);
});

test('a distal marker from another named subject cannot move with this thorax', () => {
  const s = capture('rigid');
  for (const t of s.tracks) t.item = (t.item === 'LHand' ? 'B:' : 'A:') + t.item;
  assert.match(analyzeLayers(s).reason, /subject/i);
});
test('club clusters and limb aliases follow the arm clock together', () => {
  const s = capture('rigid');
  const aliases = ['club1','club2','club3','clubtip','wep3','golf_club_heel','club_shaft',
    'club_butt','LWristTop','RElbowOut','left_wrist','LShoulderTop','LShoulderBack',
    'LUArmHigh','Marker_2:3:1','Marker_3:3:1'];
  s.tracks.push(...aliases.map(item=>({...s.tracks.at(-1),item})));
  const gate = analyzeLayers(s);
  assert.equal(gate.reason,null);
  for (const item of aliases) assert.ok(gate.distal.has(item),item);
  s.tracks.push({...s.tracks.at(-1),item:'Unassigned'});
  assert.match(analyzeLayers(s).reason,/Unassigned/);
});

test('a narrow thorax cannot resolve rotation above marker noise', () => {
  const s = capture('rigid');
  s.tracks.splice(3,1);
  for (const [i,t] of s.tracks.slice(0,3).entries())
    t.positions.set([i===2 ? .024 : 0,0,1.5-i*.1]);
  assert.match(analyzeLayers(s).reason,/collinear/);
});
