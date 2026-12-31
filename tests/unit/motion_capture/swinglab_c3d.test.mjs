/** Synthetic offline comparison inputs (#17937). */
import assert from 'node:assert/strict';
import test from 'node:test';
import { parseC3D, readSwing } from '../../../src/motion_capture/swinglab_viewer/c3d.mjs';
import { computeIntegrity, parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import { buildTrack } from '../../../src/motion_capture/swinglab_viewer/traces.mjs';
import { landmarkDeltas, syntheticReferenceRW3 } from '../../../src/motion_capture/swinglab_viewer/compare.mjs';
import { eventPins, ghostFrame } from '../../../src/motion_capture/swinglab_viewer/pins.mjs';
import { c3dFixture } from './swinglab_c3d_fixture.mjs';

function side(parsed, preset) {
  const tracks = parsed.items.map(item => buildTrack(parsed, item));
  return { parsed, tracks, pins: eventPins(parsed.rows.length).frames, preset };
}

test('integer and float points retain clocks, units and gaps across analog subframes', async () => {
  for (const floating of [false, true]) {
    const bytes = c3dFixture({ floating, analog: true, missing: 40 });
    const parsed = await readSwing(new File([bytes], 'example.C3D'));
    const club = buildTrack(parsed, 'Club');
    assert.equal(parsed.sampleRate, 120);
    assert.equal(parsed.meta.Y_SCREEN, '+Z');
    assert.equal(club.frames, 120);
    assert.equal(parsed.rows[0][parsed.itemMap.Club.Residual], floating ? 0.75 : 1.5);
    assert.equal(club.valid[40], 0);
    assert.ok(Math.abs(club.positions[3*100] - 1) < 1e-6);
    assert.equal(club.positions[2], 1);
    const a = side(parsed), b = side(parseC3D(c3dFixture({ frames: 250, rate: 250, floating: true }).buffer));
    assert.ok(computeIntegrity(b.parsed).ok);
    const speed = landmarkDeltas(a, b).find(row => row.key === 'speed');
    assert.ok(Math.abs(speed.cells[6].delta) < 1e-4);
    assert.deepEqual([speed.cells[3].a, speed.cells[3].delta], [null, null]);
    assert.equal(ghostFrame({ frames: a.pins }, { frames: b.pins }, 40), b.pins[3]);
    assert.ok(landmarkDeltas(a, b).find(row => row.key === 'leadWrist').cells.every(c => c.delta === null));
  }
});

test('reject malformed or ambiguous captures before replacing a rig', async () => {
  const corrupt = c3dFixture();
  corrupt[515] = 86;
  assert.throws(() => parseC3D(corrupt.buffer), /processor/i);
  assert.throws(() => parseC3D(c3dFixture().buffer.slice(0, 1200)), /truncated/i);
  assert.throws(() => parseC3D(c3dFixture({ labels: ['Club', 'Club'] }).buffer), /label/i);
  const units = c3dFixture(); units.write('FT', units.indexOf('MM'));
  assert.throws(() => parseC3D(units.buffer), /unit/i);
  const link = c3dFixture(); link.writeInt16LE(-4, 523);
  assert.throws(() => parseC3D(link.buffer), /offset/i);
  await assert.rejects(readSwing({ name: 'huge.c3d', size: 33*1024*1024 }), /size/i);
});

test('ISP components are signed differences of measured-window preset estimates only', () => {
  const parsed = parseRW3(syntheticReferenceRW3());
  const a = side(parsed, 'driver'), b = side(parsed, '7_iron');
  assert.throws(() => landmarkDeltas(a, { ...b, pins: [...b.pins].reverse() }), /ordered/);
  const rows = landmarkDeltas(a, b).filter(r => r.key.startsWith('isp'));
  assert.equal(rows.length, 3);
  for (const row of rows) {
    const cell = row.cells[6];
    assert.ok(Number.isFinite(cell.delta), row.key);
    assert.equal(cell.delta, cell.a - cell.b);
    assert.equal(row.cells[0].delta, null);
  }
  assert.ok(rows.some(r => Math.abs(r.cells[6].delta) > 0.1));
});
