import assert from 'node:assert/strict';
import test from 'node:test';
import { parseRW3 } from '../../../src/motion_capture/rw3_viewer/core.mjs';
import * as metrics from '../../../src/motion_capture/swinglab_viewer/axial.mjs';

const events = { address: 1, top: 2, impact: 6, lead: 'L' };
const near = (value, want) => assert.ok(Math.abs(value - want) < 1e-7, `${value} vs ${want}`);

// The spine can point along world X. World-Z yaw would then see no separation.
function capture(tilt = true, sign = 1) {
  const angles = {
    Pelvis: [0, 0, 0, -20, -21, -22, -23, -24],
    UprBody: [0, 170, 200, 195, 160, 155, 150, 280],
    LUprArm: [0, 0, 0, 0, 0, -60, -61, -62],
    RUprArm: [0, 0, 0, 0, 40, 41, 42, 43],
    Club: [0, 0, 0, 0, 0, 0, -80, -81],
  };
  const channels = ['X', 'Y', 'Z', 'Xx', 'Xy', 'Xz', 'Yx', 'Yy', 'Yz'];
  const header = Object.keys(angles).flatMap(name => channels.map(c => name + '|' + c));
  const xyz = (x, y, z) => tilt ? [z, x, y] : [x, y, z];
  const rows = angles.Pelvis.map((_, f) => Object.entries(angles).flatMap(([name, a]) => {
    const r = sign * a[f] * Math.PI / 180, c = Math.cos(r), s = Math.sin(r);
    return [...xyz(0, 0, name === 'UprBody' ? 1 : 0), ...xyz(c, s, 0), ...xyz(-s, c, 0)];
  }).join('\t'));
  return parseRW3(['[Units]', 'm', '[Sample Rate]', '100', '[Data]', header.join('\t'), ...rows].join('\n'));
}

test('unwrap before subtracting address, measure extra coil from Top only, preserve side and tilt', () => {
  for (const sign of [1, -1]) for (const tilt of [false, true]) {
    const result = metrics.axialMetrics(capture(tilt, sign), events);
    near(result.separation[1], 0);
    near(result.separation[2], sign * 30);
    near(result.separation[3], sign * 45);
    near(result.stretch, 15);
    assert.equal(result.stretchFrame, 3);
    assert.deepEqual(result.peaks.map(p => p.segment), ['Pelvis', 'Thorax', 'Lead arm', 'Club']);
    result.peaks.forEach((p, i) => {
      near(p.frame, i + 2.5);
      near(p.rate, -sign * [2000, 3500, 6000, 8000][i]);
    });
  }
});

test('selected lead side affects the order, retain simultaneous peaks', () => {
  const { peaks } = metrics.axialMetrics(capture(), { ...events, lead: 'R' });
  assert.deepEqual(peaks.map(p => p.frame), [2.5, 3.5, 3.5, 5.5]);
  near(peaks.find(p => p.segment === 'Lead arm').rate, 4000);
});

test('no invented clock or peaks from incomplete or invalid segment frames', () => {
  for (const fault of ['clock', 'gap', 'basis', 'duplicate']) {
    const p = capture();
    if (fault === 'clock') p.sampleRate = null;
    if (fault === 'gap') p.rows[4][p.itemMap.Club.Xy] = NaN;
    if (fault === 'basis') p.rows[3][p.itemMap.LUprArm.Yz] = 0;
    if (fault === 'duplicate') p.duplicateColumns = true;
    const result = metrics.axialMetrics(p, events);
    assert.equal(result.peaks, null, fault);
    if (fault !== 'duplicate') near(result.stretch, 15);
  }
});

test('a gap or degenerate spine breaks unwrapping, invalid event windows are refused', () => {
  const p = capture();
  for (const invalid of [{ top: 1 }, { address: -1 }, { impact: 8 }, { top: 2.2 }, { lead: '?' }]) {
    assert.throws(() => metrics.axialMetrics(p, { ...events, ...invalid }), RangeError);
  }
  p.rows[4][p.itemMap.UprBody.X] = 0;
  const result = metrics.axialMetrics(p, events);
  near(result.separation[2], 30);
  assert.equal(result.separation[5], null);
  assert.equal(result.stretch, null);
  assert.equal(result.peaks, null);
});

test('pure arm flexion has no axial peak, even with large transverse rates', () => {
  const p = capture(false);
  for (const [f, row] of p.rows.entries()) {
    row.set([1, 0, 0, 0, Math.cos(f), Math.sin(f)], p.itemMap.LUprArm.Xx);
  }
  const arm = metrics.axialMetrics(p, events).peaks.find(peak => peak.segment === 'Lead arm');
  assert.equal(arm.frame, null);
  assert.equal(arm.rate, 0);
});

test('a half turn is ambiguous and cannot produce a rate or an unwrapped angle', () => {
  const p = capture(false);
  const reverse = name => {
    const start = p.itemMap[name].Xx;
    p.rows[3].set(p.rows[2].slice(start, start + 6).map(x => -x), start);
  };
  reverse('Club');
  assert.equal(metrics.axialMetrics(p, events).peaks, null);
  reverse('UprBody');
  p.rows[3].set(p.rows[2].slice(p.itemMap.Pelvis.Xx, p.itemMap.Pelvis.Xx + 6), p.itemMap.Pelvis.Xx);
  assert.equal(metrics.axialMetrics(p, events).stretch, null);
});
