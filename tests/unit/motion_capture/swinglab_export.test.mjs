import assert from 'node:assert/strict';
import test from 'node:test';
import {
  REPORT_SNAPSHOT_EVENTS, buildReportHtml, escapeHtml, hasEncodedFrames, pickRecorderMime,
  planVideoExport, snapshotCaption,
} from '../../../src/motion_capture/swinglab_viewer/export.mjs';

const EVIL = '<img src=x onerror=alert(1)>';
const baseReport = (overrides = {}) => ({
  player: 'Synthetic Golfer',
  filename: 'synthetic.rw3',
  generatedAt: '2026-12-30',
  validation: ['120 Hz · m · 0/10 missing positions'],
  snapshots: REPORT_SNAPSHOT_EVENTS.map((label, i) => ({
    label, frame: i * 10, imageDataUrl: 'data:image/png;base64,AAAA',
  })),
  sections: [{
    title: 'Club Delivery',
    rows: [
      { label: 'Face angle', value: 1.5, unit: '°', badge: 'Derived' },
      { label: 'Club path', value: null, unit: '°', badge: 'Unavailable' },
    ],
  }],
  notes: [{ frame: 42, text: 'Keep the trail foot quiet.' }],
  ...overrides,
});

test('report HTML escapes player, filename and notes (no raw markup survives)', () => {
  const html = buildReportHtml(baseReport({
    player: `<script>alert('x')</script>`,
    filename: `"><svg onload=alert(1)>.rw3`,
    notes: [{ frame: 1, text: EVIL }],
    sections: [{ title: EVIL, rows: [{ label: EVIL, value: 1, unit: '°', badge: 'Derived' }] }],
  }));
  assert.match(html, /^<!DOCTYPE html>/);
  assert.match(html, /&lt;script&gt;/);
  assert.match(html, /&lt;svg/);
  assert.ok(!html.includes(EVIL), 'raw note markup must not appear');
  assert.ok(!html.includes('<script>alert'), 'raw script must not appear');
  assert.ok(!html.includes('onerror=alert(1)>'), 'unescaped handler must not appear');
});

test('report is a valid self-contained offline printable document', () => {
  const html = buildReportHtml(baseReport());
  assert.match(html, /<meta charset="utf-8">/);
  assert.match(html, /@media print/);
  assert.match(html, /Synthetic Golfer/);
  assert.match(html, /synthetic\.rw3/);
  assert.match(html, /P1 · Address/);
  assert.match(html, /P7 · Impact/);
  assert.match(html, /Face angle/);
  assert.match(html, /1\.5°/);
  assert.match(html, /Unavailable/);
  assert.match(html, /trail foot quiet/);
  assert.match(html, /data:image\/png;base64,AAAA/);
  assert.ok(!/https?:\/\//.test(html), 'no CDN or external references');
  assert.ok(!/<script/.test(html), 'report carries no script');
});

test('report rejects invalid structure, unsafe snapshot URLs and forged badges', () => {
  assert.throws(() => buildReportHtml(null), TypeError);
  assert.throws(() => buildReportHtml(baseReport({ player: 7 })), TypeError);
  assert.throws(() => buildReportHtml(baseReport({ player: '   ' })), RangeError);
  assert.throws(() => buildReportHtml(baseReport({
    snapshots: [{ label: 'P1', frame: 0, imageDataUrl: 'javascript:alert(1)' }],
  })), RangeError);
  assert.throws(() => buildReportHtml(baseReport({
    snapshots: [{ label: 'P1', frame: true, imageDataUrl: 'data:image/png;base64,AAAA' }],
  })), TypeError);
  assert.throws(() => buildReportHtml(baseReport({
    sections: [{ title: 'X', rows: [{ label: 'Y', value: 1, badge: EVIL }] }],
  })), RangeError);
  assert.throws(() => buildReportHtml(baseReport({
    sections: [{ title: 'X', rows: [{ label: 'Y', value: Number.NaN, badge: 'Derived' }] }],
  })), RangeError);
  assert.throws(() => buildReportHtml(baseReport({ notes: [{ frame: -1, text: 'x' }] })), RangeError);
  assert.throws(() => buildReportHtml(baseReport({ notes: [{ frame: 0, text: '' }] })), RangeError);
});

test('snapshot caption formats frame, clock and event; rejects bad input', () => {
  assert.equal(
    snapshotCaption({ filename: 'a.rw3', frame: 60, rate: 120, eventLabel: 'P7 · Impact' }),
    'a.rw3 · frame 60 · 0.5000 s · P7 · Impact');
  assert.equal(
    snapshotCaption({ filename: 'a.rw3', frame: 0, rate: null, eventLabel: null }),
    'a.rw3 · frame 0 · no clock');
  for (const bad of [
    { filename: 'a.rw3', frame: true }, { filename: 'a.rw3', frame: -1 },
    { filename: 'a.rw3', frame: 1.5 }, { filename: 'a.rw3', frame: 0, rate: 0 },
    { filename: 'a.rw3', frame: 0, rate: Number.NaN }, { filename: '', frame: 0 },
    { filename: 'a.rw3', frame: 0, rate: Number.POSITIVE_INFINITY },
  ]) assert.throws(() => snapshotCaption(bad), (e) => e instanceof TypeError || e instanceof RangeError);
});

test('escapeHtml covers the five HTML metacharacters', () => {
  assert.equal(escapeHtml(`&<>"'`), '&amp;&lt;&gt;&quot;&#39;');
  assert.throws(() => escapeHtml(3), TypeError);
});

test('recorder planning falls back gracefully when no codec is supported', () => {
  const none = pickRecorderMime(() => false);
  assert.equal(none.mimeType, null);
  assert.match(none.reason, /not supported/i);
  const webm = pickRecorderMime((m) => m.includes('webm'));
  assert.equal(webm.mimeType, 'video/webm;codecs=vp9');
  const mp4Only = pickRecorderMime((m) => m.startsWith('video/mp4'));
  assert.equal(mp4Only.mimeType, 'video/mp4');
  const plan = planVideoExport({ speed: 0.5, supported: (m) => m.includes('webm') });
  assert.equal(plan.speed, 0.5);
  assert.equal(plan.extension, '.webm');
  const blocked = planVideoExport({ speed: 1, supported: () => false });
  assert.equal(blocked.mimeType, null);
  assert.match(blocked.reason, /not supported/i);
});

test('video export planning validates speed (bool, NaN, unsupported values)', () => {
  for (const bad of [true, 2, 0, -0.25, Number.NaN, Number.POSITIVE_INFINITY, '1']) {
    assert.throws(() => planVideoExport({ speed: bad, supported: () => true }),
      (e) => e instanceof TypeError || e instanceof RangeError, String(bad));
  }
  for (const ok of [0.25, 0.5, 1]) {
    assert.equal(planVideoExport({ speed: ok, supported: () => true }).speed, ok);
  }
});

test('recorded output counts only when a frame follows the container header', () => {
  const bytes = (...parts) => Uint8Array.from(parts.flat());
  const header = [0x1a, 0x45, 0xdf, 0xa3], cluster = [0x1f, 0x43, 0xb6, 0x75], payload = Array(16).fill(1);
  assert.equal(hasEncodedFrames(bytes(header, cluster, payload), 'video/webm;codecs=vp9'), true);
  assert.equal(hasEncodedFrames(bytes(), 'video/webm'), false);
  assert.equal(hasEncodedFrames(bytes(header, payload), 'video/webm'), false);
  assert.equal(hasEncodedFrames(bytes(header, cluster), 'video/webm'), false);
  const mdat = [0, 0, 0, 24, 0x6d, 0x64, 0x61, 0x74];
  assert.equal(hasEncodedFrames(bytes(mdat, payload), 'video/mp4'), true);
  assert.equal(hasEncodedFrames(bytes(header, cluster, payload), 'video/mp4'), false);
  assert.throws(() => hasEncodedFrames([1, 2], 'video/webm'), TypeError);
  assert.throws(() => hasEncodedFrames(bytes(), ''), RangeError);
});

test('snapshot strip is P1, P4, P6, P7', () => {
  assert.deepEqual([...REPORT_SNAPSHOT_EVENTS], ['P1 · Address', 'P4 · Top', 'P6 · Shaft parallel', 'P7 · Impact']);
});
