/** Offline PNG/video planning and the printable player report (#17943). Pure: no DOM access. */

/** Snapshot strip events shown in the report, in swing order. */
export const REPORT_SNAPSHOT_EVENTS = Object.freeze(['P1 · Address', 'P4 · Top', 'P6 · Shaft parallel', 'P7 · Impact']);

/** Provenance badges a report row may carry; anything else is rejected, never echoed raw. */
export const REPORT_BADGES = Object.freeze(['Measured', 'Derived', 'Inferred', 'Unavailable', 'Constrained', 'Prior-driven']);

const VIDEO_SPEEDS = new Set([0.25, 0.5, 1]);
const RECORDER_CANDIDATES = Object.freeze([
  'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4',
]);
const IMAGE_DATA_URL = /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=]+$/;
const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

/** Escape one string for HTML text and attribute contexts. */
export function escapeHtml(value) {
  if (typeof value !== 'string') throw new TypeError('Expected a string.');
  return value.replace(/[&<>"']/g, (ch) => HTML_ESCAPES[ch]);
}

function requireText(value, name) {
  if (typeof value !== 'string') throw new TypeError(`${name} must be a string.`);
  if (!value.trim()) throw new RangeError(`${name} must not be empty.`);
  return value;
}

function requireFrame(value, name = 'frame') {
  if (typeof value === 'boolean' || !Number.isSafeInteger(value)) throw new TypeError(`${name} must be an integer.`);
  if (value < 0) throw new RangeError(`${name} must not be negative.`);
  return value;
}

/** One-line caption drawn on a snapshot PNG and printed under report thumbnails. */
export function snapshotCaption({ filename, frame, rate = null, eventLabel = null } = {}) {
  const name = requireText(filename, 'filename');
  const at = requireFrame(frame);
  if (rate !== null) {
    if (typeof rate === 'boolean' || typeof rate !== 'number' || Number.isNaN(rate)) throw new TypeError('rate must be a number.');
    if (!Number.isFinite(rate) || rate <= 0) throw new RangeError('rate must be positive and finite.');
  }
  if (eventLabel !== null) requireText(eventLabel, 'eventLabel');
  const clock = rate === null ? 'no clock' : `${(at / rate).toFixed(4)} s`;
  return `${name} · frame ${at} · ${clock}${eventLabel ? ` · ${eventLabel}` : ''}`;
}

/** First supported recorder MIME type, or a reason the browser cannot record. Never throws on refusal. */
export function pickRecorderMime(isSupported) {
  if (typeof isSupported !== 'function') throw new TypeError('isSupported must be a function.');
  for (const mimeType of RECORDER_CANDIDATES) {
    if (isSupported(mimeType)) return { mimeType, reason: null };
  }
  return { mimeType: null, reason: 'Video recording is not supported by this browser (no usable MediaRecorder codec).' };
}

/** Validate a playback speed and resolve the recorder plan for a swing video export. */
export function planVideoExport({ speed, supported } = {}) {
  if (typeof speed !== 'number' || Number.isNaN(speed)) throw new TypeError('speed must be a number.');
  if (!Number.isFinite(speed) || !VIDEO_SPEEDS.has(speed)) {
    throw new RangeError('speed must be one of 0.25, 0.5 or 1.');
  }
  const { mimeType, reason } = pickRecorderMime(supported);
  return { speed, mimeType, reason, extension: mimeType && mimeType.startsWith('video/mp4') ? '.mp4' : '.webm' };
}

/** WebM Cluster element id and MP4 media-data box name: a recorder writes one only for encoded frames. */
const WEBM_CLUSTER = Object.freeze([0x1f, 0x43, 0xb6, 0x75]);
const MP4_MDAT = Object.freeze([0x6d, 0x64, 0x61, 0x74]);

/** True when a recorded file holds frame data, not only a container header or nothing at all. */
export function hasEncodedFrames(bytes, mimeType) {
  if (!(bytes instanceof Uint8Array)) throw new TypeError('bytes must be a Uint8Array.');
  const marker = requireText(mimeType, 'mimeType').startsWith('video/mp4') ? MP4_MDAT : WEBM_CLUSTER;
  // A payload must follow the marker; a bare element or box header holds no frame.
  for (let i = 0; i + marker.length + 8 < bytes.length; i++) {
    if (marker.every((byte, j) => bytes[i + j] === byte)) return true;
  }
  return false;
}

function metricCell(row) {
  if (row.value === null) return 'Unavailable';
  if (typeof row.value !== 'number' || !Number.isFinite(row.value)) throw new RangeError('Metric values must be finite or null.');
  const unit = row.unit === undefined ? '' : escapeHtml(requireText(row.unit, 'unit'));
  return `${Number(row.value.toFixed(2))}${unit}`;
}

function sectionHtml(section, index) {
  if (!section || typeof section !== 'object') throw new TypeError(`sections[${index}] must be an object.`);
  const title = escapeHtml(requireText(section.title, 'section title'));
  if (!Array.isArray(section.rows)) throw new TypeError('section rows must be an array.');
  const rows = section.rows.map((row, i) => {
    if (!row || typeof row !== 'object') throw new TypeError(`sections[${index}].rows[${i}] must be an object.`);
    const badge = requireText(row.badge, 'badge');
    if (!REPORT_BADGES.includes(badge)) throw new RangeError(`Unknown provenance badge: ${badge}`);
    return `<tr><td>${escapeHtml(requireText(row.label, 'metric label'))}</td><td>${metricCell(row)}</td><td><span class="badge">${badge}</span></td></tr>`;
  }).join('');
  return `<section><h2>${title}</h2><table><tbody>${rows}</tbody></table></section>`;
}

/**
 * Build one self-contained, print-to-PDF-ready HTML report. Every file- or
 * user-derived string is escaped; snapshots must be image data URLs and metric
 * badges must come from REPORT_BADGES, so no markup can be smuggled through.
 */
export function buildReportHtml(report) {
  if (!report || typeof report !== 'object') throw new TypeError('report must be an object.');
  const player = escapeHtml(requireText(report.player, 'player'));
  const filename = escapeHtml(requireText(report.filename, 'filename'));
  const generatedAt = report.generatedAt === undefined ? '' : escapeHtml(requireText(report.generatedAt, 'generatedAt'));
  if (!Array.isArray(report.validation)) throw new TypeError('validation must be an array.');
  if (!Array.isArray(report.snapshots)) throw new TypeError('snapshots must be an array.');
  if (!Array.isArray(report.sections)) throw new TypeError('sections must be an array.');
  if (!Array.isArray(report.notes)) throw new TypeError('notes must be an array.');

  const validation = report.validation.map((line) => `<p>${escapeHtml(requireText(line, 'validation line'))}</p>`).join('');
  const snapshots = report.snapshots.map((shot, i) => {
    if (!shot || typeof shot !== 'object') throw new TypeError(`snapshots[${i}] must be an object.`);
    const label = escapeHtml(requireText(shot.label, 'snapshot label'));
    const frame = requireFrame(shot.frame);
    if (typeof shot.imageDataUrl !== 'string' || !IMAGE_DATA_URL.test(shot.imageDataUrl)) {
      throw new RangeError('Snapshot image must be a PNG or JPEG data URL.');
    }
    return `<figure><img src="${shot.imageDataUrl}" alt="${label}"><figcaption>${label} · frame ${frame}</figcaption></figure>`;
  }).join('');
  const sections = report.sections.map(sectionHtml).join('');
  const notes = report.notes.map((note, i) => {
    if (!note || typeof note !== 'object') throw new TypeError(`notes[${i}] must be an object.`);
    const frame = requireFrame(note.frame, 'note frame');
    const text = escapeHtml(requireText(note.text, 'note text'));
    return `<li><strong>Frame ${frame}:</strong> ${text}</li>`;
  }).join('');

  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Player Swing Report</title>
<style>body{font:14px system-ui,sans-serif;color:#14232c;margin:24px}figure{display:inline-block;margin:6px}img{width:220px;border:1px solid #36505d}figcaption{font-size:12px}table{border-collapse:collapse}td{padding:2px 12px 2px 0}.badge{border:1px solid #36505d;border-radius:6px;padding:0 6px;font-size:12px}@media print{body{margin:12px}}</style>
</head><body>
<header><h1>Player Swing Report</h1><p><strong>${player}</strong> · ${filename}${generatedAt ? ` · ${generatedAt}` : ''}</p></header>
<section><h2>Validation and Provenance</h2>${validation}</section>
<section><h2>Key Positions</h2>${snapshots}</section>
${sections}
<section><h2>Coaching Notes</h2><ul>${notes}</ul></section>
</body></html>
`;
}
