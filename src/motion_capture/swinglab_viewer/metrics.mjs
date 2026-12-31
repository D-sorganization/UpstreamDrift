/** SwingLab evidence gates (#17971). No guessed clocks, gap filling or missing-as-zero. */
import { directionCosineZ } from '../rw3_viewer/core.mjs';

const metricDegrees = 180 / Math.PI;
const scalar = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const minus = (a, b) => a.map((v, i) => v - b[i]);
const normalizeAxis = a => a.map(v => v / Math.hypot(...a));
const unavailable = reason => ({ tag: 'UNOBSERVABLE', value: null, reason });
const constrained = value => ({ tag: 'CONSTRAINED', value });
const estimated = value => ({ tag: 'PRIOR_DRIVEN', value });

function triple(row, map, fields = ['X', 'Y', 'Z']) {
  const v = fields.map(name => row[map?.[name]]);
  return v.every(Number.isFinite) ? v : null;
}

// RW3 X anterior and Y left imply ISB columns [X, X cross Y, -Y] under aligned mounting.
function segmentAxes(row, map) {
  const x = triple(row, map, ['Xx', 'Xy', 'Xz']), y = triple(row, map, ['Yx', 'Yy', 'Yz']);
  if (!x || !y || !triple(row, map) || Math.abs(scalar(x, y)) > 0.001 ||
      [x, y].some(a => Math.abs(Math.hypot(...a) - 1) > 0.001)) return null;
  const front = normalizeAxis(x), up = normalizeAxis(directionCosineZ(...x, ...y));
  return [front, up, directionCosineZ(...front, ...up)];
}

function pelvicAngles(pelvis) {
  const missing = unavailable('Pelvis axes missing');
  if (!pelvis) return { tilt: missing, obliquity: missing };
  const [x, y, z] = pelvis[1], horizontal = Math.hypot(x, z);
  return {
    tilt: horizontal < 1e-7 ? unavailable('Singular tilt') : estimated(Math.atan2(x, z) * metricDegrees),
    obliquity: estimated(Math.atan2(-y, horizontal) * metricDegrees),
  };
}

function projectedTurn(pelvis, thorax) {
  if (!pelvis || !thorax) return unavailable('Needs pelvis and thorax');
  const [x, y] = pelvis[2], [u, v] = thorax[2];
  if (Math.min(Math.hypot(x, y), Math.hypot(u, v)) < 1e-7) return unavailable('Vertical lateral axis');
  return estimated(Math.atan2(x * v - y * u, x * u + y * v) * metricDegrees);
}

// Intrinsic YXY with negative middle angle, as in isb_thoracohumeral. A left arm (side -1) is
// mirrored across the sagittal plane first; negating its angles instead leaves them 180 degrees off.
function armAngles(thorax, arm, side) {
  if (!thorax || !arm) return unavailable('Needs thorax and arm');
  const m = (i, j) => scalar(thorax[i], arm[j]);
  const sine = Math.hypot(m(0, 1), m(2, 1));
  if (sine < 1e-7) return unavailable('Indeterminate arm plane');
  return estimated([
    Math.atan2(-m(0, 1), -side * m(2, 1)) * metricDegrees,
    Math.atan2(sine, m(1, 1)) * metricDegrees,
    Math.atan2(-m(1, 0), side * m(1, 2)) * metricDegrees,
  ]);
}

function shaftBend(row, maps, scale) {
  const grip = triple(row, maps.ShaftGrip), mid = triple(row, maps.ShaftMid), tip = triple(row, maps.ShaftTip);
  if (!grip || !mid || !tip || !(scale > 0)) return unavailable('Needs three shaft markers');
  const chord = minus(tip, grip), offset = minus(mid, grip);
  const t = scalar(chord, offset) / scalar(chord, chord);
  if (!(0 < t && t < 1)) return unavailable('Invalid shaft chord');
  const mm = Math.hypot(...minus(offset, chord.map(v => t * v))) * scale * 1000;
  return Number.isFinite(mm) ? constrained(mm) : unavailable('Invalid shaft offset');
}

/** Peak angular speed from consecutive rotation increments, independent of constant mounting. */
function peakSequence({ rows, itemMap, sampleRate, declaredSamples }) {
  if (declaredSamples != null && declaredSamples !== rows.length) return unavailable('Sample count mismatch');
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) return unavailable('No recorded clock');
  const peaks = [];
  for (const item of ['Pelvis', 'UprBody', 'LUprArm', 'RUprArm', 'Club']) {
    let previous = null, best = 0, index = null;
    for (let f = 0; f < rows.length; f++) {
      const axes = segmentAxes(rows[f], itemMap[item]);
      if (!axes) return unavailable('Incomplete sensor tracks');
      if (previous) {
        const trace = axes.reduce((sum, a, i) => sum + scalar(a, previous[i]), 0);
        const step = Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2)));
        if (Math.PI - step < 1e-7) return unavailable('Ambiguous half turn');
        if (step > best) { index = step - best > 1e-7 ? f : null; best = step; }
        else if (best - step <= 1e-7) index = null;
      }
      previous = axes;
    }
    if (!index) return unavailable('No unique speed peak');
    const timeMs = (index - 0.5) * 1000 / sampleRate;
    if (!Number.isFinite(timeMs)) return unavailable('Invalid clock');
    peaks.push({ item, timeMs });
  }
  return constrained(peaks.sort((a, b) => a.timeMs - b.timeMs));
}

/** Compute whole-capture timing once and read only the requested frame on scrub. */
export function captureMetrics(parsed) {
  const { rows, itemMap, duplicateColumns, unitScaleMeters } = parsed;
  const maps = duplicateColumns ? {} : itemMap;
  const sequence = duplicateColumns ? unavailable('Duplicate channels') : peakSequence(parsed);
  return frame => {
    if (!Number.isInteger(frame) || frame < 0 || frame >= rows.length) throw new RangeError('Invalid metric frame');
    const row = rows[frame], pelvis = segmentAxes(row, maps.Pelvis), thorax = segmentAxes(row, maps.UprBody);
    return {
      ...pelvicAngles(pelvis), xFactor: projectedTurn(pelvis, thorax),
      leftArm: armAngles(thorax, segmentAxes(row, maps.LUprArm), -1),
      rightArm: armAngles(thorax, segmentAxes(row, maps.RUprArm), 1),
      bend: shaftBend(row, maps, unitScaleMeters), sequence,
    };
  };
}
