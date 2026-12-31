/** Derived RW3 axial metrics. The world frame need not be vertical (#17918). */
import { directionCosineZ } from '../rw3_viewer/core.mjs';

const degrees = 180 / Math.PI;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => directionCosineZ(...a, ...b);
const unit = (v) => {
  const length = Math.hypot(...v);
  return Number.isFinite(length) && length > 1e-8 ? v.map(x => x / length) : null;
};

function axialVector(row, map, fields) {
  const v = fields.map(field => row[map?.[field]]);
  return v.every(Number.isFinite) ? v : null;
}

function basisAt(row, map) {
  const x = axialVector(row, map, ['Xx', 'Xy', 'Xz']);
  const y = axialVector(row, map, ['Yx', 'Yy', 'Yz']);
  if (!x || !y || Math.abs(Math.hypot(...x) - 1) > 0.001 ||
      Math.abs(Math.hypot(...y) - 1) > 0.001 || Math.abs(dot(x, y)) > 0.001) return null;
  const z = unit(cross(x, y)), first = unit(x);
  return [first, cross(z, first), z];
}

function spineAt(row, maps) {
  const xyz = ['X', 'Y', 'Z'];
  const hip = axialVector(row, maps.Pelvis, xyz), chest = axialVector(row, maps.UprBody, xyz);
  return hip && chest && unit(chest.map((x, i) => x - hip[i]));
}

function separationAt(spine, hip, chest) {
  if (!spine || !hip || !chest) return null;
  // Crossing both local X axes with the spine rotates their projections equally.
  const a = unit(cross(spine, hip[0])), b = unit(cross(spine, chest[0]));
  return a && b && Math.atan2(dot(spine, cross(a, b)), dot(a, b)) * degrees;
}

// Rotation vector of R(next) R(previous)^T projected onto the interval spine.
function axialStep(previous, next, axis) {
  if (!previous || !next || !axis) return null;
  const skew = [0, 0, 0];
  let trace = 0;
  for (let i = 0; i < 3; i++) {
    trace += dot(previous[i], next[i]);
    cross(previous[i], next[i]).forEach((v, j) => { skew[j] += v; });
  }
  const length = Math.hypot(...skew);
  if (length < 1e-10) return trace > 0 ? 0 : null;
  return Math.atan2(length, trace - 1) * dot(skew, axis) / length * degrees;
}

/** Signed, address-zeroed degrees and signed peak rates in deg/s, or null on lost evidence. */
export function axialMetrics(parsed, { address, top, impact, lead }) {
  const { rows, itemMap, sampleRate } = parsed;
  if (![address, top, impact].every(Number.isInteger) || address < 0 || address >= top ||
      top >= impact || impact >= rows.length || !['L', 'R'].includes(lead)) {
    throw new RangeError('Require 0 ≤ Address < Top < Impact within the capture and a lead side.');
  }
  const result = { separation: Array(rows.length).fill(null), stretch: null, stretchFrame: null, peaks: null };
  if (parsed.duplicateColumns) return result;
  const peaks = ['Pelvis', 'Thorax', 'Lead arm', 'Club'].map(segment => ({ segment, rate: 0, frame: null }));
  let previous, priorSpine, lastAngle, offset = 0;
  let validRates = Number.isFinite(sampleRate) && sampleRate > 0;
  for (let f = address; f < rows.length; f++) {
    const spine = spineAt(rows[f], itemMap);
    const bases = [basisAt(rows[f], itemMap.Pelvis), basisAt(rows[f], itemMap.UprBody)];
    if (validRates && f >= top && f <= impact) {
      bases.push(basisAt(rows[f], itemMap[lead + 'UprArm']), basisAt(rows[f], itemMap.Club));
    }
    const angle = separationAt(spine, bases[0], bases[1]);
    if (angle === null) break;
    if (f === address) offset = -angle;
    else {
      const delta = angle - lastAngle;
      if (Math.abs(Math.abs(delta) - 180) < 1e-8) break;
      if (Math.abs(delta) > 180) offset -= Math.sign(delta) * 360;
    }
    result.separation[f] = angle + offset;
    lastAngle = angle;
    if (validRates && f > top && f <= impact) {
      const axis = unit(spine.map((v, i) => v + priorSpine[i]));
      for (const [i, peak] of peaks.entries()) {
        const step = axialStep(previous[i], bases[i], axis);
        if (step === null || !Number.isFinite(step * sampleRate)) { validRates = false; break; }
        const rate = step * sampleRate;
        if (Math.abs(rate) > Math.abs(peak.rate)) Object.assign(peak, { frame: f - 0.5, rate });
      }
    }
    previous = bases;
    priorSpine = spine;
  }
  if (result.separation[impact] === null) return result;
  const coil = result.separation[top];
  if (Math.abs(coil) > 1e-8) {
    result.stretch = 0;
    result.stretchFrame = top;
    for (let f = top + 1; f <= impact; f++) {
      const extra = Math.sign(coil) * (result.separation[f] - coil);
      if (extra > result.stretch) { result.stretch = extra; result.stretchFrame = f; }
    }
  }
  if (validRates) result.peaks = peaks.sort((a, b) => (a.frame ?? Infinity) - (b.frame ?? Infinity));
  return result;
}
