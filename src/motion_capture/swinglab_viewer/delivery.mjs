/** Delivery in a confirmed +Z-up capture. Positive horizontal angles point right. */
import { directionCosineZ } from '../rw3_viewer/core.mjs';

const DELIVERY_TARGETS = new Map([['+X', [1, 0]], ['+Y', [0, 1]], ['-X', [-1, 0]], ['-Y', [0, -1]]]);
const DELIVERY_DEGREES = 180 / Math.PI;
const dDot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const dSub = (a, b) => a.map((x, i) => x - b[i]);
function dUnit(v) {
  const length = Math.hypot(...v);
  return v.map(x => x / length);
}
const dCross = (a, b) => directionCosineZ(a[0], a[1], a[2], b[0], b[1], b[2]);

function deliverySample(data, f, item, prefix = '') {
  const map = data.itemMap[item], row = data.rows[f];
  if (!map || !row) return null;
  const keys = prefix ? ['x', 'y', 'z'] : ['X', 'Y', 'Z'];
  const v = keys.map(k => row[map[prefix + k]]);
  return v.every(Number.isFinite) ? v : null;
}

export function deliveryBasis(data, f, item) {
  if (!deliverySample(data, f, item)) return null;
  const x = deliverySample(data, f, item, 'X'), y = deliverySample(data, f, item, 'Y');
  if (!x || !y || [Math.hypot(...x)-1, Math.hypot(...y)-1, dDot(x, y)].some(v => Math.abs(v) > 0.001)) return null;
  const u = dUnit(x), w = dUnit(dCross(u, y));
  return [u, dCross(w, u), w];
}

function deliveryFrame(data, f) {
  if (!Number.isInteger(f) || f < 0 || f >= data.rows.length) throw new RangeError('Choose a recorded frame.');
}

/** Map a known square face normal into the sensor basis at the reference frame. */
export function calibrateDelivery(data, f, { target, loft, lead }) {
  deliveryFrame(data, f);
  if (data.duplicateColumns) throw new RangeError('Resolve duplicate channels before calibration.');
  const aim = DELIVERY_TARGETS.get(target);
  if (!aim || !['L','R'].includes(lead) || !Number.isFinite(loft) || Math.abs(loft) >= 90)
    throw new RangeError('Set a target and a known loft between −90° and 90°.');
  const basis = deliveryBasis(data, f, 'Club');
  if (!basis) throw new RangeError('Choose a frame with a valid Club position and orientation.');
  const a = loft / DELIVERY_DEGREES, normal = [aim[0]*Math.cos(a), aim[1]*Math.cos(a), Math.sin(a)];
  return { data, aim, lead, local: basis.map(axis => dDot(normal, axis)) };
}

function deliveryAzimuth(vector, [tx, ty]) {
  const [x, y] = vector;
  const horizontal = Math.hypot(x, y);
  if (!Number.isFinite(horizontal) || horizontal < 1e-8) return null;
  return Math.atan2(x*ty - y*tx, x*tx + y*ty) * DELIVERY_DEGREES;
}

function deliveryBend(a, b) {
  const lengths = [Math.hypot(...a), Math.hypot(...b)];
  if (lengths.some(n => !Number.isFinite(n) || n === 0)) return null;
  const u = dUnit(a), v = dUnit(b);
  return Math.atan2(Math.hypot(...dCross(u, v)), dDot(u, v)) * DELIVERY_DEGREES;
}

/** Unsigned bend between one forearm and hand in degrees; null when unobservable. `side` is 'L' or 'R'. */
export function wristAngle(data, f, side) {
  deliveryFrame(data, f);
  if (data.duplicateColumns) return null;
  const arm = deliveryBasis(data, f, side + 'ForeArm'), hand = deliveryBasis(data, f, side + 'Hand');
  return arm && hand ? deliveryBend(arm[0], hand[0]) : null;
}

// The unsigned bend has a cusp at parallel and antiparallel axes.
function wristBendRate(data, f, side) {
  const angles = [];
  for (let i = f - 1; i <= f + 1; i++) {
    const arm = deliveryBasis(data, i, side + 'ForeArm'), hand = deliveryBasis(data, i, side + 'Hand');
    if (!arm || !hand) return null;
    const bend = deliveryBend(arm[0], hand[0]);
    if (bend === null || bend < 1 || bend > 179) return null;
    angles.push(bend);
  }
  const rate = (angles[2] - angles[0]) * data.sampleRate / 2;
  return Number.isFinite(rate) ? rate : null;
}

/** Values in degrees or degrees per second. Null means the quantity is unobservable. */
export function deliveryAt(data, f, calibration) {
  deliveryFrame(data, f);
  const out = { face: null, loft: null, path: null, lag: null, left: null, right: null };
  if (calibration?.data !== data) return out;
  const { aim, lead, local } = calibration;
  const club = deliverySample(data, f, 'Club'), basis = deliveryBasis(data, f, 'Club');
  if (basis) {
    const n = [0, 1, 2].map(i => dDot(basis.map(axis => axis[i]), local));
    out.face = deliveryAzimuth(n, aim);
    out.loft = Math.atan2(n[2], Math.hypot(n[0], n[1])) * DELIVERY_DEGREES;
  }
  const shoulder = deliverySample(data, f, lead + 'UprArm'), hand = deliverySample(data, f, lead + 'Hand');
  if (club && shoulder && hand) out.lag = deliveryBend(dSub(hand, shoulder), dSub(club, hand));
  if (f > 0 && f + 1 < data.rows.length && Number.isFinite(data.sampleRate) && data.sampleRate > 0) {
    const before = deliverySample(data, f-1, 'Club'), after = deliverySample(data, f+1, 'Club');
    if (club && before && after) out.path = deliveryAzimuth(dSub(after, before).map(v => v * data.unitScaleMeters), aim);
    out.left = wristBendRate(data, f, 'L');
    out.right = wristBendRate(data, f, 'R');
  }
  return out;
}
