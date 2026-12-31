/** Diagnostics in capture coordinates. No axis repair or gap filling (#17915). */
import { SKELETON_PAIRS } from '../rw3_viewer/core.mjs';

const edgeM = 0.1; // motion_pipeline.pose_contracts.TRIAD_LENGTH_M
const dot3 = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const offset3 = (to, from) => to.map((value, i) => value - from[i]);

/** Compare the raw Gram matrix to identity as in motion_pipeline.transforms._rotation. */
export function rawTriad(origin, xEnd, yEnd) {
  if (![origin, xEnd, yEnd].every(p => p?.length === 3 && p.every(Number.isFinite))) return null;
  const x = offset3(xEnd, origin), y = offset3(yEnd, origin);
  const a = Math.hypot(...x), b = Math.hypot(...y), xy = dot3(x, y);
  if (![a, b, xy, a*b, a*1000, b*1000].every(Number.isFinite)) return null;
  const angle = a*b > 0 ? Math.acos(Math.max(-1, Math.min(1, xy/(a*b)))) * 180/Math.PI : null;
  const scale = edgeM ** 2;
  const valid = Math.max(Math.abs(dot3(x,x)/scale - 1), Math.abs(dot3(y,y)/scale - 1), Math.abs(xy/scale)) <= 1e-4;
  return { xMm: a*1000, yMm: b*1000, angle, valid };
}

/** RW3 direction columns are dimensionless. Translate the virtual origin to zero. */
export function sensorTriad(parsed, track, frame) {
  if (!track.valid[frame] || parsed.duplicateColumns) return null;
  const columns = parsed.itemMap[track.item], row = parsed.rows[frame];
  const endpoint = axis => ['x', 'y', 'z'].map(c => row[columns[axis + c]] * edgeM);
  return rawTriad([0,0,0], endpoint('X'), endpoint('Y'));
}

/** Cache one byte per sample so animating the skeleton never rebuilds the triads. */
export function triadWarnings(parsed, track) {
  const flags = new Uint8Array(track.frames);
  if ('Xx' in parsed.itemMap[track.item]) {
    for (let f = 0; f < track.frames; f++) flags[f] = Number(sensorTriad(parsed, track, f)?.valid === false);
  }
  return flags;
}

/** Peak-to-peak separation of a displayed link across jointly observed samples. */
function linkRange(a, b) {
  let low = Infinity, high = -Infinity, count = 0;
  for (let f = 0; f < a.frames; f++) {
    if (!a.valid[f] || !b.valid[f]) continue;
    const i = 3*f, p = a.positions, q = b.positions;
    const d = Math.hypot(p[i]-q[i], p[i+1]-q[i+1], p[i+2]-q[i+2]);
    low = Math.min(low, d); high = Math.max(high, d); count++;
  }
  return count >= 2 ? (high - low) * 1000 : null;
}

export function inspectCapture(parsed, tracks) {
  const byName = new Map(tracks.map(track => [track.item, track]));
  let missing = 0, nonfinite = 0, driftMm = null, residualMm = null;
  for (const row of parsed.rows) for (const cell of row) if (!Number.isFinite(cell)) nonfinite++;
  for (const track of tracks) {
    const column = parsed.itemMap[track.item].Residual;
    for (let f = 0; f < track.frames; f++) {
      if (!track.valid[f]) { missing++; continue; }
      const mm = parsed.rows[f][column] * parsed.unitScaleMeters * 1000;
      if (Number.isFinite(mm) && mm >= 0) residualMm = Math.max(residualMm ?? 0, mm);
    }
  }
  for (const [a, b] of SKELETON_PAIRS) {
    if (!byName.has(a) || !byName.has(b) || b === 'Club') continue;
    const range = linkRange(byName.get(a), byName.get(b));
    if (Number.isFinite(range)) driftMm = Math.max(driftMm ?? 0, range);
  }
  return { missing, total: tracks.length * parsed.rows.length, nonfinite, driftMm, residualMm };
}

export const signedAxes = ['+X', '-X', '+Y', '-Y', '+Z', '-Z'];
export function confirmAxes(up, target) {
  if (!signedAxes.includes(up) || !signedAxes.includes(target) || up[1] === target[1]) {
    throw new RangeError('Choose perpendicular up and target axes.');
  }
  const vector = label => [...'XYZ'].map(c => c !== label[1] ? 0 : label[0] === '+' ? 1 : -1);
  const u = vector(up), t = vector(target);
  const lateral = u.map((_, i) => u[(i+1)%3]*t[(i+2)%3] - u[(i+2)%3]*t[(i+1)%3]);
  return { target: t, lateral };
}

/** Carry capture-axis vectors into the scene by the same rotation as the tracks. */
export function rotateAxes(axes, matrix) {
  const rotate = v => matrix.map(row => dot3(row, v));
  return { target: rotate(axes.target), lateral: rotate(axes.lateral) };
}

/** Centered path in the confirmed plane and pelvic shift along target from frame zero. */
export function signedMotion(tracks, f, axes) {
  if (!axes) return null;
  const club = tracks.find(track => track.item === 'Club');
  const pelvis = tracks.find(track => track.item === 'Pelvis');
  const delta = (track, end, start) => [0,1,2].map(i => track.positions[3*end+i] - track.positions[3*start+i]);
  let pathDeg = null, swayMm = null;
  if (club?.valid[f-1] && club.valid[f] && club.valid[f+1]) {
    const step = delta(club, f+1, f-1);
    const x = dot3(step, axes.target), y = dot3(step, axes.lateral);
    if (Math.hypot(x, y) > 0) pathDeg = Math.atan2(y, x) * 180/Math.PI;
  }
  if (pelvis?.valid[0] && pelvis.valid[f]) swayMm = dot3(delta(pelvis, f, 0), axes.target) * 1000;
  return { pathDeg, swayMm };
}
