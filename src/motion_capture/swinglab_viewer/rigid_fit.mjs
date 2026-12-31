/** Club-local landmark calibration and a robust per-frame rigid fit (#17961).
 *
 * The rotation is the Kabsch least-squares solution, solved in Horn's quaternion
 * form so that it is always a proper rotation. Lengths are metres.
 *
 * The club is one rigid body here. A real shaft bends, so its head markers leave
 * this shape during the downswing; frames beyond the tolerance report NOT_RIGID.
 */
import { dominantEigenvector, quatRotate } from './quaternion.mjs';

export const FIT_REASON = Object.freeze({ OK: 0, TOO_FEW_MARKERS: 1, COLLINEAR: 2, NOT_RIGID: 3 });
export const DEFAULT_INLIER_TOLERANCE_M = 0.01;
/** The off-line distance that makes roll about the shaft observable. */
export const MIN_OFF_LINE_M = 0.01;
export const MIN_CALIBRATION_FRAMES = 10;
const MIN_SHAFT_LENGTH_M = 1e-6;

const separation = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const pointAt = (track, frame) => Array.from(track.positions.subarray(3 * frame, 3 * frame + 3));
const meanPoint = (points) => [0, 1, 2].map((k) => points.reduce((sum, p) => sum + p[k], 0) / points.length);
const isFinitePoint = (p) => Boolean(p && p.length === 3 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]));
const isFiniteMotion = (m) => Boolean(
  m && m.rotation?.length === 4 && m.rotation.every(Number.isFinite)
  && Math.abs(Math.hypot(...m.rotation) - 1) <= 1e-6 && isFinitePoint(m.translation),
);
const assertFinitePoints = (pts, name) => { if (!Array.isArray(pts) || !pts.every(isFinitePoint)) throw new RangeError(`${name} must contain finite 3D points.`); };
const assertTolerance = (tol) => { if (!(Number.isFinite(tol) && tol >= 0)) throw new RangeError('Tolerance must be a finite number, not negative.'); };
const assertEndIndices = (grip, hosel, count) => {
  if (!Number.isInteger(grip) || !Number.isInteger(hosel) || grip < 0 || hosel < 0 || grip >= count || hosel >= count) throw new RangeError('Grip and hosel indices must be valid landmark indices.');
  if (grip === hosel) throw new RangeError('Grip and hosel landmarks must be distinct markers.');
};
function assertTrackShape(tracks) {
  if (!Array.isArray(tracks) || tracks.length === 0) throw new RangeError('At least one track is required.');
  const frames = tracks[0]?.frames;
  if (!Number.isInteger(frames) || frames < 0) throw new RangeError('Track frame count must be a non-negative integer.');
  if (tracks.some((t) => !t || t.frames !== frames || !t.positions || !t.valid || t.positions.length < 3 * frames || t.valid.length < frames)) {
    throw new RangeError('Tracks must share the same frame count and backing buffers.');
  }
}
const clubUnitVector = (v, minNorm, msg) => {
  const n = Math.hypot(...v);
  if (!(Number.isFinite(n) && n >= minNorm)) throw new RangeError(msg);
  return v.map((c) => c / n);
};

/** Mean of a marker cluster, or null when any member is missing: a partial mean is biased. */
export function clusterMean(tracks, frame) {
  if (!Array.isArray(tracks) || tracks.length === 0 || !Number.isInteger(frame) || frame < 0) return null;
  const pts = tracks.map((t) => (frame < t.frames && t.valid[frame] ? pointAt(t, frame) : null));
  return pts.every(isFinitePoint) ? meanPoint(pts) : null;
}

/** Largest distance of any point from the line through the two farthest-apart points. */
export function offLineDistance(points) {
  assertFinitePoints(points, 'points');
  if (points.length < 3) return 0;
  let ends = [points[0], points[0]], length = 0;
  for (const a of points) for (const b of points) { const d = separation(a, b); if (d > length) { length = d; ends = [a, b]; } }
  if (length === 0) return 0;
  const axis = ends[1].map((v, k) => (v - ends[0][k]) / length);
  return Math.max(...points.map((p) => {
    const d = p.map((v, k) => v - ends[0][k]), along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
    return Math.hypot(...d.map((v, k) => v - along * axis[k]));
  }));
}

/** Least-squares rigid motion taking `source` points to `target` points. */
export function kabsch(source, target) {
  if (!Array.isArray(source) || !Array.isArray(target) || source.length !== target.length || source.length < 3) throw new RangeError('A rigid fit needs at least three point pairs.');
  assertFinitePoints(source, 'source'); assertFinitePoints(target, 'target');
  if (!(offLineDistance(source) >= MIN_OFF_LINE_M && offLineDistance(target) >= MIN_OFF_LINE_M)) throw new RangeError('A rigid fit needs noncollinear point sets.');
  const a = meanPoint(source), b = meanPoint(target);
  const s = [0, 1, 2].map((i) => [0, 1, 2].map((j) => source.reduce((sum, p, n) => sum + (p[i] - a[i]) * (target[n][j] - b[j]), 0)));
  const [dx, dy, dz] = [s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]];
  const [xy, xz, yz] = [s[0][1] + s[1][0], s[0][2] + s[2][0], s[1][2] + s[2][1]];
  const rotation = dominantEigenvector([
    [s[0][0] + s[1][1] + s[2][2], dx, dy, dz],
    [dx, s[0][0] - s[1][1] - s[2][2], xy, xz],
    [dy, xy, s[1][1] - s[0][0] - s[2][2], yz],
    [dz, xz, yz, s[2][2] - s[0][0] - s[1][1]],
  ]);
  const moved = quatRotate(rotation, a), motion = { rotation, translation: b.map((v, k) => v - moved[k]) };
  if (!isFiniteMotion(motion)) throw new RangeError('Rigid fit produced a non-finite pose.');
  return motion;
}
const transform = ({ rotation, translation }, p) => quatRotate(rotation, p).map((v, k) => v + translation[k]);
const rms = (errors) => Math.sqrt(errors.reduce((sum, e) => sum + e * e, 0) / errors.length);

/** Express points in the club frame: origin at the grip, +Z to the hosel, +X to the marker farthest off the shaft. */
function toClubFrame(points, grip, hosel) {
  assertFinitePoints(points, 'points');
  assertEndIndices(grip, hosel, points.length);
  const relative = points.map((p) => p.map((v, k) => v - points[grip][k]));
  const z = clubUnitVector(relative[hosel], MIN_SHAFT_LENGTH_M, 'Grip and hosel markers coincide; club shaft axis is undefined.');
  const off = relative.map((p) => { const along = p[0] * z[0] + p[1] * z[1] + p[2] * z[2]; return p.map((v, k) => v - along * z[k]); });
  const x = clubUnitVector(off.reduce((best, p) => (Math.hypot(...p) > Math.hypot(...best) ? p : best)), MIN_OFF_LINE_M, 'Club markers are collinear; roll about the shaft is not observable.');
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return relative.map((p) => [x, y, z].map((axis) => p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2]));
}

/**
 * Average club shape over every frame that has all markers.
 * Throws when the evidence is too thin, collinear, or not one rigid club of constant length.
 */
export function calibrateClub(tracks, { grip, hosel, tolerance = DEFAULT_INLIER_TOLERANCE_M }) {
  assertTolerance(tolerance);
  assertTrackShape(tracks);
  const labels = tracks.map((track) => track.item);
  if (new Set(labels).size !== labels.length) throw new RangeError('Duplicate club marker labels are not allowed.');
  const ends = [grip, hosel].map((name) => labels.indexOf(name));
  ends.forEach((index, i) => { if (index < 0) throw new Error(`Club landmark '${[grip, hosel][i]}' is not among the markers.`); });
  assertEndIndices(ends[0], ends[1], tracks.length);
  if (tracks.length < 3) throw new RangeError('Club calibration needs at least three markers.');
  const shapes = [];
  for (let f = 0; f < tracks[0].frames; f++) {
    if (!tracks.every((track) => track.valid[f])) continue;
    const shape = tracks.map((track) => pointAt(track, f));
    if (!shape.every(isFinitePoint)) throw new RangeError(`Frame ${f} is marked valid but contains non-finite coordinates.`);
    shapes.push(shape);
  }
  if (shapes.length < MIN_CALIBRATION_FRAMES) throw new Error(`Club calibration needs at least ${MIN_CALIBRATION_FRAMES} frames with every marker; found ${shapes.length}.`);
  if (!(offLineDistance(shapes[0]) >= MIN_OFF_LINE_M)) throw new Error('Club markers are collinear; roll about the shaft is not observable.');
  let mean = shapes[0], aligned = shapes;
  for (let pass = 0; pass < 5; pass++) {
    aligned = shapes.map((shape) => { const motion = kabsch(shape, mean); return shape.map((p) => transform(motion, p)); });
    mean = mean.map((_, i) => meanPoint(aligned.map((shape) => shape[i])));
  }
  const local = toClubFrame(mean, ...ends), length = separation(local[ends[0]], local[ends[1]]);
  const spread = rms(aligned.flatMap((shape) => shape.map((p, i) => separation(p, mean[i]))));
  const drift = shapes.reduce((worst, shape) => Math.max(worst, Math.abs(separation(shape[ends[0]], shape[ends[1]]) - length)), 0);
  if (!(Number.isFinite(length) && length > 0 && Number.isFinite(spread) && Number.isFinite(drift) && local.every(isFinitePoint))) {
    throw new Error('Club calibration produced non-finite geometry.');
  }
  if (!(spread <= tolerance && drift <= tolerance)) {
    throw new Error(`Club markers are not rigid: RMS ${(1000 * spread).toFixed(1)} mm, grip-to-hosel drift ${(1000 * drift).toFixed(1)} mm.`);
  }
  return { labels, local, grip: ends[0], hosel: ends[1], length, rms: spread };
}

/** Largest consistent marker set of one frame, by exhaustive triples: deterministic, no sampling. */
function consensus(local, observed, seen, tolerance) {
  const residualsOf = (motion, set) => set.map((i) => separation(transform(motion, local[i]), observed[i]));
  const within = (motion) => seen.filter((i) => { const r = separation(transform(motion, local[i]), observed[i]); return Number.isFinite(r) && r <= tolerance; });
  const nonCollinear = (set) => offLineDistance(set.map((i) => local[i])) >= MIN_OFF_LINE_M && offLineDistance(set.map((i) => observed[i])) >= MIN_OFF_LINE_M;
  const trySolve = (set) => {
    try { const m = kabsch(set.map((i) => local[i]), set.map((i) => observed[i])); return isFiniteMotion(m) ? m : null; }
    catch (err) { if (err instanceof RangeError) return null; throw err; }
  };
  let best = null, spatial = false;
  for (let i = 0; i < seen.length; i++) for (let j = i + 1; j < seen.length; j++) for (let k = j + 1; k < seen.length; k++) {
    const triple = [seen[i], seen[j], seen[k]];
    if (!nonCollinear(triple)) continue;
    spatial = true;
    const seed = trySolve(triple);
    if (!seed) continue;
    let active = within(seed);
    // The triple itself must agree, and so must most of the visible markers.
    if (!triple.every((m) => active.includes(m)) || 2 * active.length <= seen.length) continue;
    while (active.length >= 3 && 2 * active.length > seen.length) {
      if (!nonCollinear(active)) break;
      const motion = trySolve(active);
      if (!motion) break;
      const residuals = residualsOf(motion, active);
      if (residuals.every((r) => Number.isFinite(r) && r <= tolerance)) {
        const score = rms(residuals);
        if (Number.isFinite(score) && score <= tolerance && (!best || active.length > best.set.length || (active.length === best.set.length && score < best.score))) {
          best = { motion, set: active, score };
        }
        break;
      }
      const next = active.filter((_, idx) => Number.isFinite(residuals[idx]) && residuals[idx] <= tolerance);
      if (next.length === active.length) break;
      active = next;
    }
  }
  return best ?? { reason: spatial ? FIT_REASON.NOT_RIGID : FIT_REASON.COLLINEAR };
}

/**
 * Fit the calibrated club to every frame.
 * Postcondition: a frame is valid only with three or more noncollinear agreeing markers;
 * its grip and hosel come from the calibrated shape, so their distance never changes.
 */
export function fitClub(tracks, calibration, { tolerance = DEFAULT_INLIER_TOLERANCE_M } = {}) {
  assertTolerance(tolerance);
  if (!calibration || !Array.isArray(calibration.labels) || !Array.isArray(calibration.local)
      || calibration.labels.length < 3 || calibration.labels.length !== calibration.local.length) {
    throw new RangeError('Club calibration must define at least three landmarks.');
  }
  assertFinitePoints(calibration.local, 'calibration.local');
  assertEndIndices(calibration.grip, calibration.hosel, calibration.labels.length);
  const ordered = calibration.labels.map((label) => {
    const track = tracks.find(({ item }) => item === label);
    if (!track) throw new Error(`Calibrated club marker '${label}' is missing from this capture.`);
    return track;
  });
  assertTrackShape(ordered);
  const frames = ordered[0].frames, blank = (width) => new Float32Array(width * frames).fill(Number.NaN);
  const pose = {
    frames, quaternions: blank(4), grip: blank(3), hosel: blank(3), rms: blank(1),
    valid: new Uint8Array(frames), inliers: new Uint8Array(frames), reasons: new Uint8Array(frames),
  };
  for (let f = 0; f < frames; f++) {
    const observed = ordered.map((track) => pointAt(track, f));
    const seen = ordered.flatMap((track, i) => (track.valid[f] && isFinitePoint(observed[i]) ? [i] : []));
    if (seen.length < 3) { pose.reasons[f] = FIT_REASON.TOO_FEW_MARKERS; continue; }
    const found = consensus(calibration.local, observed, seen, tolerance);
    if (found.reason) { pose.reasons[f] = found.reason; continue; }
    const gripPos = transform(found.motion, calibration.local[calibration.grip]);
    const hoselPos = transform(found.motion, calibration.local[calibration.hosel]);
    if (!(isFiniteMotion(found.motion) && isFinitePoint(gripPos) && isFinitePoint(hoselPos) && Number.isFinite(found.score))) {
      pose.reasons[f] = FIT_REASON.NOT_RIGID; continue;
    }
    pose.valid[f] = 1; pose.inliers[f] = found.set.length; pose.rms[f] = found.score;
    pose.quaternions.set(found.motion.rotation, 4 * f);
    pose.grip.set(gripPos, 3 * f); pose.hosel.set(hoselPos, 3 * f);
  }
  return pose;
}
