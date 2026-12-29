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

const separation = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const pointAt = (track, frame) => Array.from(track.positions.subarray(3 * frame, 3 * frame + 3));
const meanPoint = (points) => [0, 1, 2].map((k) => points.reduce((sum, p) => sum + p[k], 0) / points.length);

/** Mean of a marker cluster, or null when any member is missing: a partial mean is biased. */
export function clusterMean(tracks, frame) {
  if (tracks.length === 0 || tracks.some((track) => !track.valid[frame])) return null;
  return meanPoint(tracks.map((track) => pointAt(track, frame)));
}

/** Largest distance of any point from the line through the two farthest-apart points. */
export function offLineDistance(points) {
  let ends = [points[0], points[0]], length = 0;
  for (const a of points) for (const b of points) if (separation(a, b) > length) { length = separation(a, b); ends = [a, b]; }
  if (length === 0) return 0;
  const axis = ends[1].map((v, k) => (v - ends[0][k]) / length);
  return Math.max(...points.map((p) => {
    const d = p.map((v, k) => v - ends[0][k]), along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
    return Math.hypot(...d.map((v, k) => v - along * axis[k]));
  }));
}

/** Least-squares rigid motion taking `source` points to `target` points. */
export function kabsch(source, target) {
  if (source.length !== target.length || source.length < 3) throw new RangeError('A rigid fit needs at least three point pairs.');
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
  const moved = quatRotate(rotation, a);
  return { rotation, translation: b.map((v, k) => v - moved[k]) };
}
const transform = ({ rotation, translation }, p) => quatRotate(rotation, p).map((v, k) => v + translation[k]);
const rms = (errors) => Math.sqrt(errors.reduce((sum, e) => sum + e * e, 0) / errors.length);

/** Express points in the club frame: origin at the grip, +Z to the hosel, +X to the marker farthest off the shaft. */
function toClubFrame(points, grip, hosel) {
  const unit = (v) => { const n = Math.hypot(...v); return v.map((c) => c / n); };
  const relative = points.map((p) => p.map((v, k) => v - points[grip][k])), z = unit(relative[hosel]);
  const off = relative.map((p) => { const along = p[0] * z[0] + p[1] * z[1] + p[2] * z[2]; return p.map((v, k) => v - along * z[k]); });
  const x = unit(off.reduce((best, p) => (Math.hypot(...p) > Math.hypot(...best) ? p : best)));
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return relative.map((p) => [x, y, z].map((axis) => p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2]));
}

/**
 * Average club shape over every frame that has all markers.
 * Throws when the evidence is too thin, collinear, or not one rigid club of constant length.
 */
export function calibrateClub(tracks, { grip, hosel, tolerance = DEFAULT_INLIER_TOLERANCE_M }) {
  const labels = tracks.map((track) => track.item), ends = [grip, hosel].map((name) => labels.indexOf(name));
  ends.forEach((index, i) => { if (index < 0) throw new Error(`Club landmark '${[grip, hosel][i]}' is not among the markers.`); });
  const shapes = [];
  for (let f = 0; f < tracks[0].frames; f++) if (tracks.every((track) => track.valid[f])) shapes.push(tracks.map((track) => pointAt(track, f)));
  if (shapes.length < MIN_CALIBRATION_FRAMES) throw new Error(`Club calibration needs at least ${MIN_CALIBRATION_FRAMES} frames with every marker; found ${shapes.length}.`);
  if (offLineDistance(shapes[0]) < MIN_OFF_LINE_M) throw new Error('Club markers are collinear; roll about the shaft is not observable.');
  let mean = shapes[0], aligned = shapes;
  for (let pass = 0; pass < 5; pass++) {
    aligned = shapes.map((shape) => { const motion = kabsch(shape, mean); return shape.map((p) => transform(motion, p)); });
    mean = mean.map((_, i) => meanPoint(aligned.map((shape) => shape[i])));
  }
  const local = toClubFrame(mean, ...ends), length = separation(local[ends[0]], local[ends[1]]);
  const spread = rms(aligned.flatMap((shape) => shape.map((p, i) => separation(p, mean[i]))));
  const drift = Math.max(...shapes.map((shape) => Math.abs(separation(shape[ends[0]], shape[ends[1]]) - length)));
  if (spread > tolerance || drift > tolerance) {
    throw new Error(`Club markers are not rigid: RMS ${(1000 * spread).toFixed(1)} mm, grip-to-hosel drift ${(1000 * drift).toFixed(1)} mm.`);
  }
  return { labels, local, grip: ends[0], hosel: ends[1], length, rms: spread };
}

/** Largest consistent marker set of one frame, by exhaustive triples: deterministic, no sampling. */
function consensus(local, observed, seen, tolerance) {
  const within = (motion) => seen.filter((i) => separation(transform(motion, local[i]), observed[i]) <= tolerance);
  const solve = (set) => kabsch(set.map((i) => local[i]), set.map((i) => observed[i]));
  const error = (motion, set) => rms(set.map((i) => separation(transform(motion, local[i]), observed[i])));
  let best = null, spatial = false;
  for (let i = 0; i < seen.length; i++) for (let j = i + 1; j < seen.length; j++) for (let k = j + 1; k < seen.length; k++) {
    const triple = [seen[i], seen[j], seen[k]];
    if (offLineDistance(triple.map((m) => local[m])) < MIN_OFF_LINE_M) continue;
    spatial = true;
    const set = within(solve(triple));
    // The triple itself must agree, and so must most of the visible markers.
    if (!triple.every((m) => set.includes(m)) || 2 * set.length <= seen.length) continue;
    const motion = solve(set), score = error(motion, set);
    if (!best || set.length > best.set.length || (set.length === best.set.length && score < best.score)) best = { motion, set, score };
  }
  return best ?? { reason: spatial ? FIT_REASON.NOT_RIGID : FIT_REASON.COLLINEAR };
}

/**
 * Fit the calibrated club to every frame.
 * Postcondition: a frame is valid only with three or more noncollinear agreeing markers;
 * its grip and hosel come from the calibrated shape, so their distance never changes.
 */
export function fitClub(tracks, calibration, { tolerance = DEFAULT_INLIER_TOLERANCE_M } = {}) {
  const ordered = calibration.labels.map((label) => {
    const track = tracks.find(({ item }) => item === label);
    if (!track) throw new Error(`Calibrated club marker '${label}' is missing from this capture.`);
    return track;
  });
  const frames = ordered[0].frames, blank = (width) => new Float32Array(width * frames).fill(Number.NaN);
  const pose = {
    frames, quaternions: blank(4), grip: blank(3), hosel: blank(3), rms: blank(1),
    valid: new Uint8Array(frames), inliers: new Uint8Array(frames), reasons: new Uint8Array(frames),
  };
  for (let f = 0; f < frames; f++) {
    const seen = ordered.flatMap((track, i) => (track.valid[f] ? [i] : []));
    if (seen.length < 3) { pose.reasons[f] = FIT_REASON.TOO_FEW_MARKERS; continue; }
    const found = consensus(calibration.local, ordered.map((track) => pointAt(track, f)), seen, tolerance);
    if (found.reason) { pose.reasons[f] = found.reason; continue; }
    pose.valid[f] = 1; pose.inliers[f] = found.set.length; pose.rms[f] = found.score;
    pose.quaternions.set(found.motion.rotation, 4 * f);
    pose.grip.set(transform(found.motion, calibration.local[calibration.grip]), 3 * f);
    pose.hosel.set(transform(found.motion, calibration.local[calibration.hosel]), 3 * f);
  }
  return pose;
}
