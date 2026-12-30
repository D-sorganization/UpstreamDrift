/** Slope-limited interpolation of short gaps, with speed guards and pose quality (#17962).
 *
 * A filled frame is an estimate. It gets status INTERPOLATED and `valid` stays 0,
 * so measured traces still break at the gap.
 */
import { assertFiniteNumber, assertVec, unitQuat, quatConjugate, quatExp, quatLog, quatMultiply, quatRotate } from './quaternion.mjs';
import { FRAME_STATUS, MAX_SHORT_GAP_FRAMES, gapsOf, statusOf } from './traces.mjs';

export const FILL_REASON = Object.freeze({ NONE: 0, NO_CLOCK: 1, NO_SLOPE: 2, TOO_FAST: 3, IMPACT: 4, SPEED_JUMP: 5, HALF_TURN: 6 });
export const FILL_REASON_LABELS = Object.freeze([
  '', 'no recorded sample rate', 'fewer than two measured frames beside the gap', 'faster than a golf swing',
  'speed drops as at impact', 'speed jumps across the gap', 'rotation across the gap is ambiguous',
]);
/** Engineering limits: metres per second and radians per second. */
export const SPEED_LIMITS = Object.freeze({ club: 75, body: 20, clubRotation: 80 });
/** At or above this speed, losing at least this share of it inside a gap is treated as impact. */
const IMPACT_SPEED = 20, IMPACT_LOSS = 0.15;
const CLUB_ITEM = /club|shaft|grip|hosel|toe|heel|crown/i;

const norm = (v) => Math.hypot(v[0], v[1], v[2]);
function vectorAt(array, frame) {
  const point = [array[3 * frame], array[3 * frame + 1], array[3 * frame + 2]];
  assertVec(point);
  return point;
}

/** Shorten slope `m` to at most three chords. It acts on the vector: per axis, a turning path is flattened. */
export function limitSlope(m, chord) {
  assertVec(m); assertVec(chord);
  const length = norm(m), limit = 3 * norm(chord), scale = length > limit ? limit / length : 1;
  return Array.from(m, (v) => v * scale);
}

/** Cubic Hermite point at u in [0, 1] with limited end slopes (per unit u). */
export function limitedHermite(p0, p1, m0, m1, u) {
  assertVec(p0); assertVec(p1); assertFiniteNumber(u);
  if (u < 0 || u > 1) throw new RangeError('Expected u in [0, 1]');
  const chord = Array.from(p1, (v, k) => v - p0[k]), a = limitSlope(m0, chord), b = limitSlope(m1, chord);
  const u2 = u * u, u3 = u2 * u;
  return Array.from(p0, (v, k) => v + (3 * u2 - 2 * u3) * chord[k] + (u3 - 2 * u2 + u) * a[k] + (u3 - u2) * b[k]);
}

/** One-sided rate at a gap edge from `step(i)`, the change per frame i steps from the edge; null without evidence. */
function edgeRate(valid, edge, direction, step) {
  if (!valid[edge + direction]) return null;
  const near = step(0);
  return valid[edge + 2 * direction] ? step(1).map((v, k) => 1.5 * near[k] - 0.5 * v) : near;
}
/** Velocity (per frame) of a point at a gap edge. */
const edgeVelocity = (points, valid, edge, direction) => edgeRate(valid, edge, direction, (i) => {
  const inner = vectorAt(points, edge + i * direction), outer = vectorAt(points, edge + (i + 1) * direction);
  return inner.map((v, k) => direction * (outer[k] - v));
});

/** Why a point must not be interpolated over a gap; velocities are metres per second. */
export function judgeSpeeds(before, across, after, limit) {
  assertFiniteNumber(limit);
  for (const v of [before, across, after]) assertVec(v);
  const [b, x, a] = [before, across, after].map(norm);
  if (Math.max(a, b, x) > limit) return FILL_REASON.TOO_FAST;
  if (b >= IMPACT_SPEED && a <= (1 - IMPACT_LOSS) * b) return FILL_REASON.IMPACT;
  // Direction counts too: a marker swapped to another one can keep its speed.
  const miss = norm(Array.from(across, (v, k) => v - (before[k] + after[k]) / 2));
  if (miss > 0.5 * Math.max(a, b) + 1 || x < 0.5 * Math.min(a, b) - 1) return FILL_REASON.SPEED_JUMP;
  return FILL_REASON.NONE;
}

// The derivative is quadratic Bezier. Bound both halves by their control hulls.
function tooFast(chord, m0, m1, maxStep) {
  const a = limitSlope(m0, chord), b = limitSlope(m1, chord);
  const middle = chord.map((v, k) => 3 * v - a[k] - b[k]);
  const half = (edge) => edge.map((v, k) => (v + middle[k]) / 2);
  return Math.max(norm(chord), norm(a), norm(b), norm(half(a)), norm(half(b))) > maxStep;
}

/** Guarded point interpolation over one gap: { reason } or { at(u) }. */
function bridgePoint(points, valid, { start, end }, rate, limit) {
  const a = start - 1, b = end + 1, span = b - a, p0 = vectorAt(points, a), p1 = vectorAt(points, b);
  const m0 = edgeVelocity(points, valid, a, -1), m1 = edgeVelocity(points, valid, b, 1);
  if (!m0 || !m1) return { reason: FILL_REASON.NO_SLOPE };
  const perSecond = (v) => v.map((c) => c * rate), perGap = (v) => v.map((c) => c * span);
  const chord = p1.map((v, k) => v - p0[k]);
  const reason = judgeSpeeds(perSecond(m0), chord.map((v) => v * rate / span), perSecond(m1), limit);
  if (!reason && tooFast(chord, perGap(m0), perGap(m1), limit * span / rate)) return { reason: FILL_REASON.TOO_FAST };
  return { reason, at: (u) => limitedHermite(p0, p1, perGap(m0), perGap(m1), u) };
}

/** Rotation-vector rate at `phi` for body angular velocity `w` (inverse right Jacobian). */
function rotationVectorRate(phi, w) {
  const angle = norm(phi), cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const once = cross(phi, w), twice = cross(phi, once);
  const c = angle < 1e-4 ? 1 / 12 : 1 / angle ** 2 - (1 + Math.cos(angle)) / (2 * angle * Math.sin(angle));
  return w.map((v, k) => v + 0.5 * once[k] + c * twice[k]);
}

/** Guarded quaternion interpolation over one gap, as a limited cubic in the rotation vector from its start. */
function bridgeRotation(quaternions, valid, { start, end }, rate, limit) {
  const a = start - 1, b = end + 1, span = b - a, q = (f) => unitQuat(quaternions.subarray(4 * f, 4 * f + 4));
  const turn = (from, to) => quatLog(quatMultiply(quatConjugate(q(from)), q(to)));
  const spin = (edge, direction) => edgeRate(valid, edge, direction, (i) => {
    const near = edge + i * direction, far = near + direction;
    return turn(Math.min(near, far), Math.max(near, far));
  });
  const w0 = spin(a, -1), w1 = spin(b, 1), phi = turn(a, b);
  if (!w0 || !w1) return { reason: FILL_REASON.NO_SLOPE };
  if (norm(phi) > 0.9 * Math.PI) return { reason: FILL_REASON.HALF_TURN };
  if (Math.max(norm(w0), norm(w1), norm(phi) / span) * rate > limit) return { reason: FILL_REASON.TOO_FAST };
  const m0 = w0.map((v) => v * span), m1 = rotationVectorRate(phi, w1.map((v) => v * span));
  if (tooFast(phi, m0, m1, limit * span / rate)) return { reason: FILL_REASON.TOO_FAST };
  return { reason: FILL_REASON.NONE, at: (u) => quatMultiply(q(a), quatExp(limitedHermite([0, 0, 0], phi, m0, m1, u))) };
}

/**
 * Pose-quality record: { status, confidence, reasons }. Confidence is a display weight in
 * [0, 1], not a probability: 1 when measured, falling with distance from a measurement.
 */
function qualityOf(valid) {
  return { status: statusOf(valid), confidence: Float32Array.from(valid), reasons: new Uint8Array(valid.length) };
}

/** Fill every admissible short gap; `bridge(gap)` returns { reason, write(frame, u) }. */
function fillGaps(quality, rate, bridge) {
  const bridges = [], hasClock = Number.isFinite(rate) && rate > 0, { status, confidence, reasons } = quality;
  for (const gap of gapsOf(status)) {
    if (gap.status !== FRAME_STATUS.SHORT_GAP) continue;
    const { start, end } = gap, edge = Math.min(confidence[start - 1], confidence[end + 1]);
    const { reason, write } = hasClock ? bridge(gap) : { reason: FILL_REASON.NO_CLOCK };
    status.fill(reason ? FRAME_STATUS.DROPOUT : FRAME_STATUS.INTERPOLATED, start, end + 1);
    reasons.fill(reason, start, end + 1);
    if (reason) continue;
    bridges.push({ start: start - 1, end: end + 1 });
    for (let f = start; f <= end; f++) {
      write(f, (f - start + 1) / (end - start + 2));
      confidence[f] = edge * (1 - Math.min(f - start + 1, end - f + 1) / (MAX_SHORT_GAP_FRAMES + 1));
    }
  }
  return bridges;
}

/** Copy of a track with its short gaps interpolated or refused with a reason. */
export function fillTrack(track, rate) {
  const positions = Float32Array.from(track.positions), quality = qualityOf(track.valid);
  const limit = CLUB_ITEM.test(track.item) ? SPEED_LIMITS.club : SPEED_LIMITS.body;
  const bridges = fillGaps(quality, rate, (gap) => {
    const { reason, at } = bridgePoint(track.positions, track.valid, gap, rate, limit);
    return { reason, write: (f, u) => positions.set(at(u), 3 * f) };
  });
  return { ...track, ...quality, positions, bridges, gaps: gapsOf(quality.status), reasonLabels: FILL_REASON_LABELS };
}

/** Copy of a fitted club pose with short gaps interpolated; the hosel is rebuilt from the rigid shape. */
export function fillClubPose(pose, calibration, rate) {
  const quaternions = Float64Array.from(pose.quaternions), grip = Float32Array.from(pose.grip), hosel = Float32Array.from(pose.hosel);
  const quality = { ...qualityOf(pose.valid), inliers: pose.inliers };
  for (let f = 0; f < pose.frames; f++) if (pose.valid[f]) quality.confidence[f] = pose.inliers[f] / calibration.labels.length;
  const shaft = calibration.local[calibration.hosel].map((v, k) => v - calibration.local[calibration.grip][k]);
  const bridges = fillGaps(quality, rate, (gap) => {
    const hand = bridgePoint(pose.grip, pose.valid, gap, rate, SPEED_LIMITS.club), head = bridgePoint(pose.hosel, pose.valid, gap, rate, SPEED_LIMITS.club);
    const turn = bridgeRotation(pose.quaternions, pose.valid, gap, rate, SPEED_LIMITS.clubRotation);
    return {
      reason: head.reason || hand.reason || turn.reason,
      write(f, u) {
        const q = turn.at(u), origin = hand.at(u), offset = quatRotate(q, shaft);
        quaternions.set(q, 4 * f); grip.set(origin, 3 * f); hosel.set(origin.map((v, k) => v + offset[k]), 3 * f);
      },
    };
  });
  return { ...pose, quaternions, grip, hosel, quality, bridges };
}
