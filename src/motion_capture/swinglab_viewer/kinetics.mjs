/** Execution-zone windows and club forces (#17936). Same arithmetic as swinglab_kinetics.py. */
import { cross3, dot3, functionalPlane, minus3, norm3, windowFit } from './planes.mjs';

export const KINETICS_TAG = 'Derived (Club Preset)';
const STANDARD_GRAVITY = 9.80665, MIN_PLANE_COVERAGE = 2 / 3, TOP_SEARCH_S = 0.4;
const planeDegrees = 180 / Math.PI;

/** Rounded from ClubInertialPreset.from_club; a test compares them. MOI: heel-toe, shaft, face-back. */
export const CLUB_PRESETS = Object.freeze({
  driver: { label: 'Driver', massKg: 0.315, comOffsetM: 0.254310, moi: [0.049835, 0.000525, 0.049979] },
  '3_wood': { label: '3-Wood', massKg: 0.33, comOffsetM: 0.233142, moi: [0.044700, 0.000455, 0.044825] },
  '7_iron': { label: '7-Iron', massKg: 0.395, comOffsetM: 0.183337, moi: [0.034198, 0.000246, 0.034265] },
  sand_wedge: { label: 'Wedge', massKg: 0.455, comOffsetM: 0.155132, moi: [0.031726, 0.000196, 0.031778] },
});

/** First and last frame around `seed` with the head below the grip, or null. */
export function shaftWindow(club, grip, seed) {
  const drop = f => club[f] && grip[f] ? club[f][2] - grip[f][2] : NaN;
  if (!(drop(seed) < 0)) return null;
  const edge = step => {
    let last = seed;
    for (let f = seed; f >= 0 && f < club.length; f += step) {
      if (drop(f) >= 0) return last;
      if (drop(f) < 0) last = f;
    }
    return null;
  };
  const window = [edge(-1), edge(1)];
  return window.includes(null) ? null : window;
}

/** Frame of the lowest finite score in [from, to], or null. */
function lowestFrame(score, from, to) {
  let best = null;
  for (let f = from; f <= to; f++) if (Number.isFinite(score(f)) && (best === null || score(f) < score(best))) best = f;
  return best;
}

/** P6–P8 and P4–P7. A pin the user moved replaces the detected frame; an unmoved guide never does. */
export function swingWindows(club, grip, rate, pins) {
  if (!Number.isFinite(rate) || rate <= 0) return { execution: null, downswing: null };
  const speed = f => club[f] && grip[f] && club[f-1] && club[f+1] ? norm3(minus3(club[f+1], club[f-1])) : NaN;
  const zone = shaftWindow(club, grip, lowestFrame(f => -speed(f), 1, club.length-2));
  const top = zone && rate ? lowestFrame(speed, Math.max(1, zone[0] - Math.round(TOP_SEARCH_S*rate)), zone[0]) : null;
  const impact = zone && lowestFrame(f => club[f]?.[2], ...zone);
  const between = (start, a, end, b) => {
    const moved = [start, end].filter(i => pins?.edited(i));
    const frames = [[start, a], [end, b]].map(([i, f]) => moved.includes(i) ? pins.frames[i] : f ?? null);
    if (frames.includes(null) || frames[1] - frames[0] < 2) return null;
    return { frames, source: moved.length ? 'Includes pins' : 'Shaft horizontal' };
  };
  return { execution: between(5, zone?.[0], 7, zone?.[1]), downswing: between(3, top, 6, impact) };
}

/** Fit measured samples only; at least two thirds of the window must be measured. */
export const swingPlane = (club, [start, end], rate) => functionalPlane(club, start, end, rate, MIN_PLANE_COVERAGE);

/** Degrees from horizontal, and the plane's level line against +X with right positive. */
export function planeAngles([x, y, z], confirmed) {
  const level = Math.hypot(x, y);
  return {
    inclination: Math.atan2(level, Math.abs(z)) * planeDegrees,
    direction: confirmed && level > 1e-6 ? (y ? Math.atan(x / y) * planeDegrees : Math.sign(x) * 90) : null,
  };
}

/** Newton-Euler wrench at the grip per frame; spin about the shaft is unobserved and left out. */
export function clubKinetics(club, grip, planes, rate, { massKg, comOffsetM, moi }) {
  const shaft = club.map((head, f) => {
    const span = head && grip[f] ? minus3(grip[f], head) : null, length = span ? norm3(span) : 0;
    return length > 1e-6 ? span.map(v => v / length) : null;
  });
  const center = club.map((head, f) => shaft[f] && head.map((v, k) => v + comOffsetM*shaft[f][k]));
  return club.map((_, f) => {
    const motion = windowFit(center, f, rate), turn = windowFit(shaft, f, rate), plane = planes[f];
    if (!motion || !turn) return null;
    const force = motion.accelerationMps2.map((a, k) => massKg*(a + (k === 2 ? STANDARD_GRAVITY : 0)));
    const spin = cross3(shaft[f], turn.accelerationMps2), moment = cross3(minus3(grip[f], center[f]), force);
    const couple = spin.map((v, k) => v*(moi[0] + moi[2])/2 - moment[k]);
    const row = { force, couple, tangential: null, radial: null, normal: null };
    if (!plane?.normal) return row;
    const speed = norm3(plane.velocityMps), tangent = plane.velocityMps.map(v => v / speed);
    return { ...row, tangential: dot3(force, tangent), radial: dot3(force, cross3(plane.normal, tangent)), normal: dot3(force, plane.normal) };
  });
}
