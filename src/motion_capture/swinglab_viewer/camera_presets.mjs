/** Camera presets placed from the golfer's address, not from fixed axes (#17964). */
import { leadSide } from './trace_drawer.mjs';

export const CAMERA_PRESETS = Object.freeze(['Face-On', 'DTL', 'Overhead', 'Impact']);
/** Share of the recording, from its start, taken as address. */
const ADDRESS_SHARE = 0.1;

/** Horizontal facing, trail direction, framing sphere and low point of a capture; +Z is up. */
export function addressView(tracks) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], side = [0, 0];
  const [left, right, club] = ['LUprArm', 'RUprArm', 'Club'].map((name) => tracks.find(({ item }) => item === name));
  let low = null;
  for (const track of tracks.flatMap(t=>[t,...(t.club ?? [])])) for (let f = 0; f < track.frames; f++) {
    if (!track.valid[f]) continue;
    const p = track.positions.subarray(3 * f, 3 * f + 3);
    for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    if (track === club && (!low || p[2] < low[2])) low = Array.from(p);
  }
  const frames = left && right ? Math.max(1, Math.ceil(ADDRESS_SHARE * left.frames)) : 0;
  for (let f = 0; f < frames; f++) if (left.valid[f] && right.valid[f]) for (let k = 0; k < 2; k++) side[k] += right.positions[3 * f + k] - left.positions[3 * f + k];
  const length = Math.hypot(...side), assumed = length < 1e-6, [x, y] = assumed ? [0, -1] : side.map((v) => v / length);
  const empty = !Number.isFinite(lo[0]), center = empty ? [0, 0, 1] : lo.map((v, k) => (v + hi[k]) / 2);
  const toRight = leadSide(tracks) === 'R' ? -1 : 1;
  return {
    assumed, center, low: low ?? center, size: empty ? 2 : Math.max(1, Math.hypot(...hi.map((v, k) => v - lo[k]))),
    // Up x (left to right) points out of the chest.
    front: [-y, x], trail: [toRight * x, toRight * y],
  };
}

/** Orbit { yaw, pitch, distance, target } of a named preset. */
export function cameraPreset(name, { front, trail, center, low, size }) {
  const yaw = (direction) => Math.atan2(direction[1], direction[0]);
  switch (name) {
    case 'Face-On': return { yaw: yaw(front), pitch: 0.05, distance: 1.1 * size, target: center };
    case 'DTL': return { yaw: yaw(trail), pitch: 0.05, distance: 1.1 * size, target: center };
    case 'Overhead': return { yaw: yaw(front), pitch: 1.5, distance: 1.2 * size, target: center };
    case 'Impact': return { yaw: yaw(front), pitch: 0.12, distance: 0.45 * size, target: [low[0], low[1], low[2] + 0.1] };
    case 'Home': return { yaw: yaw(front) + 0.5, pitch: 0.15, distance: 1.1 * size, target: center };
    default: throw new RangeError(`Unknown camera preset '${name}'.`);
  }
}
