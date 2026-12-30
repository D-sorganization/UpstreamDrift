/** Deterministic rotating club with a known pose, shared by the SwingLab suites (#17961). */

/** Marker positions in the club frame, metres: origin at the grip end, +Z down the shaft, +X to the toe. */
export const CLUB_MARKERS = Object.freeze({
  GripEnd: [0, 0, 0], GripSide: [0.03, 0.01, 0.12], Hosel: [0, 0, 1.05],
  Toe: [0.1, 0.01, 1.08], Heel: [0.02, -0.02, 1.09], Crown: [0.05, 0.04, 1.06],
});

/** Seeded uniform noise in [-1, 1) (mulberry32). */
export function seededNoise(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2147483648 - 1;
  };
}

/** Row-major rotation of the club at time t: a fast swing about a tilted axis plus a slow roll. */
export function clubRotation(t) {
  const [a, b, c] = [-2.2 + 5 * t, 0.6, 1.4 * t].map((v) => [Math.cos(v), Math.sin(v)]);
  return multiply(multiply([a[0], 0, a[1], 0, 1, 0, -a[1], 0, a[0]], [1, 0, 0, 0, b[0], -b[1], 0, b[1], b[0]]), [c[0], -c[1], 0, c[1], c[0], 0, 0, 0, 1]);
}
const multiply = (p, q) => Array.from({ length: 9 }, (_, i) => [0, 1, 2].reduce((sum, k) => sum + p[3 * Math.floor(i / 3) + k] * q[3 * k + (i % 3)], 0));
const apply = (m, v) => [0, 3, 6].map((r) => m[r] * v[0] + m[r + 1] * v[1] + m[r + 2] * v[2]);

/**
 * Tracks shaped like `buildTrack` output, with the true pose of every frame.
 * `missing` maps a marker to unmeasured frames; `shifted` maps a marker to { frame: [dx, dy, dz] }.
 */
export function rotatingClub({ frames = 60, rate = 240, noise = 0, seed = 1, missing = {}, shifted = {} } = {}) {
  const random = seededNoise(seed), truth = [];
  const tracks = Object.keys(CLUB_MARKERS).map((item) => ({ item, frames, positions: new Float32Array(3 * frames), valid: new Uint8Array(frames).fill(1) }));
  for (let f = 0; f < frames; f++) {
    const t = f / rate, rotation = clubRotation(t), origin = [0.4 + 0.3 * t, 0.2 * Math.sin(3 * t), 0.9];
    const place = (local) => apply(rotation, local).map((v, k) => v + origin[k]);
    truth.push({ rotation, grip: place(CLUB_MARKERS.GripEnd), hosel: place(CLUB_MARKERS.Hosel) });
    for (const track of tracks) {
      const shift = shifted[track.item]?.[f] ?? [0, 0, 0];
      const position = place(CLUB_MARKERS[track.item]).map((v, k) => v + shift[k] + noise * random());
      if (missing[track.item]?.includes(f)) track.valid[f] = 0;
      else track.positions.set(position, 3 * f);
    }
  }
  return { tracks, truth, rate };
}
