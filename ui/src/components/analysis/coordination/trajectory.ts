/** The browser side of motion_matching.turn_replay. No body-angle interpolation. */
import { isRecord, fail } from '@/api/schemas';

export type Method = 'upper_trunk' | 'shoulder_girdle';
export type Alignment = 'elapsed' | 'phase';
type Pair = readonly [string, string];
type Angle = number | null;
type Column = { points: Pair | null; degrees: Angle[] };
export type Replay = {
  address: number;
  first: number;
  time: number[];
  cadence: number;
  club: number[];
  pelvis: Column;
  upper_trunk: Column;
  shoulder_girdle: Column;
};
export type Observation = {
  index: number;
  time: number;
  pelvis: Angle;
  upper: Angle;
  separation: Angle;
  club: number;
  breakBefore: boolean;
};
export type Track = { rows: Observation[]; duration: number; count: number; cadence: number };

function finite(value: unknown): number {
  return typeof value === 'number' &&
    Number.isFinite(value) &&
    Math.abs(value) * 1000 < Number.MAX_SAFE_INTEGER
    ? value
    : fail('Expected finite numbers');
}

function landmark(value: unknown): string {
  if (typeof value !== 'string' || !value.trim() || value.length > 80) fail('Invalid landmark name');
  return value;
}

function column(raw: unknown, count: number): Column {
  if (!isRecord(raw) || !Array.isArray(raw.degrees) || raw.degrees.length !== count)
    fail('Incorrect angle count');
  const degrees = raw.degrees.map((v: unknown) => (v === null ? null : finite(v)));
  const { points } = raw;
  if (points === null && degrees.every((v) => v === null)) return { points, degrees };
  if (!Array.isArray(points) || points.length !== 2 || points[0] === points[1])
    fail('Expected two distinct landmarks');
  return { points: [landmark(points[0]), landmark(points[1])], degrees };
}

/** Reject inconsistent clocks and incomplete array contracts before constructing any plot. */
export function readReplay(raw: unknown): Replay {
  if (!isRecord(raw) || raw.schema !== 'downswing-turns/1') fail('Choose a downswing-turns/1 JSON file');
  if (!Array.isArray(raw.times_s) || raw.times_s.length < 2 || raw.times_s.length > 8192)
    fail('Expected 2 to 8192 samples');
  const time = raw.times_s.map(finite);
  const n = time.length;
  const first = finite(raw.first_index),
    address = finite(raw.address_s),
    cadence = finite(raw.cadence_s);
  if (!Number.isSafeInteger(first) || first < 1 || !Number.isSafeInteger(first + n - 1))
    fail('Invalid source sample');
  if (
    address < 0 ||
    address >= time[0] ||
    cadence <= 0 ||
    time.some((t, i) => i > 0 && t <= time[i - 1])
  )
    fail('Invalid event clock');
  if (!Array.isArray(raw.club_support) || raw.club_support.length !== n)
    fail('Incorrect club marker count');
  const club = raw.club_support.map(finite);
  if (!club[0] || !club[n - 1] || club.some((v) => !Number.isInteger(v) || v < 0 || v > 3))
    fail('Invalid club support');
  const data = {
    time,
    first,
    address,
    cadence,
    club,
    pelvis: column(raw.pelvis, n),
    upper_trunk: column(raw.upper_trunk, n),
    shoulder_girdle: column(raw.shoulder_girdle, n),
  };
  if (makePath(data, 'upper_trunk').count < 2 && makePath(data, 'shoulder_girdle').count < 2)
    fail('No paired turn samples');
  return data;
}

function match(a: Pair | null, b: Pair | null): boolean {
  return !!(a && b && a[0] === b[0] && a[1] === b[1]);
}

export function mismatch(a: Replay, b: Replay, key: Method): string | null {
  if (!match(a.pelvis.points, b.pelvis.points)) return 'The pelvis landmarks differ.';
  if (!match(a[key].points, b[key].points)) return 'The upper landmarks differ or are unavailable.';
  return null;
}

export function makePath(data: Replay, key: Method): Track {
  const { time, cadence } = data;
  const rows = time.map((t, i) => {
    const pelvis = data.pelvis.degrees[i],
      upper = data[key].degrees[i];
    const separation = pelvis === null || upper === null ? null : finite(upper - pelvis);
    return {
      time: t,
      index: data.first + i,
      pelvis,
      upper,
      separation,
      club: data.club[i],
      breakBefore: i > 0 && t - time[i - 1] > 1.5 * cadence,
    };
  });
  return {
    rows,
    count: rows.filter((r) => r.separation !== null).length,
    cadence,
    duration: time[time.length - 1] - time[0],
  };
}

function elapsed(track: Track, progress: number, mode: Alignment, span: number): number {
  return progress * (mode === 'phase' ? track.duration : span);
}

/** Coordinate on a common normalized slider. In elapsed mode the shorter path ends early. */
export function positionOf(track: Track, i: number, mode: Alignment, span: number): number {
  return (track.rows[i].time - track.rows[0].time) / (mode === 'phase' ? track.duration : span);
}

function lowerBound(rows: Observation[], t: number) {
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].time < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Inspect the closest original observation. A time gap has no surrogate pose. */
export function sampleAt(
  track: Track,
  progress: number,
  mode: Alignment,
  span: number,
): Observation | null {
  const offset = elapsed(track, progress, mode, span);
  const { rows } = track;
  if (offset < 0 || offset > track.duration + 1e-10) return null;
  const time = offset + rows[0].time;
  const right = lowerBound(rows, time);
  if (!right) return rows[0];
  const prev = rows[right - 1],
    next = rows[right];
  if (!next) return prev;
  const before = time - prev.time,
    after = next.time - time;
  if (next.breakBefore && Math.min(before, after) > track.cadence / 2) return null;
  return before <= after ? prev : next;
}

/** Move exactly one source sample or enter the next recorded region from an empty interval. */
export function nextPosition(
  track: Track,
  progress: number,
  mode: Alignment,
  span: number,
  direction: -1 | 1,
): number | null {
  const current = sampleAt(track, progress, mode, span);
  const { rows } = track;
  const target = rows[0].time + elapsed(track, progress, mode, span);
  const i = current
    ? current.index - rows[0].index + direction
    : lowerBound(rows, target) + (direction === 1 ? 0 : -1);
  return i < 0 || i >= rows.length ? null : positionOf(track, i, mode, span);
}
