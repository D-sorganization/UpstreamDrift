/** Shared model/plate replay geometry. Positions are world metres, Z up. */
import { pathSegments, type GroundReactionResponse } from '@/api/groundReaction';

export interface PressureRow {
  key: string;
  label: string;
  color: string;
  dashed: boolean;
  x: number[];
  y: (number | null)[];
}

export interface Channel extends PressureRow {
  load: (number | null)[];
}

interface EventMark {
  name: string;
  time: number;
  index: number;
}
export interface PressureClock {
  times: number[];
  gapBefore: boolean[];
  events: EventMark[];
}

type Domain = [number, number];
export interface Plane {
  width: number;
  height: number;
  xr: Domain;
  yr: Domain;
  x: (value: number) => number;
  y: (value: number) => number;
}

/** Reject mismatched position vectors. Unavailable forces never acquire zero or the other source's values. */
export function pressureChannel(row: PressureRow, data: GroundReactionResponse): Channel | null {
  const n = data.time_s?.length;
  const prefix = (row.dashed ? 'measured_' : '') + row.key;
  const force = prefix + '_force_n';
  if (!n || row.x.length !== n || row.y.length !== n || (data.units?.[prefix + '_cop_m'] ?? 'm') !== 'm')
    return null;
  const vertical = data.traces?.[force]?.z;
  const valid = vertical?.length === n && (data.units?.[force] ?? 'N') === 'N';
  const load = valid ? vertical.map((v) => (Number.isFinite(v) ? v : null)) : Array<null>(n).fill(null);
  return { ...row, load };
}

/** Nearest original sample on an increasing, nonempty source clock. Ties go earlier. */
export function sampleIndex(times: number[], time: number): number {
  let lo = 0,
    hi = times.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (times[mid] < time) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && time - times[lo - 1] <= times[lo] - time ? lo - 1 : lo;
}

/** Detect discontinuities independently of the playback rate or zoom. */
export function pressureClock(times: number[], events: Record<string, number>): PressureClock | null {
  if (times.length < 2 || times.some((t, i) => !Number.isFinite(t) || (i > 0 && t <= times[i - 1])))
    return null;
  const steps = times
    .slice(1)
    .map((t, i) => t - times[i])
    .sort((a, b) => a - b);
  const mid = Math.floor(steps.length / 2);
  const median = (steps[mid] + steps[Math.floor((steps.length - 1) / 2)]) / 2;
  const gapBefore = times.map((t, i) => i > 0 && t - times[i - 1] > 1.5 * median);
  const marks: EventMark[] = [];
  for (const [name, time] of Object.entries(events)) {
    if (!Number.isFinite(time) || time < times[0] || time > times[times.length - 1]) continue;
    const index = sampleIndex(times, time);
    if (times[index] !== time && gapBefore[times[index] > time ? index : index + 1]) continue;
    marks.push({ name, time, index });
  }
  return { times, gapBefore, events: marks.sort((a, b) => a.time - b.time) };
}

function hasPoint(row: PressureRow, i: number): boolean {
  return Number.isFinite(row.x[i]) && Number.isFinite(row.y[i]);
}

/** Fit one fixed equal-scale viewport to paired observations from both sources. */
export function pressurePlane(rows: PressureRow[]): Plane | null {
  let left = Infinity,
    right = -Infinity,
    bottom = Infinity,
    top = -Infinity;
  for (const row of rows)
    row.x.forEach((x, i) => {
      const y = row.y[i];
      if (y === null || !hasPoint(row, i)) return;
      left = Math.min(left, x);
      right = Math.max(right, x);
      bottom = Math.min(bottom, y);
      top = Math.max(top, y);
    });
  if (left === Infinity) return null;
  const width = 420,
    height = 238;
  const scale = Math.min(
    (width - 48) / Math.max(0.05, right - left),
    (height - 48) / Math.max(0.05, top - bottom),
  );
  const cx = (right + left) / 2,
    cy = (top + bottom) / 2;
  return {
    width,
    height,
    xr: [cx - width / (2 * scale), cx + width / (2 * scale)],
    yr: [cy - height / (2 * scale), cy + height / (2 * scale)],
    x: (value) => width / 2 + (value - cx) * scale,
    y: (value) => height / 2 - (value - cy) * scale,
  };
}

/** No lines across clock jumps, missing positions, future observations or window boundaries. */
export function trailPaths(
  row: PressureRow,
  plane: Plane,
  clock: PressureClock,
  index: number,
  history: number,
): string[] {
  const { times, gapBefore } = clock;
  let start = index;
  while (start > 0 && times[index] - times[start - 1] <= history) start--;
  return continuousPaths(gapBefore, start, index, (first, end) => {
    const values = row.y.slice(first, end).map((value, j) => (hasPoint(row, first + j) ? value : null));
    return pathSegments(
      row.x.slice(first, end),
      values,
      0,
      plane.width,
      0,
      plane.height,
      plane.xr,
      plane.yr,
    );
  });
}

/** Draw each clock run independently, retaining both samples on either side of a dropout. */
export function continuousPaths(
  gapBefore: boolean[],
  start: number,
  last: number,
  draw: (first: number, end: number) => string[],
): string[] {
  const paths: string[] = [];
  for (let i = start; i <= last; i++) {
    if (i !== last && !gapBefore[i + 1]) continue;
    paths.push(...draw(start, i + 1));
    start = i + 1;
  }
  return paths;
}
