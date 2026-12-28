/** Coordinates in the common 260 × 260 inner SVG viewport. */
import type { Alignment, Observation, Track } from './trajectory';

export const SIZE = 260;
type Point = readonly [number, number];
type Axis = { map: (value: number) => number; ticks: number[] };
export type Axes = { mode: Alignment | 'angles'; x: Axis; y: Axis };

function axis(low: number, high: number, steps: number, invert = false): Axis {
  const map = (value: number) => (SIZE * (value - low)) / (high - low);
  return {
    map: invert ? (v: number) => SIZE - map(v) : map,
    ticks: Array.from({ length: steps + 1 }, (_, i) => low + ((high - low) * i) / steps),
  };
}

function domain(tracks: Track[], field: 'pelvis' | 'upper' | 'separation') {
  let min = Infinity,
    max = -Infinity;
  for (const track of tracks) {
    for (const row of track.rows) {
      const v = row[field];
      if (v === null || row.separation === null) continue;
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  }
  return min <= max ? { mid: (min + max) / 2, span: max - min } : { mid: 0, span: 0 };
}

function step(span: number) {
  const target = Math.max(span / 6, 1);
  const unit = 10 ** Math.floor(Math.log10(target));
  return ([1, 2, 2.5, 5, 10].find((n) => n * unit >= target) ?? 10) * unit;
}

function angleAxis(mid: number, span: number, invert: boolean) {
  // Separate equal angular scale and marker padding from the choice of grid interval.
  const half = Math.max(6, span * 0.59);
  const unit = step(2 * half);
  const first = Math.ceil((mid - half) / unit);
  const last = Math.floor((mid + half) / unit);
  const { map } = axis(mid - half, mid + half, 1, invert);
  return { map, ticks: Array.from({ length: last - first + 1 }, (_, i) => (first + i) * unit) };
}

/** One square, same units per degree horizontally and vertically. */
export function coordinationAxes(tracks: Track[]): Axes {
  const x = domain(tracks, 'pelvis'),
    y = domain(tracks, 'upper');
  const span = Math.max(x.span, y.span);
  return { mode: 'angles', x: angleAxis(x.mid, span, false), y: angleAxis(y.mid, span, true) };
}

export function temporalAxes(tracks: Track[], mode: Alignment): Axes {
  const y = domain(tracks, 'separation');
  const end = mode === 'phase' ? 100 : 1000 * Math.max(...tracks.map((t) => t.duration));
  return { mode, x: axis(0, end, 4), y: angleAxis(y.mid, y.span, true) };
}

export function coordinate(row: Observation | null, track: Track, axes: Axes): Point | null {
  if (!row || row.separation === null || row.upper === null || row.pelvis === null) return null;
  if (axes.mode === 'angles') return [axes.x.map(row.pelvis), axes.y.map(row.upper)];
  const time = row.time - track.rows[0].time;
  return [
    axes.x.map(axes.mode === 'phase' ? (100 * time) / track.duration : time * 1000),
    axes.y.map(row.separation),
  ];
}

/** Retain isolated measurements and never draw a line across a missing frame. */
export function segments(track: Track, axes: Axes) {
  const paths: Point[][] = [];
  let active: Point[] | null = null;
  for (const row of track.rows) {
    const point = coordinate(row, track, axes);
    if (!point || row.breakBefore) active = null;
    if (!point) continue;
    if (!active) {
      active = [];
      paths.push(active);
    }
    active.push(point);
  }
  return {
    paths,
    start: coordinate(track.rows[0], track, axes),
    end: coordinate(track.rows[track.rows.length - 1], track, axes),
  };
}
