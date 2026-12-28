import { insertionIndex } from '../traceSamples';
import type { Point, Clip, XYZ, PositionTrace } from '../traceSamples';

export type Moment = Point & { index: number; xyz: XYZ | null };
export type Plane = 'XY' | 'XZ' | 'ZY';

export function pathOptions(a: Clip, b: Clip) {
  if (!a.paths || a.world !== b.world || a.convention !== b.convention) return [];
  return [...a.paths]
    .filter(([key, p]) => p.definition === b.paths?.get(key)?.definition)
    .map(([key]) => key);
}

function track(clip: Clip, channel: PositionTrace, event: string, windowMs: number): Moment[] {
  const zero = clip.events.get(event);
  if (zero === undefined) throw new RangeError('Choose a shared event.');
  const origin = channel.values[zero];
  if (!origin) throw new RangeError('Missing event position. Choose another point or event.');
  const rows: Moment[] = [];
  let previous = -Infinity;
  for (const [index, t] of clip.times.entries()) {
    // Round the offset once to a nanosecond. Reject ambiguous clocks instead of merging samples.
    const ns = Math.round((t - clip.times[zero]) * 1e9);
    if (!Number.isSafeInteger(ns) || ns <= previous)
      throw new RangeError('Clock cannot resolve each sample to a nanosecond.');
    previous = ns;
    const ms = ns / 1e6;
    if (Math.abs(ms) > windowMs) continue;
    const p = channel.values[index];
    const xyz: XYZ | null = p ? [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]] : null;
    const value = xyz ? Math.hypot(...xyz) : null;
    if (value !== null && !Number.isFinite(value)) throw new RangeError('Invalid displacement.');
    rows.push({ index, ms, xyz, value });
  }
  return rows;
}

export function buildTracks(a: Clip, b: Clip, key: string, event: string, windowMs: number) {
  if (!Number.isFinite(windowMs) || windowMs <= 0)
    throw new RangeError('Choose a positive time window.');
  if (!pathOptions(a, b).includes(key)) throw new RangeError('Choose a matching position channel.');
  return [a, b].map((c) => track(c, c.paths!.get(key)!, event, windowMs));
}

/** Compare at the same resolution used for the event offsets. */
function exceeds(end: number, start: number, limit: number) {
  return Math.round((end - start) * 1e6) > limit * 1e6;
}

export function currentPoint(line: Moment[], ms: number, limit: number) {
  const observed = line[insertionIndex(line, ms, true) - 1];
  return observed && ms <= line[line.length - 1].ms && !exceeds(ms, observed.ms, limit)
    ? observed
    : null;
}

export function project([x, y, z]: XYZ, plane: Plane): [number, number] {
  if (plane === 'XY') return [x, y];
  return plane === 'XZ' ? [x, z] : [z, y];
}

export function viewRadius(tracks: Moment[][], plane: Plane) {
  let radius = 0;
  for (const line of tracks)
    for (const { xyz } of line) {
      if (!xyz) continue;
      const [x, y] = project(xyz, plane);
      radius = Math.max(radius, Math.abs(x), Math.abs(y));
    }
  return radius || 0.01;
}

/** Fit to a 400-unit square. Positive vertical values point up. */
export function coordinates(xyz: XYZ, plane: Plane, radius: number) {
  const [x, y] = project(xyz, plane);
  return [200 + (x / radius) * 170, 200 - (y / radius) * 170];
}

export function trail(line: Moment[], plane: Plane, radius: number, limit: number) {
  let d = '',
    last = -Infinity;
  for (const { xyz, ms } of line) {
    if (!xyz) {
      last = -Infinity;
      continue;
    }
    const [x, y] = coordinates(xyz, plane, radius);
    const start = exceeds(ms, last, limit);
    d += (start ? 'M' : 'L') + x.toFixed(2) + ' ' + y.toFixed(2) + (start ? 'l0 0' : '');
    last = ms;
  }
  return d;
}

/** At most 48 real observations ending at the current symbol. Never bridge a gap. */
export function recent(line: Moment[], ms: number, limit: number, windowMs: number) {
  const result: Moment[] = [];
  if (windowMs <= 0 || !currentPoint(line, ms, limit)?.xyz) return result;
  let next = ms;
  for (let i = insertionIndex(line, ms, true) - 1; i >= 0 && result.length < 48; i--) {
    const p = line[i];
    if (!p.xyz || exceeds(ms, p.ms, windowMs) || exceeds(next, p.ms, limit)) break;
    result.push(p);
    next = p.ms;
  }
  return result.reverse();
}
