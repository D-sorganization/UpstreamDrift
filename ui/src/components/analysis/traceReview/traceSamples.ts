/** Narrow, local reader for GolfMetrics.to_dict(). Events are sample indices. */
import { isRecord } from '@/api/schemas';

export interface Trace {
  unit: string;
  frame: string;
  definition: string;
  label: string;
  values: (number | null)[];
}
export type XYZ = readonly [number, number, number];
export interface PositionTrace {
  definition: string;
  label: string;
  values: (XYZ | null)[];
}

export interface Clip {
  paths?: Map<string, PositionTrace>;
  source: string;
  calibration: string;
  world: string;
  convention: string;
  times: number[];
  channels: Map<string, Trace>;
  events: Map<string, number>;
}
export type Point = { ms: number; value: number | null };

function text(value: unknown, key: string) {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`Missing ${key}`);
  return value;
}

function readChannels(raw: Record<string, unknown>, count: number) {
  const channels = new Map<string, Trace>();
  const paths = new Map<string, PositionTrace>();
  for (const [key, item] of Object.entries(raw)) {
    if (!isRecord(item) || !Array.isArray(item.values) || item.values.length !== count)
      throw new TypeError('Each channel needs one value per timestamp');
    const values: unknown[] = item.values;
    // Keep unsupported vectors out of both the scalar and world-position menus.
    if (values.every(Array.isArray)) {
      const definition = item.definition;
      if (
        item.unit === 'm' && item.frame === 'world' && key.trim() &&
        typeof definition === 'string' && definition.trim() &&
        values.every((v) =>
          v.length === 3 && v.every((x: unknown) => x === null || Number.isFinite(x))
        )
      ) {
        paths.set(key, {
          label: typeof item.label === 'string' && item.label.trim() ? item.label : key,
          definition,
          values: values.map((v) => v.includes(null) ? null : [v[0], v[1], v[2]]),
        });
      }
      continue;
    }
    if (!values.every((v): v is number | null => v === null || Number.isFinite(v)))
      throw new TypeError('Expected finite scalar measurements or null');
    channels.set(text(key, 'channel name'), {
      unit: text(item.unit, 'unit'),
      frame: text(item.frame, 'coordinate frame'),
      definition: text(item.definition, 'definition'),
      label: text(item.label ?? key, 'label'),
      values,
    });
  }
  return { channels, paths };
}

/** Reject ambiguous clocks, malformed channels, and event times in place of indices. */
export function parseClip(raw: unknown): Clip {
  if (
    !isRecord(raw) ||
    !isRecord(raw.channels) ||
    !isRecord(raw.provenance) ||
    !isRecord(raw.events) ||
    !Array.isArray(raw.times)
  )
    throw new TypeError('Select a GolfMetrics result with provenance and events');
  const { provenance, times } = raw;
  if (
    times.length < 2 ||
    times.length > 100_000 ||
    !times.every((v, i) => Number.isFinite(v) && (!i || v > times[i - 1])) ||
    !Number.isFinite(1000 * (times[times.length - 1] - times[0]))
  )
    throw new TypeError('Expected 2–100,000 increasing timestamps in seconds');
  const events = new Map<string, number>();
  for (const [key, index] of Object.entries(raw.events)) {
    if (typeof index !== 'number' || !Number.isInteger(index) || index < 0 || index >= times.length)
      throw new RangeError('Every event must index a recorded sample');
    events.set(text(key, 'event name'), index);
  }
  return {
    times,
    events,
    ...readChannels(raw.channels, times.length),
    source: text(provenance.source, 'source'),
    calibration: text(provenance.calibration_id, 'calibration ID'),
    world: text(provenance.world_frame, 'world frame'),
    convention: text(provenance.convention, 'convention'),
  };
}

/** Compare only scalar quantities defined the same way in both exports. */
export function compatible(a: Clip, b: Clip) {
  const events = [...a.events.keys()].filter((key) => b.events.has(key));
  const channels = [...a.channels.keys()].filter((key) => {
    const x = a.channels.get(key)!;
    const y = b.channels.get(key);
    return (
      a.world === b.world &&
      a.convention === b.convention &&
      y &&
      x.frame === y.frame &&
      x.definition === y.definition &&
      x.unit === y.unit
    );
  });
  return { events, channels };
}

/** Offset both clocks independently. No resampling, filling or time warping. */
export function align(a: Clip, b: Clip, event: string, channel: string): Point[][] {
  const shared = compatible(a, b);
  if (!shared.events.includes(event)) throw new RangeError('Select a shared event');
  if (!shared.channels.includes(channel)) throw new RangeError('Select a compatible channel');
  return [a, b].map((clip) => {
    const zero = clip.times[clip.events.get(event)!];
    const { values } = clip.channels.get(channel)!;
    return clip.times.map((t, index) => ({ ms: (t - zero) * 1000, value: values[index] }));
  });
}

/** First sample at the cursor or beyond it, using the original sorted clock. */
export function insertionIndex(line: Point[], ms: number, skipEqual = false) {
  let left = 0;
  let right = line.length;
  while (left < right) {
    const mid = Math.floor((left + right) / 2);
    const t = line[mid].ms;
    if (t < ms || (skipEqual && t === ms)) left = mid + 1;
    else right = mid;
  }
  return left;
}

// Subtracting a seconds-based event origin can shift equal times by a few
// trillionths of a millisecond. Never absorb a nearby distinct clock tick.
function tolerance(interval: number) {
  return Math.min(1e-8, interval * 1e-6);
}

function atTick(line: Point[], index: number, ms: number) {
  const t = line[index].ms;
  const before = t - (line[index - 1]?.ms ?? -Infinity);
  const after = (line[index + 1]?.ms ?? Infinity) - t;
  return Math.abs(t - ms) <= tolerance(Math.min(before, after));
}

/** Nearest recorded sample, earlier on ties. Never extend a recording. */
export function sample(line: Point[], ms: number): Point | null {
  if (!line.length || !Number.isFinite(ms)) return null;
  const right = insertionIndex(line, ms);
  if (right === 0 || right === line.length) {
    const edge = right === 0 ? 0 : right - 1;
    return atTick(line, edge, ms) ? line[edge] : null;
  }
  const a = line[right - 1];
  const b = line[right];
  return ms - a.ms <= b.ms - ms + tolerance(b.ms - a.ms) ? a : b;
}

/** Step to the immediately adjacent reference timestamp, even when it is a gap. */
export function stepTime(line: Point[], ms: number, direction: -1 | 1): number {
  const index = insertionIndex(line, ms, direction === 1);
  const next = direction === 1 ? index : index - 1;
  if (!line[next]) return ms;
  if (atTick(line, next, ms)) return line[next + direction]?.ms ?? ms;
  return line[next].ms;
}

export const title = (key: string) =>
  key.replace(/_/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
