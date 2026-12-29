import { isRecord } from '@/api/schemas';
import type { Clip } from '../traceSamples';

const format = 'upstreamdrift/personal-range/1';
export const maxBytes = 32 * 1024;
export const maxCue = 160;
export const radii = [1, 2, 3];

export interface Settings {
  channel: string;
  event: string;
  lower: number;
  upper: number;
  radius: number;
  cue: string;
}
export interface Plan extends Settings {
  format: string;
  definition: string;
  frame: string;
  unit: string;
  world: string;
  convention: string;
}

export function parseLimit(raw: string) {
  const text = raw.trim();
  const value = Number(text);
  if (
    !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) ||
    !Number.isFinite(value) ||
    (value === 0 && /[1-9]/.test(text.split(/e/i)[0]))
  )
    throw new RangeError('Enter both limits as finite decimal numbers.');
  return value;
}

/** Copy only the fields needed to check and apply this coach's settings. */
export function makePlan(clip: Clip, settings: Settings): Plan {
  const { channel, event, lower, upper, radius, cue } = settings;
  const trace = clip.channels.get(channel);
  if (!trace || !clip.events.has(event))
    throw new RangeError('Choose a measurement and event present in this player clip.');
  if (
    !Number.isFinite(lower) ||
    !Number.isFinite(upper) ||
    !(lower < upper) ||
    !Number.isFinite(upper - lower)
  )
    throw new RangeError('Choose finite limits with the lower limit below the upper limit.');
  if (!radii.includes(radius))
    throw new RangeError('Check one, two or three samples on either side.');
  if (typeof cue !== 'string' || cue.length > maxCue)
    throw new TypeError('Use a cue of up to ' + maxCue + ' characters.');
  const { frame, definition, unit } = trace;
  return {
    format,
    channel,
    event,
    lower,
    upper,
    radius,
    cue,
    frame,
    definition,
    unit,
    world: clip.world,
    convention: clip.convention,
  };
}

function validated(clip: Clip, raw: unknown) {
  if (!isRecord(raw)) throw new TypeError('Select a personal range plan.');
  const { channel, event, lower, upper, radius, cue } = raw;
  if (
    typeof channel !== 'string' ||
    typeof event !== 'string' ||
    typeof lower !== 'number' ||
    typeof upper !== 'number' ||
    typeof radius !== 'number' ||
    typeof cue !== 'string'
  )
    throw new TypeError('Incomplete personal range settings.');
  const plan = makePlan(clip, { channel, event, lower, upper, radius, cue });
  const entries = Object.entries(plan);
  if (
    Object.keys(raw).length !== entries.length ||
    entries.some(([key, value]) => raw[key] !== value)
  )
    throw new TypeError('Plan format or measurement details do not match this clip.');
  return plan;
}

function bounded(text: string) {
  if (new TextEncoder().encode(text).byteLength > maxBytes)
    throw new RangeError('Plan exceeds 32 KiB. Check the measurement definition.');
  return text;
}

export function readPlan(clip: Clip, text: string): Plan {
  return validated(clip, JSON.parse(bounded(text)));
}
export function encodePlan(plan: Plan) {
  return bounded(JSON.stringify(plan, null, 2));
}

type Position = 'Inside' | 'Above' | 'Below' | 'Gap' | 'Outside clip';
export interface Reading {
  offset: number;
  index: number | null;
  value: number | null;
  ms: number | null;
  status: Position;
}

function summarize(rows: Reading[]) {
  if (rows.some((r) => r.value === null)) return 'Incomplete window';
  if (!rows.every((r) => r.status === rows[0].status)) return 'Varies by sample';
  return 'All ' + rows[0].status.toLowerCase();
}

/** A discrete event-index sensitivity check. No interpolation between observations. */
export function assess(clip: Clip, plan: Plan) {
  const { event, channel, radius, lower, upper } = validated(clip, plan);
  const center = clip.events.get(event)!;
  const { values } = clip.channels.get(channel)!;
  const rows = Array.from({ length: 2 * radius + 1 }, (_, i): Reading => {
    const offset = i - radius;
    const index = center + offset;
    if (index < 0 || index >= clip.times.length)
      return { offset, index: null, value: null, ms: null, status: 'Outside clip' };
    const ms = 1000 * (clip.times[index] - clip.times[center]);
    const value = values[index];
    const status =
      value === null ? 'Gap' : value < lower ? 'Below' : value > upper ? 'Above' : 'Inside';
    return { offset, index, value, ms, status };
  });
  return { rows, summary: summarize(rows) };
}
