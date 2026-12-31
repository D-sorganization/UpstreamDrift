import { compatible, parseClip, type Clip } from '../traceSamples';

export type Golfer = { id: number; clips: Clip[]; bytes: number };

/** Unit "1" marks a ratio, which reads as a bare number. */
export const suffix = (unit: string) => (unit === '1' ? '' : ' ' + unit);
export const displayValue = (value: number) => Number(value.toPrecision(5));
export const reading = (value: number, unit: string) =>
  String(displayValue(value)) + suffix(unit);

export const HALF_TURN = new Map([['deg', 180], ['degrees', 180], ['°', 180], ['rad', Math.PI], ['radians', Math.PI]]);

/** Linear interpolation at p * (n - 1) in the ordered observations. */
export function quartiles(values: number[]) {
  if (!values.length || !values.every(Number.isFinite))
    throw new RangeError('Expected measured values');
  const sorted = [...values].sort((x, y) => x - y);
  const at = (p: number) => {
    const rank = p * (sorted.length - 1);
    const i = Math.floor(rank);
    const fraction = rank - i;
    if (!fraction) return sorted[i];
    return sorted[i] * (1 - fraction) + sorted[i + 1] * fraction;
  };
  return { low: at(0.25), median: at(0.5), high: at(0.75) };
}

export function read(player: Clip, clip: Clip, event: string, channel: string) {
  const index = clip.events.get(event);
  if (index === undefined) return { value: null, reason: 'Missing event' };
  if (!compatible(player, clip).channels.includes(channel))
    return { value: null, reason: 'Incompatible channel' };
  const value = clip.channels.get(channel)!.values[index];
  return { value, reason: value === null ? 'Gap' : '' };
}

export function distribution(player: Clip, golfers: Golfer[], event: string, channel: string) {
  const rows = golfers.map(({ id, clips }) => {
    const values = clips.map((clip) => read(player, clip, event, channel));
    const measured = values.flatMap(({ value }) => value === null ? [] : [value]);
    const value = measured.length ? quartiles(measured).median : null;
    return { id, values, value, count: measured.length };
  });
  const value = read(player, player, event, channel).value;
  const observed = rows.flatMap((row) => row.values.map((entry) => entry.value))
    .concat(value).filter((n) => n !== null);
  const limit = HALF_TURN.get(player.channels.get(channel)?.unit ?? '') ?? Infinity;
  const medians = rows.flatMap(({ value }) => value === null ? [] : [value]);
  return {
    rows,
    value,
    /** Angles this far apart usually wrap, and a plain median would then be wrong. */
    wide: Math.max(...observed) - Math.min(...observed) > limit,
    used: rows.reduce((total, row) => total + row.count, 0),
    contributors: medians.length,
    summary: medians.length < 3 ? null : quartiles(medians),
  };
}

/** One unreadable file out of sixty is only useful to a coach by name. */
async function open(file: File) {
  try {
    const clip = parseClip(JSON.parse(await file.text()));
    if (!clip.channels.size) throw new TypeError('Expected scalar channels');
    return clip;
  } catch (cause) {
    const known = cause instanceof TypeError || cause instanceof RangeError;
    throw new TypeError(`${file.name}: ${known ? cause.message : 'Cannot read the JSON'}`);
  }
}

/** A renamed export with the same clock and scalar recordings is still one observation. */
function sameRecording(a: Clip, b: Clip) {
  if (a.times.length !== b.times.length || a.channels.size !== b.channels.size) return false;
  if (a.times.some((t, i) => t !== b.times[i])) return false;
  for (const [key, trace] of a.channels) {
    const other = b.channels.get(key);
    if (!other || trace.values.some((v, i) => v !== other.values[i])) return false;
  }
  return true;
}

export async function importGolfer(player: Clip, previous: Golfer[], files: File[]) {
  const bytes = files.reduce((total, file) => total + file.size, 0);
  const existing = previous.flatMap((row) => row.clips);
  if (!files.length || files.length + existing.length > 60)
    throw new RangeError('Choose one or more files, up to 60 reference swings total');
  if (files.some((file) => file.size > 16 * 1024 * 1024))
    throw new RangeError('Each file must be at most 16 MiB');
  if (previous.reduce((n, row) => n + row.bytes, bytes) > 32 * 1024 * 1024)
    throw new RangeError('Keep the reference group within 32 MiB');
  const clips: Clip[] = [];
  for (const file of files) {
    const clip = await open(file);
    if ([player, ...existing, ...clips].some((prior) => sameRecording(clip, prior)))
      throw new RangeError(`${file.name}: Duplicate recording. Review the player and reference files.`);
    clips.push(clip);
  }
  return { clips, bytes };
}
