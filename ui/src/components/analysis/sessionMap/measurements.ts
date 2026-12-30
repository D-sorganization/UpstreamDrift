import { compatible, parseClip, sample, type Clip, type Point } from '../traceReview/traceSamples';

export type Settings = { channel: string; event: string; step: number; tolerance: number };
export type Attempt = { clip: Clip; error?: never } | { clip?: never; error: string };
export type Cell = {
  reference: Point | null;
  attempt: Point | null;
  delta: number | null;
  reason: string | null;
};
export const STEPS = [20, 50, 100];
export const TOLERANCES = [0, 2, 5];
const MIB = 1024 ** 2;

export async function readAttempts(files: readonly File[]): Promise<Attempt[]> {
  if (!files.length || files.length > 30) throw new RangeError('Select between 1 and 30 attempts.');
  if (
    files.some((file) => file.size > 16 * MIB) ||
    files.reduce((n, f) => n + f.size, 0) > 32 * MIB
  )
    throw new RangeError('Use up to 16 MiB per file and 32 MiB in total.');
  const attempts: Attempt[] = [];
  for (const file of files) {
    try {
      attempts.push({ clip: parseClip(JSON.parse(await file.text())) });
    } catch {
      attempts.push({ error: 'Invalid or unreadable GolfMetrics file' });
    }
  }
  return attempts;
}

// Round to nanoseconds to keep equal-distance ties stable after a change of clock origin.
function observations(clip: Clip, { channel, event }: Settings, targets: number[]) {
  const values = clip.channels.get(channel)!.values;
  const zero = clip.times[clip.events.get(event)!];
  const line = clip.times.map((t, i) => {
    const ms = (t - zero) * 1000;
    return { ms: Math.abs(ms) < 1e9 ? Math.round(ms * 1e6) / 1e6 : ms, value: values[i] };
  });
  return targets.map((ms) => sample(line, ms));
}

function difference(
  reference: Point | null,
  attempt: Point | null,
  target: number,
  tolerance: number,
  excluded: string | null,
): Cell {
  const gap = (reason: string): Cell => ({ reference, attempt, delta: null, reason });
  if (excluded) return gap(excluded);
  if (!reference || !attempt) return gap('Outside recording');
  if (Math.max(Math.abs(reference.ms - target), Math.abs(attempt.ms - target)) > tolerance)
    return gap('Too far from target');
  if (Math.abs(reference.ms - attempt.ms) > tolerance + 1e-9) return gap('Samples too far apart');
  if (reference.value === null || attempt.value === null) return gap('Missing observation');
  const delta = attempt.value - reference.value;
  return Number.isFinite(delta)
    ? { reference, attempt, delta, reason: null }
    : gap('Difference out of range');
}

export function exclude(
  reference: Clip,
  row: Attempt,
  { channel, event }: Settings,
): string | null {
  if (!row.clip) return row.error;
  const shared = compatible(reference, row.clip);
  if (!shared.events.includes(event)) return 'Missing event';
  if (!shared.channels.includes(channel)) return 'Missing or incompatible channel';
  return null;
}

/** One observation per row and target. No pooled golfer or population estimates. */
export function contrastMap(reference: Clip, attempts: Attempt[], settings: Settings) {
  const { step, tolerance, channel, event } = settings;
  if (
    !STEPS.includes(step) ||
    !TOLERANCES.includes(tolerance) ||
    !reference.channels.has(channel) ||
    !reference.events.has(event)
  )
    throw new RangeError('Invalid comparison settings');
  const offsets = Array.from({ length: 11 }, (_, i) => (i - 5) * step);
  const base = observations(reference, settings, offsets);
  const support = offsets.map(() => 0);
  let limit = 0;
  const rows = attempts.map((row) => {
    const reason = exclude(reference, row, settings);
    const series = !reason && row.clip ? observations(row.clip, settings, offsets) : null;
    const cells = base.map((point, i) => {
      const cell = difference(point, series?.[i] ?? null, offsets[i], tolerance, reason);
      if (cell.delta !== null) {
        support[i]++;
        limit = Math.max(limit, Math.abs(cell.delta));
      }
      return cell;
    });
    return { reason, cells };
  });
  return { offsets, rows, support, limit };
}
