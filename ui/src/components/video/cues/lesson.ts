import { isRecord } from '@/api/schemas';

export interface Cue {
  title: string;
  start: number;
  end: number | null;
  observation: string;
  practice: string;
}
export interface ClipId {
  id: string;
  size: number;
  duration: number;
}
export const maxCues = 40;
export const maxImportBytes = 512 * 1024;
const chunk = 8 * 1024 * 1024;

/** A local file identity built from ordered SHA-256 chunk digests. No name or bytes in the lesson. */
export async function identify(file: Blob, subtle: SubtleCrypto, signal?: AbortSignal) {
  if (!file.size || !subtle)
    throw new Error('File matching needs a nonempty video in a secure browser context.');
  const parts = new Uint8Array(Math.ceil(file.size / chunk) * 32);
  for (let offset = 0, j = 0; offset < file.size; offset += chunk, j += 32) {
    signal?.throwIfAborted();
    const bytes = await file.slice(offset, Math.min(file.size, offset + chunk)).arrayBuffer();
    parts.set(new Uint8Array(await subtle.digest('SHA-256', bytes)), j);
  }
  signal?.throwIfAborted();
  const id = await subtle.digest('SHA-256', parts);
  return Array.from(new Uint8Array(id), (v) => v.toString(16).padStart(2, '0')).join('');
}

function text(v: unknown, limit: number) {
  if (typeof v !== 'string' || v.length > limit) throw new Error('Check cue title and notes.');
  return v;
}
function validCue(raw: unknown, duration: number): Cue {
  if (!isRecord(raw)) throw new TypeError('Expected a cue.');
  const { start, end } = raw;
  if (typeof start !== 'number' || !Number.isFinite(start) || start < 0 || start > duration)
    throw new RangeError('Start must be within the recording.');
  if (
    end !== null &&
    (typeof end !== 'number' || !Number.isFinite(end) || end <= start || end > duration)
  )
    throw new RangeError('Choose an end after the start within the recording.');
  return {
    title: text(raw.title, 80),
    start,
    end,
    observation: text(raw.observation, 800),
    practice: text(raw.practice, 800),
  };
}

export function mark(cue: Cue, edge: 'start' | 'end' | 'still', time: number, duration: number) {
  if (!Number.isFinite(duration) || duration <= 0) throw new RangeError('Wait for video metadata.');
  const change = edge === 'still' ? { start: time, end: null } : { [edge]: time };
  return validCue({ ...cue, ...change }, duration);
}

function validated(raw: unknown, duration: number) {
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > maxCues)
    throw new RangeError('A lesson needs 1 to 40 cues.');
  return raw.map((c) => validCue(c, duration));
}
function identity({ id, size, duration }: ClipId) {
  if (
    !/^[a-f0-9]{64}$/.test(id) ||
    !Number.isSafeInteger(size) ||
    size < 1 ||
    !Number.isFinite(duration) ||
    duration <= 0
  )
    throw new TypeError('Missing recording identity.');
  return { id, size, duration };
}
export function encode(cues: Cue[], clip: ClipId) {
  return JSON.stringify({ version: 1, clip: identity(clip), cues: validated(cues, clip.duration) });
}

export function decode(json: string, clip: ClipId) {
  if (json.length > maxImportBytes) throw new RangeError('Lesson file exceeds the size limit.');
  const raw: unknown = JSON.parse(json);
  if (!isRecord(raw) || raw.version !== 1 || !isRecord(raw.clip))
    throw new TypeError('Unknown lesson format.');
  const { id, size, duration } = identity(clip);
  if (
    raw.clip.id !== id ||
    raw.clip.size !== size ||
    typeof raw.clip.duration !== 'number' ||
    !Number.isFinite(raw.clip.duration) ||
    Math.abs(raw.clip.duration - duration) > 0.001
  )
    throw new Error('This lesson belongs to a different recording.');
  return validated(raw.cues, duration);
}

export function move(cues: Cue[], from: number, to: number) {
  if (!Number.isInteger(from) || !Number.isInteger(to) || !cues[from] || !cues[to])
    throw new RangeError('Select an existing cue.');
  const result = [...cues];
  result.splice(to, 0, ...result.splice(from, 1));
  return result;
}

export function interval({ start, end }: Cue) {
  return start.toFixed(3) + ' s' + (end === null ? '' : ' – ' + end.toFixed(3) + ' s');
}

export function handout(cues: Cue[]) {
  const positions = cues.map((c, i) =>
    [
      i + 1 + '. ' + (c.title.trim() || 'Position'),
      interval(c),
      c.observation.trim() && 'Observation\n' + c.observation.trim(),
      c.practice.trim() && 'Practice\n' + c.practice.trim(),
    ]
      .filter(Boolean)
      .join('\n'),
  );
  return ['Swing lesson', 'Times follow the video clock.', ...positions].join('\n\n') + '\n';
}
