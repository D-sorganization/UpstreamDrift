/** Bounded reader for the two repository OpenSim TRC v4 marker writers. */
export type Vec = [number, number, number];
export type Point = Vec | null;
export interface MarkerFrame {
  id: number;
  time: number;
  points: Point[];
}
export interface Clip {
  names: string[];
  rate: number;
  frames: MarkerFrame[];
}
export const MAX_FILE_BYTES = 16 * 1024 * 1024;
const MAX_SAMPLES = 500_000;
const DECIMAL = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;

function numberCell(cell: string, field: string) {
  const value = Number(cell);
  if (!DECIMAL.test(cell.trim()) || !Number.isFinite(value)) throw new Error('Invalid ' + field + '.');
  return value;
}

function point(cells: string[], start: number, scale: number): Point {
  const xyz: Vec = [0, 0, 0];
  let missing = false;
  for (let d = 0; d < 3; d++) {
    const raw = cells[start + d].trim();
    if (!raw || /^NaN$/i.test(raw)) missing = true;
    else {
      xyz[d] = numberCell(raw, 'marker coordinate') * scale;
      if (Math.abs(xyz[d]) * 1000 > Number.MAX_SAFE_INTEGER)
        throw new Error('Coordinate outside the millimetre display range.');
    }
  }
  return missing ? null : xyz;
}

function labels(lines: string[], count: number) {
  const [frame, time, ...row] = lines[3].split('\t', 3 * count + 3);
  if (
    frame !== 'Frame#' ||
    time !== 'Time' ||
    row.length < 3 * count - 2 ||
    row.length > 3 * count ||
    row.some((c, i) => i % 3 !== 0 && c.trim())
  )
    throw new Error('Check TRC label columns.');
  const names = Array.from({ length: count }, (_, i) => row[i * 3].trim());
  if (new Set(names).size !== count || names.some((name) => !name || name.length > 96))
    throw new Error('Use unique, non-empty marker labels up to 96 characters.');
  const axes = lines[4].trim().split('\t', 3 * count + 1);
  if (
    axes.length !== 3 * count ||
    axes.some((value, i) => value !== 'XYZ'[i % 3] + (Math.floor(i / 3) + 1))
  )
    throw new Error('Expected numbered X, Y, Z axes for each marker.');
  return names;
}

/** Coordinates are converted to metres. A partially missing point is unavailable as a whole. */
export function parseTrc(text: string): Clip {
  if (text.length > MAX_FILE_BYTES) throw new Error('TRC size exceeds 16 MiB.');
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/, MAX_SAMPLES + 16);
  if (lines.length >= MAX_SAMPLES + 16) throw new Error('Too many TRC rows.');
  if (lines.length < 6 || !lines[0].startsWith('PathFileType\t4\t(X/Y/Z)\t'))
    throw new Error('Choose a tab-separated OpenSim TRC v4 file.');
  if (!lines[1].startsWith('DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits'))
    throw new Error('Unexpected TRC metadata layout.');
  const meta = lines[2].split('\t', 8);
  if (meta.length < 5) throw new Error('Incomplete TRC metadata.');
  const rate = numberCell(meta[0], 'data rate');
  if (rate <= 0) throw new Error('Data rate must be positive.');
  const length = numberCell(meta[2], 'frame count');
  const count = numberCell(meta[3], 'label count');
  if (
    !Number.isSafeInteger(length) ||
    length < 2 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    count > 256 ||
    length * count > MAX_SAMPLES
  )
    throw new Error('Use at least two frames, at most 256 markers and 500,000 marker samples.');
  if (meta[4] !== 'm' && meta[4] !== 'mm') throw new Error('TRC units must be m or mm.');
  const scale = meta[4] === 'm' ? 1 : 0.001;
  const names = labels(lines, count);
  const rows = lines.slice(5).filter((line) => line.trim());
  if (rows.length !== length) throw new Error('TRC frame count disagrees with its header.');
  const frames: MarkerFrame[] = [];
  for (const line of rows) {
    const cells = line.split('\t', 3 * count + 3);
    if (cells.length !== 2 + count * 3)
      throw new Error('Check the marker columns at row ' + (frames.length + 1) + '.');
    const id = numberCell(cells[0], 'frame number'),
      time = numberCell(cells[1], 'sample time');
    const last = frames[frames.length - 1];
    if (!Number.isSafeInteger(id) || id < 0 || (last && id <= last.id))
      throw new Error('Frame numbers must be increasing non-negative integers.');
    if (Math.abs(time) * 10000 > Number.MAX_SAFE_INTEGER)
      throw new Error('Sample time exceeds display precision.');
    if (last && time <= last.time) throw new Error('Sample times must increase.');
    frames.push({ id, time, points: names.map((_, i) => point(cells, 2 + 3 * i, scale)) });
  }
  return { rate, names, frames };
}
