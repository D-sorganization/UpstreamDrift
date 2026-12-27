/** Discrete event reassignment. No fitted shift, resampling or extrapolation. */
import { insertionIndex, sample, type Point } from './traceSamples';

interface AlignedClock {
  line: Point[];
  zero: number;
  gapMs: number;
}
export interface Reading {
  shift: number;
  anchorIndex: number | null;
  anchorMs: number | null;
  index: number | null;
  actualMs: number | null;
  value: number | null;
  reason: string | null;
}

export function prepare(line: Point[]): AlignedClock {
  if (
    line.length < 2 ||
    !line.every(
      ({ ms, value }, i) =>
        Number.isFinite(ms) &&
        (value === null || Number.isFinite(value)) &&
        (!i || ms > line[i - 1].ms),
    )
  )
    throw new RangeError('Expected increasing timestamps and finite scalar values or gaps.');
  const zero = line.findIndex((p) => p.ms === 0);
  if (zero < 0) throw new RangeError('Missing event sample.');
  const intervals = line
    .slice(1)
    .map((p, i) => p.ms - line[i].ms)
    .sort((a, b) => a - b);
  const half = Math.floor(intervals.length / 2);
  const median =
    intervals.length % 2 ? intervals[half] : (intervals[half - 1] + intervals[half]) / 2;
  return { line, zero, gapMs: 3 * median };
}

// Admit numerical roundoff at a timestamp, without rounding a sample interval.
const tolerance = 1e-8;
function seek({ line, zero, gapMs }: AlignedClock, cursor: number, shift: number): Reading {
  const blank: Reading = {
    shift,
    anchorIndex: null,
    anchorMs: null,
    index: null,
    actualMs: null,
    value: null,
    reason: 'No anchor',
  };
  const anchorIndex = zero + shift;
  if (!line[anchorIndex]) return blank;
  const anchorMs = line[anchorIndex].ms;
  const target = cursor + anchorMs;
  const base = { ...blank, anchorIndex, anchorMs };
  if (target < line[0].ms - tolerance || target > line[line.length - 1].ms + tolerance)
    return { ...base, reason: 'Outside recording' };
  const right = Math.min(insertionIndex(line, target), line.length - 1);
  const left = Math.max(0, right - 1);
  const before = target - line[left].ms;
  const after = line[right].ms - target;
  if (before > tolerance && after > tolerance && before + after > gapMs + tolerance)
    return { ...base, reason: 'Clock gap' };
  // Use the cursor's own reader, so the original pair always repeats the headline.
  const nearest = sample(line, Math.min(Math.max(target, line[0].ms), line[line.length - 1].ms));
  const index = nearest === line[left] ? left : right;
  const { ms, value } = line[index];
  return {
    ...base,
    index,
    actualMs: ms - anchorMs,
    value,
    reason: value === null ? 'Missing value' : null,
  };
}

function direction(low: number | null, high: number | null) {
  if (low === null || high === null) return 'No paired observations';
  if (low > 0) return 'All positive';
  if (high < 0) return 'All negative';
  if (low < 0 && high > 0) return 'Both signs';
  if (high > 0) return 'Zero or positive';
  if (low < 0) return 'Zero or negative';
  return 'All zero';
}

/** Rows are offsets on A. Columns are offsets on B. Values use B minus A. */
export function scenarios(clocks: readonly [AlignedClock, AlignedClock], cursor: number, radius: number) {
  if (!Number.isFinite(cursor) || !Number.isInteger(radius) || radius < 1 || radius > 3)
    throw new RangeError('Use a finite cursor and one to three samples per side.');
  const shifts = Array.from({ length: 2 * radius + 1 }, (_, k) => k - radius);
  const [rows, cols] = clocks.map((c) => shifts.map((n) => seek(c, cursor, n)));
  const values: number[] = [];
  const cells = rows.map((a) =>
    cols.map((b) => {
      const v = a.value === null || b.value === null ? null : b.value - a.value;
      const delta = Number.isFinite(v) ? v : null;
      if (delta !== null) values.push(delta);
      return { a, b, delta };
    }),
  );
  const min = values.length ? Math.min(...values) : null;
  const max = values.length ? Math.max(...values) : null;
  return {
    shifts,
    cells,
    count: values.length,
    nominal: cells[radius][radius].delta,
    min,
    max,
    direction: direction(min, max),
  };
}
