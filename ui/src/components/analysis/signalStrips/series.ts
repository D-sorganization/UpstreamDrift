/** All times passed by the display service are seconds, including event values. */
export interface Trial {
  times: number[];
  events?: Record<string, number>;
  channels: Record<
    string,
    { values: (number | null)[]; unit: string; definition: string; frame: string }
  >;
}
export interface DataPoint {
  ms: number;
  index: number;
  value: number;
}
interface Mark {
  name: string;
  index: number;
}
interface Clock {
  times: number[];
  marks: Mark[];
  maxStep: number;
}
type Limits = [number, number];
interface Instant {
  ms: number;
  value: number;
}
export interface Windowed {
  points: Instant[];
  start: number;
  end: number;
  first: number;
  last: number;
  count: number;
  maxStep: number;
}
export interface Lane {
  key: string;
  unit: string;
  definition: string;
  frame: string;
  limits: Limits | null;
  runs: DataPoint[][];
}

export function clock(trial: Trial): Clock {
  const { times } = trial;
  if (
    times.length < 2 ||
    !times.every((t, i) => Number.isFinite(t) && (!i || t > times[i - 1])) ||
    !Number.isFinite((times[times.length - 1] - times[0]) * 1000)
  ) {
    throw new Error('Select a recording with at least two increasing timestamps.');
  }
  const indices = new Map(times.map((t, i) => [t, i]));
  const marks = Object.entries(trial.events ?? {})
    .flatMap(([name, t]) => {
      const index = indices.get(t);
      return index === undefined || !name.trim() ? [] : [{ name, index }];
    })
    .sort((a, b) => a.index - b.index);
  const steps = times
    .slice(1)
    .map((t, i) => 1000 * (t - times[i]))
    .sort((a, b) => a - b);
  const half = Math.floor(steps.length / 2);
  const median = steps.length % 2 ? steps[half] : (steps[half - 1] + steps[half]) / 2;
  return { times, marks, maxStep: 3 * median };
}

/** Use the original sample index as the value of the time lookup table. */
export function narrow(data: Clock, anchor: number, radius: number): Windowed {
  const { times, maxStep } = data;
  if (!Number.isInteger(anchor) || anchor < 0 || anchor >= times.length || !(radius > 0))
    throw new RangeError('Invalid time origin or window.');
  const points: Instant[] = [];
  for (let value = 0; value < times.length; value++) {
    const ms = (times[value] - times[anchor]) * 1000;
    if (Math.abs(ms) <= radius + 1e-8) points.push({ ms, value });
  }
  if (points.length < 2) throw new RangeError('Fewer than two samples. Choose a wider interval.');
  const a = points[0],
    b = points[points.length - 1];
  return {
    points,
    first: a.value,
    last: b.value,
    start: a.ms,
    end: b.ms,
    count: times.length,
    maxStep,
  };
}

/** Keep the first, minimum, maximum and last observation in each time bucket. */
export function curve(points: DataPoint[], start: number, end: number, columns: number) {
  if (!(end > start) || !Number.isInteger(columns) || columns < 1)
    throw new RangeError('Invalid plot dimensions.');
  if (points.length <= columns * 4) return points;
  const kept: DataPoint[] = [];
  const bucket = (p: DataPoint) =>
    Math.min(columns - 1, Math.floor((columns * (p.ms - start)) / (end - start)));
  for (let i = 0; i < points.length; ) {
    const first = i,
      slot = bucket(points[i]);
    let low = i,
      high = i;
    while (i < points.length && bucket(points[i]) === slot) {
      if (points[i].value < points[low].value) low = i;
      if (points[i].value > points[high].value) high = i;
      i++;
    }
    for (const index of new Set([first, Math.min(low, high), Math.max(low, high), i - 1]))
      kept.push(points[index]);
  }
  return kept;
}

function lane(trial: Trial, key: string, w: Windowed): Lane {
  const c = trial.channels[key];
  if (!c || c.values.length !== w.count) throw new Error('Check the sample count for ' + key + '.');
  const runs: DataPoint[][] = [];
  let lo = Infinity,
    hi = -Infinity;
  let run: DataPoint[] = [];
  for (const { ms, value: index } of w.points) {
    const value = c.values[index];
    if (value === null || !Number.isFinite(value)) {
      run = [];
      continue;
    }
    lo = Math.min(lo, value);
    hi = Math.max(hi, value);
    if (run.length && ms - run[run.length - 1].ms > w.maxStep + 1e-8) run = [];
    if (!run.length) runs.push(run);
    run.push({ index, ms, value });
  }
  return {
    key,
    unit: c.unit,
    definition: c.definition,
    frame: c.frame,
    limits: runs.length ? [lo, hi] : null,
    runs,
  };
}

export function makeLanes(trial: Trial, keys: string[], w: Windowed, shared: boolean): Lane[] {
  const rows = keys.map((k) => lane(trial, k, w));
  const groups = new Map<string, Limits>();
  if (shared) {
    for (const { unit, limits } of rows) {
      if (!limits) continue;
      const range = groups.get(unit) ?? limits;
      groups.set(unit, [Math.min(limits[0], range[0]), Math.max(limits[1], range[1])]);
    }
  }
  for (const row of rows) {
    if (!row.limits) continue;
    const [low, high] = groups.get(row.unit) ?? row.limits;
    const pad = low === high ? Math.abs(low) * 0.05 || 1 : 0;
    row.limits = [low - pad, high + pad];
    if (!Number.isFinite(row.limits[1] - row.limits[0]))
      throw new RangeError('Values outside the display range for ' + row.key + '.');
  }
  return rows;
}

export function change(now: number | null, then: number | null) {
  if (now === null || then === null || !Number.isFinite(now - then)) return null;
  return now - then;
}
export const milliseconds = (n: number) => Number(n.toFixed(3)) + ' ms';
