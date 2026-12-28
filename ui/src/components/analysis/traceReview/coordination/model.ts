import { align, compatible, type Clip, type Point } from '../traceSamples';

export interface Pair extends Point {
  index: number;
  other: number | null;
}
interface Dot {
  x: number;
  y: number;
  index: number;
  ms: number;
}
type Axis = { low: number; high: number };
const CLOCK_EPSILON = 1e-8;

export const time = (n: number) => `${Number(n.toFixed(2))} ms`;

/** Held above the time plot, which starts over when the event, channel or window changes. */
export const PAIRING = { open: false, second: '', direction: true, equal: true, step: 20 };
export type Pairing = typeof PAIRING;

/** Pair scalar readings by row within each clip, never by nearest time across axes. */
export function pairRows(
  a: Clip,
  b: Clip,
  event: string,
  x: string,
  y: string,
  span: number,
): Pair[][] {
  if (!(span > 0) || y === x || !compatible(a, b).channels.includes(y))
    throw new RangeError('Select two compatible channels and a positive window');
  return align(a, b, event, x).map((line, i) => {
    const other = (i ? b : a).channels.get(y)!.values;
    const rows: Pair[] = [];
    line.forEach(({ ms, value }, index) => {
      if (Math.abs(ms) <= span + CLOCK_EPSILON)
        rows.push({ ms, index, value, other: other[index] });
    });
    return rows;
  });
}

function extend(axis: Axis, value: number) {
  axis.low = Math.min(value, axis.low);
  axis.high = Math.max(value, axis.high);
}

export function position(axis: Axis, value: number) {
  return axis.high === axis.low ? 50 : 6 + 88 * ((value - axis.low) / (axis.high - axis.low));
}

/** Preserve gaps and individual samples. The coordinate system is a square from 0 to 100. */
export function buildChart(rows: Pair[][], maxStep: number, equal: boolean) {
  if (!Number.isFinite(maxStep) || maxStep <= 0) throw new RangeError('Invalid time step');
  const x = { low: Infinity, high: -Infinity };
  const y = equal ? x : { ...x };
  for (const line of rows)
    for (const { value, other } of line) {
      if (value === null || other === null) continue;
      extend(x, value);
      extend(y, other);
    }
  if (![x.high - x.low, y.high - y.low].every(Number.isFinite)) return null;
  const lines = rows.map((line) => {
    let last = -Infinity;
    let path = '';
    const samples: Dot[] = [];
    const arrows: { x: number; y: number; angle: number }[] = [];
    let travel = 0;
    for (const { value, other, ms, index } of line) {
      if (value === null || other === null) {
        last = -Infinity;
        continue;
      }
      const dot = { x: position(x, value), y: 100 - position(y, other), index, ms };
      const start = ms - last > maxStep + CLOCK_EPSILON;
      path += `${start ? 'M' : 'L'}${dot.x.toFixed(4)} ${dot.y.toFixed(4)}${start ? 'l0 0' : ''}`;
      // Space a few direction cues by distance on the page, not by sample count.
      if (start) travel = 0;
      else {
        const previous = samples[samples.length - 1];
        const dx = dot.x - previous.x;
        const dy = dot.y - previous.y;
        travel += Math.hypot(dx, dy);
        if (travel >= 22 && arrows.length < 6) {
          arrows.push({
            x: dot.x - dx / 2,
            y: dot.y - dy / 2,
            angle: (Math.atan2(dy, dx) * 180) / Math.PI,
          });
          travel = -16;
        }
      }
      samples.push(dot);
      last = ms;
    }
    return { samples, arrows, path, event: samples.find((dot) => dot.ms === 0) };
  });
  return { x, y, lines };
}

export type Chart = NonNullable<ReturnType<typeof buildChart>>;

/** Select a real sample only near the pointer. Resolve overlapping poses by proximity in time. */
export function nearest(view: Chart, x: number, y: number, cursor: number) {
  let best: Dot | null = null;
  let distance = 36;
  for (const line of view.lines)
    for (const dot of line.samples) {
      const d = (dot.x - x) ** 2 + (dot.y - y) ** 2;
      if (
        d < distance ||
        (d === distance && (!best || Math.abs(dot.ms - cursor) < Math.abs(best.ms - cursor)))
      ) {
        best = dot;
        distance = d;
      }
    }
  return best;
}
