import type { ClusterSample } from '@/api/gripRelative';

export type Metric = Exclude<keyof ClusterSample, 'time_s'>;
export function displayValue(row: ClusterSample, key: Metric) {
  const value = row[key];
  return value === null ? null : value * (key === 'angle_rad' ? 180 / Math.PI : 1000);
}

export function peakIndex(rows: ClusterSample[], key: Metric): number | null {
  let frame: number | null = null;
  let value = -Infinity;
  rows.forEach((row, i) => {
    const current = row[key];
    if (current !== null && current > value) {
      value = current;
      frame = i;
    }
  });
  return frame;
}

export function nearest(rows: ClusterSample[], time: number) {
  let lo = 0,
    hi = rows.length - 1;
  while (hi - lo > 1) {
    const middle = (lo + hi) >> 1;
    if (rows[middle].time_s < time) lo = middle;
    else hi = middle;
  }
  return Math.abs(rows[lo].time_s - time) <= Math.abs(rows[hi].time_s - time) ? lo : hi;
}

export function xPosition(rows: ClusterSample[], i: number) {
  if (rows.length === 1) return 500;
  const start = rows[0].time_s;
  return 1000 * ((rows[i].time_s - start) / (rows[rows.length - 1].time_s - start));
}

export function tracePath(rows: ClusterSample[], metric: Metric, ceiling: number) {
  let connected = false;
  const commands: string[] = [];
  rows.forEach((row, i) => {
    const value = displayValue(row, metric);
    if (value === null) {
      connected = false;
      return;
    }
    const y = 96 - 92 * (value / ceiling);
    commands.push(
      (connected ? 'L' : 'M') +
        xPosition(rows, i).toFixed(3) +
        ' ' +
        y.toFixed(3) +
        (connected ? '' : 'l0 0'),
    );
    connected = true;
  });
  return commands.join('');
}

export function reading(value: number | null, unit: string) {
  if (value === null) return '—';
  const digits = Math.abs(value) < 1 ? 3 : 2;
  if (Math.abs(value) < 1e-9) return '0 ' + unit;
  if (Math.abs(value) < 0.001) return value.toExponential(1) + ' ' + unit;
  return Number(value.toFixed(digits)) + ' ' + unit;
}

export interface Trace {
  metric: Metric;
  color: string;
  title: string;
}
export const offset: Trace[] = [
  { metric: 'offset_m', color: 'stroke-cyan-400', title: 'Head offset' },
];
export const angle: Trace[] = [
  { metric: 'angle_rad', color: 'stroke-amber-400', title: 'Relative turn' },
];
export const fit: Trace[] = [
  { metric: 'grip_rms_m', color: 'stroke-cyan-400', title: 'Grip RMS' },
  { metric: 'head_rms_m', color: 'stroke-amber-400', title: 'Head RMS' },
];
