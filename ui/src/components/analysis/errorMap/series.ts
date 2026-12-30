import type { Distance, MarkerErrorData } from '@/api/markerErrorMap';

function peakFrame(series: Distance[]): number | null {
  let peak: number | null = null;
  let maximum = -1;
  series.forEach((value, i) => {
    if (value !== null && value > maximum) {
      maximum = value;
      peak = i;
    }
  });
  return peak;
}

export function inspectMap(data: MarkerErrorData) {
  const rows = data.marker_names.map((name, index) => {
    const values = data.distances_m.map((frame) => frame[index]);
    const peak = peakFrame(values);
    return { index, name, values, peak, observed: values.filter((v) => v !== null).length };
  });
  let peak: { marker: number; frame: number; value: number } | null = null;
  for (const row of rows) {
    if (row.peak === null) continue;
    const value = row.values[row.peak];
    if (
      value !== null &&
      (!peak || value > peak.value || (value === peak.value && row.peak < peak.frame))
    ) {
      peak = { marker: row.index, frame: row.peak, value };
    }
  }
  return {
    rows,
    peak,
    rmsPeak: peakFrame(data.frame_rms_m),
    observed: rows.reduce((sum, row) => sum + row.observed, 0),
  };
}
export type MarkerRow = ReturnType<typeof inspectMap>['rows'][number];

export function timeFraction(clock: number[], t: number) {
  return clock.length === 1
    ? 0.5
    : Math.max(0, Math.min(1, (t - clock[0]) / (clock[clock.length - 1] - clock[0])));
}

export function frameNear(clock: number[], t: number) {
  let lo = 0,
    hi = clock.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (clock[mid] < t) lo = mid;
    else hi = mid;
  }
  return Math.abs(clock[lo] - t) <= Math.abs(clock[hi] - t) ? lo : hi;
}

interface Bin {
  count: number;
  observed: number;
  maximum: Distance;
  peak: number | null;
  rms: Distance;
}

/** Equal time intervals. A partial cell summarizes only its measured samples. */
export function binSeries(clock: number[], values: Distance[], size: number): Bin[] {
  if (!Number.isInteger(size) || size < 1 || size > 256 || clock.length !== values.length)
    throw new RangeError('Invalid map dimensions');
  const cells = Array.from(
    { length: size },
    (): Bin => ({ count: 0, observed: 0, maximum: null, peak: null, rms: null }),
  );
  const lengths = new Float64Array(size);
  clock.forEach((t, i) => {
    const bin = Math.min(size - 1, Math.floor(timeFraction(clock, t) * size));
    const cell = cells[bin];
    cell.count++;
    const value = values[i];
    if (value === null) return;
    cell.observed++;
    lengths[bin] = Math.hypot(lengths[bin], value);
    if (cell.maximum === null || value > cell.maximum) {
      cell.maximum = value;
      cell.peak = i;
    }
  });
  cells.forEach((cell, i) => {
    if (cell.observed) cell.rms = lengths[i] / Math.sqrt(cell.observed);
  });
  return cells;
}

export function level(value: Distance, ceiling: number) {
  if (value === null) return null;
  if (value === 0) return 0;
  return Math.max(1, Math.min(7, Math.ceil((value / ceiling) * 7)));
}

export function formatDistance(value: Distance) {
  if (value === null) return '—';
  if (value === 0) return '0 mm';
  if (value < 0.00001) return '<0.01 mm';
  return Number((value * 1000).toFixed(2)) + ' mm';
}
