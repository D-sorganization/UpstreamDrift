import type { CsvValue } from '@/pages/LaunchMonitorAnalytics';
export type Row = Record<string, CsvValue>;
export type Group = { field: string; value: CsvValue };
export type Target = [number, number, number, number];
type Range = [number, number];
type Pair = { row: number; x: number; y: number; hit: boolean | null };
type Dot = { row: number; x: number; y: number; off: boolean };
const valid = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

function checked(target: Target) {
  const [a, b, c, d] = target;
  if (!target.every(valid) || !(a < b && c < d))
    throw new Error('Enter four finite bounds with each lower limit below its upper limit.');
  return target;
}

export function bounds(values: string[]): Target | null {
  if (values.every((v) => !v.trim())) return null;
  if (values.length !== 4 || values.some((v) => !v.trim()))
    throw new Error('Complete all four limits or clear them.');
  return checked(values.map(Number) as Target);
}

/** Original row numbers refer to the active analysis table, before group selection. */
export function inspect(
  records: Row[],
  [xKey, yKey]: readonly [string, string],
  group: Group | null,
  target: Target | null,
) {
  if (!xKey || !yKey || xKey === yKey) throw new Error('Choose two different columns.');
  if (target) checked(target);
  const points: Pair[] = [];
  const skipped: { row: number; reason: string }[] = [];
  const vendors = new Set<CsvValue>();
  records.forEach((record, i) => {
    if (group && (record[group.field] ?? null) !== group.value) return;
    const x = record[xKey],
      y = record[yKey],
      row = i + 1;
    if ('observation_kind' in record && record.observation_kind !== 'shot') {
      skipped.push({ row, reason: 'not a shot' });
    } else if (!valid(x) || !valid(y)) {
      skipped.push({
        row,
        reason: 'missing ' + [!valid(x) && 'X', !valid(y) && 'Y'].filter(Boolean).join(' and '),
      });
    } else {
      vendors.add(record.monitor_vendor ?? null);
      const hit = target && x >= target[0] && x <= target[1] && y >= target[2] && y <= target[3];
      points.push({ row, x, y, hit });
    }
  });
  if (vendors.size > 1) throw new Error('Select one monitor_vendor before comparing these rows.');
  return {
    points,
    skipped,
    total: points.length + skipped.length,
    hits: target && points.length ? points.filter((p) => p.hit).length : null,
  };
}

/** Linear sample quantiles. Do not trim small samples or collapse tied axes. */
export function extent(values: number[], central: boolean): Range {
  if (!values.length || !values.every(valid)) throw new Error('A plot needs finite observations.');
  const sorted = [...values].sort((a, b) => a - b);
  const last = sorted.length - 1;
  function at(fraction: number) {
    const index = last * fraction;
    const a = sorted[Math.floor(index)],
      b = sorted[Math.ceil(index)];
    return a + (b - a) * (index % 1);
  }
  const trim = central && values.length >= 20;
  const lo = trim ? at(0.05) : sorted[0],
    hi = trim ? at(0.95) : sorted[last];
  const pad = Math.max(Math.abs(lo) * 0.05, 1);
  const limits: Range = lo === hi ? [lo - pad, hi + pad] : [lo, hi];
  if (!Number.isFinite(limits[1] - limits[0])) throw new Error('Values exceed the plotting range.');
  return limits;
}

export function fraction(value: number, [lo, hi]: Range) {
  return Math.max(0, Math.min(1, (value - lo) / (hi - lo)));
}

export function plot(points: Pair[], central: boolean) {
  const x = extent(
    points.map((p) => p.x),
    central,
  );
  const y = extent(
    points.map((p) => p.y),
    central,
  );
  const dots = points.map((p) => ({
    row: p.row,
    x: fraction(p.x, x),
    y: fraction(p.y, y),
    off: p.x < x[0] || p.x > x[1] || p.y < y[0] || p.y > y[1],
  }));
  return { x, y, dots, outside: dots.filter((p) => p.off).length };
}

/** Deterministic order for coincident observations. */
export function nearest(dots: Dot[], x: number, y: number, aspect = 1) {
  let distance = Infinity,
    chosen: Dot | undefined;
  for (const dot of dots) {
    const d = ((dot.x - x) * aspect) ** 2 + (dot.y - y) ** 2;
    if (d < distance) {
      distance = d;
      chosen = dot;
    }
  }
  return chosen;
}
