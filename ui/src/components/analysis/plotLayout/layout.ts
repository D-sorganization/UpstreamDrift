/** Portable display choices for the channels returned by /biomechanics/display. */
import { isRecord } from '@/api/schemas';

type Limit = number | 'auto';
export interface Limits {
  min: string;
  max: string;
}
export interface Axis extends Limits {
  unit: string;
}
export interface Channel {
  values: (number | null)[];
  unit: string;
  definition: string;
  frame: string;
}
export interface Plot {
  channels: Record<string, Channel>;
  provenance?: { world_frame?: string; convention?: string };
}
export interface Layout extends Limits {
  selected: string[];
  colors: Record<string, string>;
  showEvents: boolean;
  axes: Axis[];
}
export const MAX_BYTES = 256 * 1024;
const FORMAT = 'upstreamdrift.plot-layout';
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
function limit(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    (value === '' || (decimal.test(value) && Number.isFinite(Number(value))))
  );
}

export function validLimits({ min, max }: Limits) {
  return limit(min) && limit(max) && (!min || !max || Number(min) < Number(max));
}

export function domain(layout: Layout, unit: string): [Limit, Limit] {
  const range = layout.axes.find((axis) => axis.unit === unit) ?? layout;
  if (!validLimits(range)) return ['auto', 'auto'];
  return [
    range.min === '' ? 'auto' : Number(range.min),
    range.max === '' ? 'auto' : Number(range.max),
  ];
}

export function rangeStats(values: (number | null)[], [min, max]: [Limit, Limit]) {
  let clipped = 0,
    missing = 0;
  for (const value of values) {
    if (value === null || !Number.isFinite(value)) missing++;
    else if ((min !== 'auto' && value < min) || (max !== 'auto' && value > max)) clipped++;
  }
  return { clipped, missing, total: values.length };
}

function field(value: unknown, kind: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new Error('Missing ' + kind + '.');
  return value;
}

function coordinates(plot: Plot) {
  return {
    world: field(plot.provenance?.world_frame, 'world frame'),
    convention: field(plot.provenance?.convention, 'coordinate convention'),
  };
}

function bounds(value: unknown): Limits {
  if (isRecord(value)) {
    const { min, max } = value;
    if (limit(min) && limit(max) && validLimits({ min, max })) return { min, max };
  }
  throw new Error(
    'Invalid axis range. Use finite numbers with the lower value first, or leave a bound blank.',
  );
}

function checkChannel(item: unknown, plot: Plot) {
  if (!isRecord(item)) throw new Error('Invalid channel in layout.');
  const key = field(item.key, 'channel name');
  const ch = Object.prototype.hasOwnProperty.call(plot.channels, key) ? plot.channels[key] : null;
  if (
    !ch ||
    item.unit !== field(ch.unit, 'unit') ||
    item.frame !== field(ch.frame, 'frame') ||
    item.definition !== field(ch.definition, 'definition')
  ) {
    throw new Error(
      'Check ' + key + ' against the current data. The channel, unit, frame or definition differs.',
    );
  }
  if (typeof item.color !== 'string' || !/^#[0-9a-f]{6}$/i.test(item.color))
    throw new Error('Invalid color for ' + key + '.');
  return { key, color: item.color, unit: ch.unit };
}

/** Verify all fields before exposing any settings to React. No input objects are retained. */
export function readLayout(raw: unknown, plot: Plot): Layout {
  if (
    !isRecord(raw) ||
    raw.format !== FORMAT ||
    raw.version !== 1 ||
    typeof raw.showEvents !== 'boolean' ||
    !Array.isArray(raw.channels) ||
    !raw.channels.length ||
    !Array.isArray(raw.axes)
  ) {
    throw new Error('Expected an UpstreamDrift plot layout with at least one channel.');
  }
  const { world, convention } = coordinates(plot);
  if (world !== raw.world || convention !== raw.convention)
    throw new Error('World frame or coordinate convention differs.');
  const channels = raw.channels.map((entry: unknown) => checkChannel(entry, plot));
  const selected = channels.map((x) => x.key);
  if (selected.length !== new Set(selected).size) throw new Error('Repeated channel in layout.');
  const units = new Set(channels.map((x) => x.unit));
  const axes = raw.axes.map((axis: unknown) => {
    const unit = field(isRecord(axis) ? axis.unit : null, 'axis unit');
    if (!units.delete(unit)) throw new Error('Unknown or repeated unit in layout.');
    return { unit, ...bounds(axis) };
  });
  return {
    ...bounds(raw),
    selected,
    colors: Object.fromEntries(channels.map((x) => [x.key, x.color])),
    axes,
    showEvents: raw.showEvents,
  };
}

/** Whitelist fields so data, source names, calibration IDs and hidden channels stay out. */
export function writeLayout(plot: Plot, layout: Layout) {
  const visible = new Set(layout.selected.map((key) => plot.channels[key]?.unit));
  const doc = {
    format: FORMAT,
    version: 1,
    ...coordinates(plot),
    ...bounds(layout),
    showEvents: layout.showEvents,
    channels: layout.selected.map((key) => {
      const { frame, definition, unit } = plot.channels[key];
      return { key, frame, definition, unit, color: layout.colors[key] };
    }),
    axes: layout.axes
      .filter((axis) => visible.has(axis.unit))
      .map(({ unit, min, max }) => ({ unit, min, max })),
  };
  readLayout(doc, plot);
  const json = JSON.stringify(doc, null, 2);
  if (new TextEncoder().encode(json).length > MAX_BYTES)
    throw new Error('Layout exceeds 256 KiB. Select fewer channels.');
  return json;
}

/**
 * Anchor both endpoints whenever one is explicit. Recharts rounds a mixed
 * numeric/auto domain outwards even when the caller requests clipping.
 */
export function chartDomain(layout: Layout, unit: string, plot: Plot): [Limit, Limit] {
  const [min, max] = domain(layout, unit);
  if ((min === 'auto') === (max === 'auto')) return [min, max];
  let lo = Infinity,
    hi = -Infinity;
  for (const key of layout.selected) {
    const series = plot.channels[key];
    if (series.unit !== unit) continue;
    for (const value of series.values) {
      if (value === null || !Number.isFinite(value)) continue;
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  }
  // Keep a nonzero viewing window even when the whole trace is missing or clipped.
  if (typeof min === 'number') {
    return [min, hi > min ? hi : min + (Math.abs(min) * 0.05 || 1)];
  }
  if (typeof max === 'number') {
    return [lo < max ? lo : max - (Math.abs(max) * 0.05 || 1), max];
  }
  return [min, max];
}

/** Shorten axis ticks only. Data, tooltip readings, exports and limits stay numeric. */
export function axisText(value: number) {
  if (!Number.isFinite(value)) return '';
  const rounded = Number(value.toPrecision(4));
  if (rounded !== 0 && (Math.abs(rounded) < 0.001 || Math.abs(rounded) >= 100000)) {
    return rounded.toExponential();
  }
  return String(rounded);
}
