import { compatible, type Clip } from '../traceSamples';

export const MAX_EVENTS = 10;

function sampleAt(clip: Clip, channel: string, anchor: string, event: string) {
  const index = clip.events.get(event)!;
  const zero = clip.times[clip.events.get(anchor)!];
  return {
    index,
    ms: (clip.times[index] - zero) * 1000,
    value: clip.channels.get(channel)!.values[index],
  };
}

/** Use the exact recorded event indices in both validated clips, independent of the plot cursor. */
export function eventSheet(a: Clip, b: Clip, anchor: string, channel: string, selected: string[]) {
  const shared = compatible(a, b);
  if (!shared.channels.includes(channel) || !shared.events.includes(anchor))
    throw new RangeError('Choose a compatible channel and event');
  if (!selected.length || selected.length > MAX_EVENTS ||
      new Set(selected).size !== selected.length || selected.some((key) => !shared.events.includes(key)))
    throw new RangeError('Select up to ten distinct shared events');

  const rows = [...selected]
    .sort((x, y) => a.events.get(x)! - a.events.get(y)!)
    .map((event) => {
      const left = sampleAt(a, channel, anchor, event);
      const right = sampleAt(b, channel, anchor, event);
      const delta = left.value === null || right.value === null ? NaN : right.value - left.value;
      return { event, a: left, b: right, difference: Number.isFinite(delta) ? delta : null };
    });
  const points = rows.flatMap(({ a, b }) => [a.value, b.value]).filter((n): n is number => n !== null);
  const { definition, label, frame, unit } = a.channels.get(channel)!;
  return {
    schema_version: 'swing-event-sheet/1',
    anchor, channel, definition, label, frame, unit, world: a.world, convention: a.convention,
    domain: points.length ? { min: Math.min(...points), max: Math.max(...points) } : null,
    rows,
  };
}

export type Sheet = ReturnType<typeof eventSheet>;

/** Place measured values on a shared range. Divide first only when the span overflows. */
export function fraction(value: number, { domain }: Sheet) {
  if (!domain || !Number.isFinite(value) || value < domain.min || value > domain.max)
    throw new RangeError('Expected a reading in the displayed range');
  const { min, max } = domain;
  if (min === max) return 0.5;
  if (Number.isFinite(max - min)) return (value - min) / (max - min);
  return (value / 2 - min / 2) / (max / 2 - min / 2);
}
