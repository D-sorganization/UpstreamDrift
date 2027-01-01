/** Read the turn_block/v1 subset used by Matched Swings. See swing_comparison/turn.py. */
import { isRecord, fail } from '@/api/schemas';

export const labels = { upper_trunk: 'Upper trunk', shoulder_girdle: 'Shoulder girdle' };
export type TurnEvent = 'address' | 'top' | 'impact';
export type UpperLine = 'upper_trunk' | 'shoulder_girdle';

type TurnLine = {
  status: 'ok' | 'partial' | 'unavailable';
  points: [string, string] | null;
  reason: string | null;
  valid_fraction: number | null;
  filled_marker_frames: number | null;
  address_deg: number | null;
  top_deg: number | null;
  impact_deg: number | null;
  max_backswing_deg: number | null;
};

export type TurnSource = {
  source: string;
  pelvis: TurnLine;
  upper_trunk: TurnLine;
  shoulder_girdle: TurnLine;
  x_factor: TurnLine;
  x_factor_shoulder_girdle: TurnLine;
};

function label(value: unknown): string {
  return typeof value === 'string' && value.trim()
    ? value.trim()
    : fail('Expected turn source or landmark');
}

function finite(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value)
    ? value
    : fail('Expected a finite turn value');
}

function angle(value: unknown): number | null {
  return value === null ? null : finite(value);
}

function parseLine(raw: unknown): TurnLine {
  if (!isRecord(raw)) fail('Missing turn line');
  const { points, status } = raw;
  if (status !== 'ok' && status !== 'partial' && status !== 'unavailable') fail('Unknown turn status');
  const reason = raw.reason == null ? null : label(raw.reason);
  if (points != null && (!Array.isArray(points) || points.length !== 2)) fail('Invalid landmark pair');
  const fraction = raw.valid_fraction == null ? null : finite(raw.valid_fraction);
  const filled = raw.filled_marker_frames == null ? null : finite(raw.filled_marker_frames);
  if (fraction !== null && (fraction < 0 || fraction > 1)) fail('Invalid turn coverage');
  if (filled !== null && (!Number.isSafeInteger(filled) || filled < 0)) fail('Invalid fill count');
  const values = {
    address_deg: angle(raw.address_deg),
    top_deg: angle(raw.top_deg),
    impact_deg: angle(raw.impact_deg),
    max_backswing_deg: angle(raw.max_backswing_deg),
  };
  if (status === 'unavailable' && (!reason || Object.values(values).some((v) => v !== null)))
    fail('Inconsistent unavailable turn line');
  return {
    ...values,
    status,
    reason,
    points: points == null ? null : [label(points[0]), label(points[1])],
    valid_fraction: fraction,
    filled_marker_frames: filled,
  };
}

function parseSource(raw: unknown): TurnSource | null {
  if (raw == null) return null;
  if (!isRecord(raw)) fail('Malformed turn source');
  const data = {
    source: label(raw.source),
    pelvis: parseLine(raw.pelvis),
    upper_trunk: parseLine(raw.upper_trunk),
    shoulder_girdle: parseLine(raw.shoulder_girdle),
    x_factor: parseLine(raw.x_factor),
    x_factor_shoulder_girdle: parseLine(raw.x_factor_shoulder_girdle),
  };
  // Only same-instant entries share a pose. Independent maxima cannot be subtracted.
  for (const key of ['address_deg', 'top_deg', 'impact_deg'] as const) {
    const pelvis = data.pelvis[key];
    for (const [line, method] of [
      [data.upper_trunk, data.x_factor],
      [data.shoulder_girdle, data.x_factor_shoulder_girdle],
    ]) {
      const upper = line[key],
        split = method[key];
      if (
        split !== null &&
        (upper === null || pelvis === null || Math.abs(upper - pelvis - split) > 1e-8)
      ) {
        fail('Inconsistent event separation');
      }
    }
  }
  return data;
}

/** Refuse unavailable or ill-formed blocks before displaying any numbers. */
export function parseTurnBlock(raw: unknown) {
  if (!isRecord(raw) || raw.schema !== 'turn_block/v1' || 'unavailable_reason' in raw)
    fail('Expected available turn_block/v1');
  const events = raw.event_times_s;
  if (!isRecord(events) || Object.keys(events).length !== 3) fail('Missing turn event times');
  const address = finite(events.address);
  const top = finite(events.top);
  const impact = finite(events.impact);
  if (address > top || top > impact) fail('Incorrect turn event order');
  const markers = parseSource(raw.markers);
  const model = parseSource(raw.model);
  if (!markers && !model) fail('No turn sources');
  return { event_times_s: { address, top, impact }, markers, model };
}
