import type { GripRelativeRequest } from './generated/types';
import { apiFetch } from './fetch';
import { fail, isRecord } from './schemas';

export interface ClusterSample {
  time_s: number;
  offset_m: number | null;
  axial_m: number | null;
  transverse_m: number | null;
  angle_rad: number | null;
  head_rms_m: number | null;
  grip_rms_m: number | null;
}
export interface Motion {
  reference: number;
  span_m: number;
  samples: ClusterSample[];
}

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value * 1000);
}
function sample(raw: unknown): raw is ClusterSample {
  if (!isRecord(raw) || !finite(raw.time_s)) return false;
  const { offset_m, axial_m, transverse_m, angle_rad, head_rms_m, grip_rms_m } = raw;
  if (![head_rms_m, grip_rms_m].every((value) => value === null || (finite(value) && value >= 0)))
    return false;
  if (head_rms_m === null || grip_rms_m === null) {
    return [offset_m, axial_m, transverse_m, angle_rad].every((value) => value === null);
  }
  return (
    finite(offset_m) &&
    offset_m >= 0 &&
    finite(axial_m) &&
    finite(transverse_m) &&
    transverse_m >= 0 &&
    finite(angle_rad) &&
    angle_rad >= 0 &&
    angle_rad <= Math.PI &&
    Math.abs(Math.hypot(axial_m, transverse_m) - offset_m) <= 1e-9 * Math.max(1, offset_m)
  );
}

export function parseMotion(value: unknown, requested: number | null): Motion {
  if (!isRecord(value) || value.schema_version !== 'grip-relative/1') fail('Unknown comparison');
  const { reference, span_m, samples } = value;
  if (
    !finite(span_m) ||
    span_m <= 0 ||
    typeof reference !== 'number' ||
    !Number.isInteger(reference) ||
    (requested !== null && reference !== requested) ||
    !Array.isArray(samples) ||
    samples.length > 16384 ||
    reference < 0 ||
    reference >= samples.length
  )
    fail('Invalid comparison metadata');
  if (
    !samples.every(sample) ||
    samples.some((row, i) => i > 0 && row.time_s <= samples[i - 1].time_s) ||
    samples[reference].offset_m === null
  )
    fail('Invalid optical evidence');
  return { reference, span_m, samples };
}
export async function fetchMotion(
  recording: string,
  reference: number | null,
  signal: AbortSignal,
) {
  const data = await apiFetch<unknown>('/api/tools/motion-capture/grip-relative', {
    method: 'POST',
    signal,
    body: JSON.stringify({ recording_name: recording, reference } satisfies GripRelativeRequest),
  });
  return parseMotion(data, reference);
}

/** The C3D cluster convention requires all three named sites at each end. */
export function hasClubTriangles(names: string[]): boolean {
  return [2, 3].every((group) =>
    [1, 2, 3].every((site) => names.includes('Marker_' + group + ':' + group + ':' + site)),
  );
}
