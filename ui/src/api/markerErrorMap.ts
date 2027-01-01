/** Derived, observed-only distances in SI units. Never request raw marker coordinates. */
import { getApiBase } from './backend';
import { launcherFetch } from './launcherFetch';
import { fail, isRecord } from './schemas';

export type Distance = number | null;
export interface MarkerErrorData {
  layout: 'legacy' | 'candidate';
  time_s: number[];
  marker_names: string[];
  distances_m: Distance[][];
  frame_rms_m: Distance[];
}

function distance(value: unknown): value is Distance {
  return (
    value === null || (typeof value === 'number' && value >= 0 && Number.isFinite(value * 1000))
  );
}

export function parseErrorMap(raw: unknown, runId: string): MarkerErrorData {
  if (!isRecord(raw) || raw.id !== runId || raw.schema_version !== 'marker-error-map/1')
    fail('Unexpected marker evidence');
  const { layout, time_s, marker_names, distances_m, frame_rms_m } = raw;
  if (layout !== 'legacy' && layout !== 'candidate') fail('Unknown marker layout');
  if (
    !Array.isArray(time_s) ||
    !time_s.length ||
    time_s.length > 16384 ||
    !time_s.every((t, i) => Number.isFinite(t) && (i === 0 || t > time_s[i - 1])) ||
    !Number.isFinite(time_s[time_s.length - 1] - time_s[0])
  )
    fail('Invalid recording clock');
  if (
    !Array.isArray(marker_names) ||
    !marker_names.length ||
    marker_names.length > 128 ||
    !marker_names.every(
      (n) => typeof n === 'string' && n.trim() && n === n.trim() && n.length <= 128,
    ) ||
    new Set(marker_names).size !== marker_names.length
  )
    fail('Invalid marker labels');
  if (
    !Array.isArray(frame_rms_m) ||
    !Array.isArray(distances_m) ||
    frame_rms_m.length !== time_s.length ||
    distances_m.length !== time_s.length ||
    time_s.length * marker_names.length > 300000 ||
    !frame_rms_m.every(distance)
  )
    fail('Invalid frame support');
  for (const [index, row] of distances_m.entries()) {
    if (
      !Array.isArray(row) ||
      row.length !== marker_names.length ||
      !row.every(distance) ||
      row.every((value) => value === null) !== (frame_rms_m[index] === null)
    )
      fail('Invalid distance row');
  }
  return { layout, time_s, marker_names, distances_m, frame_rms_m };
}

export async function fetchErrorMap(runId: string, signal: AbortSignal): Promise<MarkerErrorData> {
  const url = getApiBase() + '/api/v1/matched-swings/' + encodeURIComponent(runId) + '/error-map';
  const response = await launcherFetch(url, { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Marker evidence unavailable');
  return parseErrorMap(await response.json(), runId);
}
