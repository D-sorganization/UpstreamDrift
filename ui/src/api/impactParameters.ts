/**
 * Impact parameters client (GCV-17, #11723).
 *
 * GET /api/analysis/impact-parameters returns a launch-monitor card for a run.
 * A row with `value === null` is unavailable and carries a `reason`; the UI
 * must never render it as zero.
 */

import { apiFetch } from './fetch';
import type {
  ImpactParameterRow,
  ImpactParametersResponse,
} from './generated/types';

export type { ImpactParameterRow, ImpactParametersResponse };

export interface ImpactParametersQuery {
  runId?: string | null;
  /** Target heading as a horizontal "x,y" direction (default -Y). */
  targetDir?: string | null;
  handedness?: 'right' | 'left';
  units?: 'mph' | 'm/s';
}

export function buildImpactParametersPath(q: ImpactParametersQuery): string {
  const params = new URLSearchParams();
  if (q.runId) params.set('run_id', q.runId);
  if (q.targetDir) params.set('target_dir', q.targetDir);
  params.set('handedness', q.handedness ?? 'right');
  params.set('units', q.units ?? 'mph');
  return `/api/analysis/impact-parameters?${params.toString()}`;
}

/** Target direction "x,y" from a heading in degrees (CCW from the default -Y). */
export function targetDirFromHeading(headingDeg: number): string {
  const rad = (headingDeg * Math.PI) / 180;
  const x = Math.sin(rad);
  const y = -Math.cos(rad);
  return `${x.toFixed(6)},${y.toFixed(6)}`;
}

export function fetchImpactParameters(
  q: ImpactParametersQuery,
  signal?: AbortSignal,
): Promise<ImpactParametersResponse> {
  return apiFetch<ImpactParametersResponse>(buildImpactParametersPath(q), { signal });
}

export function formatImpactValue(row: ImpactParameterRow): string {
  if (row.value === null || row.value === undefined) return 'unavailable';
  const text = `${row.value.toFixed(1)} ${row.unit}`.trim();
  return row.note ? `${text} (${row.note})` : text;
}

function addContext(params: URLSearchParams, card: ImpactParametersResponse) {
  params.set('delivery', '1');
  const hand = card.frame?.handedness;
  if (hand === 'left' || hand === 'right') params.set('hand', hand);
  const vector = card.frame?.target_dir;
  if (
    Array.isArray(vector) &&
    vector.length === 3 &&
    vector.every(Number.isFinite) &&
    Math.abs(vector[2]) <= 1e-6 &&
    Math.abs(Math.hypot(vector[0], vector[1]) - 1) <= 1e-5
  ) {
    params.set('heading_deg', ((Math.atan2(vector[0], -vector[1]) * 180) / Math.PI).toFixed(3));
  }
  if (card.units === 'mph' || card.units === 'm/s') params.set('speed_unit', card.units);
  const event = card.impact_time_source;
  if (event === 'explicit' || event === 'last_pre_contact' || event === 'peak_clubhead_speed') {
    params.set('event', event);
  }
}

/** Show the source delivery alongside the optional simulation without changing its settings. */
export function impactExplorerHref(
  rows: ImpactParameterRow[],
  card?: ImpactParametersResponse,
): string {
  const params = new URLSearchParams();
  if (card) addContext(params, card);
  for (const row of rows) {
    if (row.value == null || !Number.isFinite(row.value)) continue;
    if (card) {
      const speed = row.key === 'clubhead_speed';
      if (!speed && !row.key.endsWith('_deg')) continue;
      if (row.unit !== (speed ? card.units : 'deg')) continue;
    }
    params.append(row.key, row.value.toFixed(3));
  }
  const query = params.toString();
  return query ? `/tools/impact-explorer?${query}` : '/tools/impact-explorer';
}
