/** Signed hand-on-club loads. Only the equivalent couple has a local counterpart. */
import {
  availableRange,
  pathSegments,
  type GripTraceName,
  type GripWrenchResponse,
} from '@/api/gripWrench';
import { sample } from '../traceReview/traceSamples';

export const quantities = {
  couple_nm: 'Equivalent Couple',
  net_force_n: 'Net Force',
  left_force_n: 'Left Hand Force',
  right_force_n: 'Right Hand Force',
  contact_force_moment_nm: 'Contact Force Moment',
  applied_free_torque_nm: 'Applied Free Torque',
  mof_left_nm: 'Left Moment of Force',
  mof_right_nm: 'Right Moment of Force',
} satisfies Record<Exclude<GripTraceName, 'couple_local_nm'>, string>;

/** Plot on actual time. Slider steps are sample indices, including gaps. */
export function componentClock(data: GripWrenchResponse) {
  const t = data.time_s;
  if (!t?.length || !t.every((s, i) => Number.isFinite(s) && (!i || s > t[i - 1]))) return null;
  const first = t[0];
  const last = t[t.length - 1];
  const span = last - first;
  if (!Number.isFinite(span * 1000)) return null;
  const fraction = (s: number) => (span ? (s - first) / span : 0.5);
  const ticks = t.map((s, value) => ({ ms: (s - first) * 1000, value }));
  const nearest = (position: number) => {
    const f = Math.max(0, Math.min(1, position));
    return sample(ticks, f * (span * 1000))?.value ?? 0;
  };
  const event = data.events?.impact;
  const impact = typeof event === 'number' && event >= first && event <= last ? event : null;
  const impactFraction = impact === null ? null : fraction(impact);
  return {
    t,
    fraction,
    nearest,
    impact,
    impactFraction,
    startIndex: impactFraction === null ? 0 : nearest(impactFraction),
  };
}

export type ComponentClock = NonNullable<ReturnType<typeof componentClock>>;

export function componentPlot(data: GripWrenchResponse, clock: ComponentClock, key: GripTraceName) {
  const vector = data.traces?.[key];
  const unit = key.endsWith('_n') ? 'N' : 'N*m';
  const declared = data.units?.[key];
  if (!vector || (declared !== undefined && declared !== unit)) return null;
  const { t } = clock;
  const axes = ['x', 'y', 'z'] as const;
  const series = axes.map((axis) => vector[axis]);
  if (
    !series.every(
      (v) =>
        Array.isArray(v) &&
        v.length === t.length &&
        v.every((n) => n === null || Number.isFinite(n)),
    )
  )
    return null;
  const range = availableRange(series);
  if (!range) return null;
  const limit = Math.max(Math.abs(range[0]), Math.abs(range[1])) || 1;
  if (!Number.isFinite(limit * 2)) return null;
  const rows = axes.map((axis, i) => {
    const values = series[i];
    const parts = pathSegments(
      t,
      values,
      t.length === 1 ? 150 : 0,
      300,
      0,
      60,
      [t[0], t[t.length - 1]],
      [-limit, limit],
    );
    // A single move has no ink. A zero-length line with round caps shows the observation.
    const path = parts.map((part) => (part.includes('L') ? part : part + 'l0 0')).join('');
    return { axis: axis.toUpperCase(), values, path };
  });
  return { rows, limit, unit: unit === 'N' ? 'N' : 'N·m' };
}
