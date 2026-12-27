import { useEffect, useMemo, useState } from 'react';
import { ApiHttpError, apiFetchParsed } from '@/api/fetch';
import type { ProjectedGlyphSetPayload } from './VideoForceOverlay';

interface ForceReview {
  analysis: { filename: string; pose_data: { timestamp: number }[] } | null;
  /** Position in `pose_data`. Negative when no pose is close enough to the player time. */
  index: number;
  enabled: boolean;
  scale: number;
}

interface Batch {
  key: object;
  rows?: ProjectedGlyphSetPayload[];
  message?: string;
}

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const strings = (v: unknown) => Array.isArray(v) && v.every((s) => typeof s === 'string');
const record = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const vector = (v: unknown, n: number) => Array.isArray(v) && v.length === n && v.every(finite);
const points = (v: unknown) => Array.isArray(v) && v.every((p) => vector(p, 2));

function validGlyph(v: unknown, arrow: boolean) {
  if (!record(v) || !points(v.polyline_px) || !vector(v.rgba, 4)) return false;
  if (arrow && (!vector(v.start_px, 2) || !vector(v.end_px, 2))) return false;
  return (
    (points(v.head_poly_px) || (!arrow && v.head_poly_px === null)) &&
    [v.label, v.units, v.kind].every((s) => typeof s === 'string') &&
    typeof v.color_hex === 'string' &&
    /^#[\da-f]{6}$/i.test(v.color_hex) &&
    [v.magnitude, v.shaft_width_px, v.halo_width_px].every(finite)
  );
}

/** A late or mismatched result must never move an arrow to another pose. */
function validFrame(raw: unknown, time: number): raw is ProjectedGlyphSetPayload {
  if (!record(raw) || !finite(raw.time_s) || Math.abs(raw.time_s - time) > 1e-9) return false;
  const { legend, receipt, arrows, torque_arcs } = raw;
  return (
    vector(raw.image_size_px, 2) &&
    Array.isArray(arrows) &&
    arrows.every((a) => validGlyph(a, true)) &&
    Array.isArray(torque_arcs) &&
    torque_arcs.every((a) => validGlyph(a, false)) &&
    record(legend) &&
    (legend.engine === undefined || typeof legend.engine === 'string') &&
    [legend.torque_reference_nm, legend.force_reference_n].every((n) => n == null || finite(n)) &&
    [legend.kinds_present, legend.unavailable_labels, legend.source_labels].every(strings) &&
    record(receipt) &&
    strings(receipt.unavailable_labels) &&
    [receipt.drawn, receipt.skipped_behind_camera, receipt.skipped_out_of_frame].every(
      Number.isInteger,
    )
  );
}

function readBatch(raw: unknown, times: number[]): ProjectedGlyphSetPayload[] {
  if (!Array.isArray(raw) || raw.length !== times.length)
    throw new Error('Incomplete force preview.');
  return times.map((t, i) => {
    const frame: unknown = raw[i];
    if (!validFrame(frame, t)) throw new Error('Invalid force preview.');
    return frame;
  });
}

function explain(error: unknown) {
  if (error instanceof ApiHttpError) {
    if (error.status === 404) return 'No force source registered for this clip.';
    if (error.status === 409) return 'Camera calibration required for force overlays.';
  }
  return 'Force overlay unavailable. Toggle to retry.';
}

const empty = (message = '') => ({ glyphs: null, message });

/** Request one bounded preview per analysis and scale. Seeking is a local lookup. */
export function useTimedForces({ analysis, index, enabled, scale }: ForceReview) {
  const [batch, setBatch] = useState<Batch | null>(null);
  // A gap between poses hides the overlay but does not withdraw the request. Otherwise
  // playback over sparse poses would cancel every preview before it was sent.
  const [requested, setRequested] = useState(enabled);
  if (index >= 0 && requested !== enabled) setRequested(enabled);
  const request = useMemo(() => {
    if (!analysis?.filename || !analysis.pose_data.length) return null;
    const times = analysis.pose_data.map((p) => p.timestamp);
    const valid = times.every(
      (t, i) => Number.isFinite(t) && t >= 0 && (i === 0 || t > times[i - 1]),
    );
    const path =
      '/api/overlays/video/' +
      encodeURIComponent(analysis.filename) +
      '/timed-glyphs?scale=' +
      scale;
    return { times, path, valid };
  }, [analysis, scale]);

  // Retain a successful response across gaps. A failed batch can still be retried.
  const cached = batch?.key === request && !!batch?.rows;
  useEffect(() => {
    if (!requested || !request?.valid || cached) return;
    const controller = new AbortController();
    const { signal } = controller;
    // Coalesce pointer drags on the scale control without delaying frame changes.
    const timer = window.setTimeout(() => {
      apiFetchParsed(request.path, (raw) => readBatch(raw, request.times), {
        method: 'POST',
        body: JSON.stringify({ times_s: request.times }),
        signal,
      })
        .then((rows) => {
          if (!signal.aborted) setBatch({ key: request, rows });
        })
        .catch((error: unknown) => {
          if (!signal.aborted) setBatch({ key: request, message: explain(error) });
        });
    }, 120);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [requested, request, cached]);

  if (!requested || !request) return empty();
  if (!request.valid) return empty('Force overlays require increasing pose timestamps.');
  if (batch?.key !== request) return empty('Loading force preview…');
  if (batch.message) return empty(batch.message);
  const glyphs = batch.rows?.[index];
  if (!glyphs || glyphs.legend.unavailable_labels.includes('no_frame_at_time'))
    return empty('No force sample at this time.');
  if (!glyphs.arrows.length && !glyphs.torque_arcs.length)
    return empty('No forces visible at this time.');
  return { glyphs, message: '' };
}
