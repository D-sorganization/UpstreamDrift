import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchMotion, type Motion } from '@/api/gripRelative';
import { Button } from '@/components/ui/Button';
import { ClusterPlot } from './ClusterPlot';
import { angle, fit, offset, displayValue, peakIndex, reading } from './motion';

function useReference(recording: string) {
  const [data, setData] = useState<Motion>();
  const [frame, setFrame] = useState(0);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const pending = useRef<AbortController | null>(null);
  const compute = useCallback(
    async (reference: number | null, first = false) => {
      pending.current?.abort();
      const controller = new AbortController();
      pending.current = controller;
      setBusy(true);
      setError('');
      try {
        const next = await fetchMotion(recording, reference, controller.signal);
        if (controller.signal.aborted) return;
        setData(next);
        if (first) setFrame(peakIndex(next.samples, 'offset_m') ?? next.reference);
        else setFrame((index) => Math.min(next.samples.length - 1, index));
      } catch {
        if (!controller.signal.aborted)
          setError(
            first
              ? 'Comparison unavailable. Use a C3D with declared units and visible grip and head triangles, up to 16,384 frames.'
              : 'Could not change the reference. The previous comparison is still shown.',
          );
      } finally {
        if (!controller.signal.aborted) setBusy(false);
      }
    },
    [recording],
  );
  useEffect(() => {
    let active = true;
    queueMicrotask(() => {
      if (active) void compute(null, true);
    });
    return () => {
      active = false;
      pending.current?.abort();
    };
  }, [compute]);
  return { data, frame, setFrame, busy, error, compute };
}

export function GripSession({ recording }: { recording: string }) {
  const { data, frame, setFrame, busy, error, compute } = useReference(recording);
  if (!data) return error ? <p role="alert">{error}</p> : <p>Fitting both triangles…</p>;
  const { reference, samples } = data;
  const current = samples[frame];
  const observed = current.offset_m !== null;
  const offsetFrame = peakIndex(samples, 'offset_m') ?? reference;
  const angleFrame = peakIndex(samples, 'angle_rad') ?? reference;
  const chartProps = { rows: samples, reference, frame, onSelect: setFrame };
  return (
    <div className="space-y-3 tabular-nums text-sm">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-token-muted">
        <span>Reference · frame {reference + 1}</span>
        <span>Reference span · {reading(data.span_m * 1000, 'mm')}</span>
        <span>
          {samples.filter((row) => row.offset_m !== null).length} of {samples.length} pairs observed
        </span>
      </div>
      <div className="sticky top-0 z-10 rounded-lg bg-surface-raised p-3">
        <div role="status" className="flex flex-wrap gap-x-4 gap-y-1 justify-between">
          <span>
            Frame {frame + 1} · {current.time_s.toFixed(4)} s
          </span>
          <strong>
            {observed
              ? 'Head offset · ' + reading(displayValue(current, 'offset_m'), 'mm')
              : 'Head offset · unobserved'}
          </strong>
          <span>Turn · {reading(displayValue(current, 'angle_rad'), '°')}</span>
        </div>
        <input
          aria-label="Cluster frame"
          type="range"
          className="w-full touch-target"
          min={0}
          max={samples.length - 1}
          value={frame}
          aria-valuetext={'Frame ' + (frame + 1) + ' of ' + samples.length}
          onChange={(e) => setFrame(Number(e.target.value))}
        />
        <div className="text-xs flex flex-wrap gap-x-4 gap-y-1">
          <span>Along span · {reading(displayValue(current, 'axial_m'), 'mm')}</span>
          <span>Across span · {reading(displayValue(current, 'transverse_m'), 'mm')}</span>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <Button size="sm" variant="secondary" onClick={() => setFrame(offsetFrame)}>
          Largest offset
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setFrame(angleFrame)}>
          Largest turn
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setFrame(reference)}>
          Go to reference
        </Button>
        <Button
          size="sm"
          disabled={!observed || busy || frame === reference}
          disabledReason={
            !observed
              ? 'Both triangles must be visible.'
              : busy
                ? 'Updating comparison.'
                : 'Already the reference.'
          }
          onClick={() => void compute(frame)}
        >
          Use frame as reference
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={busy}
          disabledReason="Updating comparison."
          onClick={() => void compute(null)}
        >
          Reset reference
        </Button>
      </div>
      {error && <p role="alert">{error}</p>}
      {busy && <p>Updating reference…</p>}
      <p className="text-xs text-token-muted">
        Tap a plot to inspect a sample. Solid cursor · dashed reference · gaps where markers are
        unavailable.
      </p>
      <ClusterPlot {...chartProps} traces={offset} />
      <ClusterPlot {...chartProps} traces={angle} />
      <ClusterPlot {...chartProps} traces={fit} />
      <p className="text-xs text-token-muted">
        Head offset compares the measured head center with a rigid extension of the grip. Marker
        movement and fit errors can affect the result. Shaft flex, face angle and impact remain
        undetermined.
      </p>
      <details className="text-xs text-token-muted space-y-2">
        <summary className="cursor-pointer touch-target">How to read the comparison</summary>
        <p>
          The first complete pair of marker triangles is the default reference. Choose a different
          frame to refit both triangles. Each timestamp is measured from the start of the recording.
        </p>
        <p>
          Along span is positive toward the reference head. Across span is the unsigned sideways
          distance. Relative turn is the smallest angle between the two rotations from the reference
          pose.
        </p>
        <p>
          Each fit RMS is the root mean square distance from three measured markers to their fitted
          positions. A small value can coexist with a large head offset. Grip pose errors are
          amplified over the length of the club.
        </p>
      </details>
    </div>
  );
}
