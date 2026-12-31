import { useMemo } from 'react';
import { graph, selectTime } from '@/components/analysis/traceReview/tracePlot';
import { stepTime, type Point } from '@/components/analysis/traceReview/traceSamples';
import { Button } from '@/components/ui/Button';
import { observe, signed, type Signal } from './map';

const fmt = (n: number) => String(Number(n.toPrecision(5)));
const seconds = (ms: number) => (ms / 1000).toFixed(4) + ' s';
type Props = { trace: Signal; time: number; seek: (s: number) => void };

function Chart({ trace, time, seek, current }: Props & { current: Point | null }) {
  const view = useMemo(() => graph([trace.path], Infinity), [trace]);
  if (!view) return <p>Choose a wider interval with measured values to draw the chart.</p>;
  const { low, high, first, last, paths, x } = view;
  const ms = time * 1000;
  const active = ms >= first && ms <= last;
  const cursor = Math.max(first, Math.min(last, ms));
  const scrub = (e: React.PointerEvent<SVGSVGElement>) => seek(selectTime(e, first, last) / 1000);
  return (
    <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 text-xs tabular-nums">
      <div className="flex flex-col justify-between py-1 text-right text-token-muted">
        {low === high ? (
          <span className="my-auto">{fmt(low)}</span>
        ) : (
          <>
            <span>{fmt(high)}</span>
            <span>{fmt(low + (high - low) / 2)}</span>
            <span>{fmt(low)}</span>
          </>
        )}
      </div>
      <div className="relative min-w-0">
        <svg
          role="img"
          aria-label={trace.channel.label + ' vs video time in seconds'}
          className="h-28 w-full cursor-crosshair touch-pan-y sm:h-36"
          viewBox="0 0 1000 220"
          preserveAspectRatio="none"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            scrub(e);
          }}
          onPointerMove={(e) => {
            if (e.currentTarget.hasPointerCapture(e.pointerId)) scrub(e);
          }}
        >
          {[14, 110, 206].map((y) => (
            <line
              key={y}
              y1={y}
              y2={y}
              x2={1000}
              stroke="currentColor"
              opacity=".2"
              vectorEffect="non-scaling-stroke"
            />
          ))}
          <path
            d={paths[0]}
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
          {active && (
            <line
              x1={x(ms)}
              x2={x(ms)}
              y2={220}
              stroke="currentColor"
              className="text-primary"
              strokeWidth="3"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        {current?.value != null && (
          <span
            role="img"
            aria-label="Measured sample"
            className="pointer-events-none absolute size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-current bg-primary"
            style={{ left: x(current.ms) / 10 + '%', top: view.y(current.value) / 2.2 + '%' }}
          />
        )}
      </div>
      <div className="col-start-2">
        <div className="flex justify-between">
          <span>{seconds(first)}</span>
          <span>{seconds(last)}</span>
        </div>
        <input
          type="range"
          aria-label="Signal position"
          aria-valuetext={seconds(cursor)}
          className="h-8 w-full"
          min={first}
          max={last}
          step="any"
          value={cursor}
          onChange={(e) => seek(e.target.valueAsNumber / 1000)}
          onKeyDown={(e) => {
            if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
            e.preventDefault();
            seek(stepTime(trace.samples, cursor, e.key === 'ArrowLeft' ? -1 : 1) / 1000);
          }}
        />
      </div>
    </div>
  );
}

function Extremum({ label, point, seek }: { label: string; point?: Point; seek: Props['seek'] }) {
  return (
    <Button
      size="sm"
      variant="secondary"
      aria-label={label}
      disabled={!point}
      disabledReason="No measured values in this interval"
      onClick={() => point && seek(point.ms / 1000)}
    >
      {label}
      {point && ' · ' + seconds(point.ms)}
    </Button>
  );
}

export function SignalPlot({ trace, time, seek }: Props) {
  const current = observe(trace, time);
  const recorded = trace.clock.toTrace(time);
  const label =
    current?.value != null
      ? fmt(current.value) + ' ' + trace.channel.unit
      : recorded === null
        ? 'Outside alignment'
        : current
          ? 'Missing value'
          : 'Clock gap';
  return (
    <div className="min-w-0 space-y-2 rounded-xl border border-token-border bg-surface-raised p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-1 tabular-nums">
        <strong className="text-lg">{label}</strong>
        <span className="text-xs text-token-muted">
          {recorded !== null && 'Recorded ' + recorded.toFixed(4) + ' s'}
        </span>
      </div>
      <p className="text-xs text-token-muted">
        {current ? 'Sample offset ' + signed(current.offsetMs) : 'No sample here'} ·{' '}
        {trace.channel.label} ({trace.channel.unit})
      </p>
      <Chart trace={trace} time={time} seek={seek} current={current} />
      <div className="flex flex-wrap gap-2">
        <Extremum label="Minimum" point={trace.min} seek={seek} />
        <Extremum label="Maximum" point={trace.max} seek={seek} />
      </div>
      <p className="text-xs text-token-muted">
        {trace.channel.definition} · {trace.channel.frame}
      </p>
    </div>
  );
}
