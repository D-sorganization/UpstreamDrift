import { memo, useMemo } from 'react';
import type { ClusterSample } from '@/api/gripRelative';
import { displayValue, nearest, reading, tracePath, xPosition, type Trace } from './motion';

interface Props {
  rows: ClusterSample[];
  traces: Trace[];
  frame: number;
  reference: number;
  onSelect: (next: number) => void;
}

const Curves = memo(function Curves({
  rows,
  traces,
  ceiling,
}: Pick<Props, 'rows' | 'traces'> & { ceiling: number }) {
  return (
    <>
      {traces.map(({ metric, color }, i) => (
        <path
          key={metric}
          d={tracePath(rows, metric, ceiling)}
          fill="none"
          className={color}
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={i ? '5 3' : undefined}
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </>
  );
});

export function ClusterPlot({ rows, traces, frame, reference, onSelect }: Props) {
  const ceiling = useMemo(() => {
    let upper = 0;
    for (const row of rows)
      for (const { metric } of traces) upper = Math.max(upper, displayValue(row, metric) ?? 0);
    return Math.max(upper, 1e-3);
  }, [rows, traces]);
  const end = rows.length - 1;
  const unit = traces[0].metric === 'angle_rad' ? '°' : 'mm';
  const cursor = xPosition(rows, frame);
  return (
    <div className="rounded-lg border border-token-border bg-canvas p-2 text-xs tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        {traces.map(({ metric, color, title }, i) => (
          <span className="flex gap-1 items-center" key={metric}>
            <svg width="16" height="8" aria-hidden="true">
              <path
                d="M0 4H16"
                className={color}
                strokeWidth="2"
                strokeDasharray={i ? '4 2' : undefined}
              />
            </svg>
            {title}
            <strong>{reading(displayValue(rows[frame], metric), unit)}</strong>
          </span>
        ))}
        <span className="text-token-muted">0 – {reading(ceiling, unit)}</span>
      </div>
      <div className="relative h-[clamp(4rem,10vh,7rem)] my-1">
        <svg
          aria-hidden="true"
          viewBox="0 0 1000 100"
          preserveAspectRatio="none"
          className="h-full w-full"
        >
          <path
            d="M0 4H1000M0 50H1000M0 96H1000"
            stroke="currentColor"
            opacity=".16"
            vectorEffect="non-scaling-stroke"
          />
          <Curves rows={rows} traces={traces} ceiling={ceiling} />
          <path
            d={'M' + xPosition(rows, reference) + ' 0V100'}
            stroke="currentColor"
            opacity=".6"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
          <path
            d={'M' + cursor + ' 0V100'}
            stroke="currentColor"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {traces.map(({ metric, color }) => {
          const value = displayValue(rows[frame], metric);
          return value === null ? null : (
            <svg
              key={metric}
              width="12"
              height="12"
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
              style={{ left: cursor / 10 + '%', top: 96 - (92 * value) / ceiling + '%' }}
              aria-hidden="true"
            >
              <circle cx="6" cy="6" r="4" strokeWidth="3" className={color} />
            </svg>
          );
        })}
        <input
          type="range"
          aria-label={'Inspect ' + traces[0].title}
          min={0}
          max={end}
          value={frame}
          aria-valuetext={'Frame ' + (frame + 1)}
          onChange={(e) => onSelect(Number(e.target.value))}
          onPointerDown={(e) => {
            e.preventDefault();
            const box = e.currentTarget.getBoundingClientRect();
            if (box.width <= 0) return;
            const start = rows[0].time_s;
            onSelect(
              nearest(
                rows,
                start + ((e.clientX - box.left) / box.width) * (rows[end].time_s - start),
              ),
            );
          }}
          className="absolute inset-0 w-full h-full cursor-crosshair appearance-none opacity-0 focus-visible:opacity-100"
        />
      </div>
      <div className="flex justify-between text-token-muted">
        <span>{rows[0].time_s.toFixed(3)} s</span>
        <span>{rows[end].time_s.toFixed(3)} s</span>
      </div>
    </div>
  );
}
