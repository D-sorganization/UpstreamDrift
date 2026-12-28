import { useMemo, useState } from 'react';
import { Select } from '@/components/ui/Select';
import type { Point } from './traceSamples';
import { areaTiming } from './areaTiming';

interface Props {
  lines: Point[][];
  label: string;
  unit: string;
  event: string;
  span: number;
  colors: string[];
}

type Result = Exclude<ReturnType<typeof areaTiming>, { error: string }>;
const time = (ms: number) => Number(ms.toFixed(1)).toString().replace('-', '−') + ' ms';
const format = (n: number) => n.toFixed(3);
const x = (ms: number, width: number) => 55 + 400 * (1 + ms / width);

/** Each linear input segment has an exactly quadratic cumulative integral. */
function path({ knots, total }: Result, width: number) {
  const y = (area: number) => format(178 - 160 * (area / total));
  let d = 'M55 178';
  for (let i = 1; i < knots.length; i++) {
    const a = knots[i - 1];
    const b = knots[i];
    const mid = x((a.ms + b.ms) / 2, width);
    const control = a.sum + (b.ms - a.ms) * (a.height / 2);
    d += `Q${format(mid)} ${y(control)} ${format(x(b.ms, width))} ${y(b.sum)}`;
  }
  return d;
}

function Comparison({
  curves,
  width,
  colors,
}: {
  curves: Result[];
  width: number;
  colors: string[];
}) {
  const difference = curves[1].times[1] - curves[0].times[1];
  const delta = Number(difference.toFixed(1));
  const interval = Math.max(curves[0].maxStep, curves[1].maxStep);
  return (
    <>
      <p className="font-semibold">
        {delta === 0
          ? 'Both traces reach half their area at the same time to 0.1 ms.'
          : `B reaches half its area ${time(Math.abs(delta))} ${delta > 0 ? 'later' : 'earlier'} than A.`}
      </p>
      {delta !== 0 && Math.abs(difference) < interval && (
        <p className="text-amber-200">
          The difference is smaller than one sample interval on at least one trace. Check event
          placement.
        </p>
      )}
      <svg
        className="w-full"
        viewBox="0 0 475 216"
        role="img"
        aria-label="Cumulative share of area over time. A solid, B dashed."
      >
        {Array.from({ length: 5 }, (_, i) => (
          <g key={i} transform={`translate(0 ${178 - 40 * i})`}>
            <line x1={55} x2={455} stroke="white" opacity={i === 2 ? 0.45 : 0.18} />
            <text x={48} y={5} fontSize={15} fill="white" textAnchor="end">
              {25 * i}%
            </text>
          </g>
        ))}
        <text x={55} y={206} fill="white" fontSize={16}>
          −{width} ms
        </text>
        <text x={455} y={206} fill="white" fontSize={16} textAnchor="end">
          0 ms
        </text>
        {curves.map((curve, i) => (
          <g key={i} fill={colors[i]}>
            <path
              d={path(curve, width)}
              fill="none"
              stroke={colors[i]}
              strokeWidth={3}
              strokeDasharray={i ? '8 5' : undefined}
            />
            {curve.times.map((t, k) => (
              <g key={k} transform={`translate(${x(t, width)} ${138 - 40 * k})`}>
                {i ? <rect x={-4} y={-4} width={8} height={8} /> : <circle r={6} />}
              </g>
            ))}
          </g>
        ))}
      </svg>
      {curves.map(({ times, maxStep }, i) => (
        <div key={i} className="space-y-2">
          <p style={{ color: colors[i] }}>
            {i ? 'B · Dashed' : 'A · Solid'} · Middle 50% in {time(times[2] - times[0])}
          </p>
          <p>Widest sample interval · {time(maxStep)}</p>
          <div className="relative h-3 rounded bg-white/10" aria-hidden="true">
            <span
              className="absolute inset-y-0 rounded opacity-70"
              style={{
                left: (1 + times[0] / width) * 100 + '%',
                width: ((times[2] - times[0]) / width) * 100 + '%',
                background: colors[i],
              }}
            />
            <span
              className="absolute -inset-y-0.5 border-l-2 border-white"
              style={{ left: (1 + times[1] / width) * 100 + '%' }}
            />
          </div>
          <dl className="grid grid-cols-3 gap-1">
            {times.map((t, j) => (
              <div key={j}>
                <dt className="text-white/70">{25 * (j + 1)}%</dt>
                <dd>{time(t)}</dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
    </>
  );
}

function Analysis({ lines, span, colors, label, unit, event }: Props) {
  const [requested, set] = useState(200);
  const width = Math.min(requested, span);
  const [a, b] = useMemo(() => lines.map((line) => areaTiming(line, width)), [lines, width]);
  return (
    <section
      aria-label="Area Timing"
      className="space-y-4 rounded-lg bg-[#101c2b] p-4 text-xs text-white tabular-nums"
    >
      <div className="flex flex-wrap items-end justify-between gap-3">
        <p className="text-sm">
          {label} ({unit}) · Before {event}
        </p>
        <label className="flex flex-col gap-1">
          Area Window
          <Select inputSize="sm" value={width} onChange={(e) => set(Number(e.target.value))}>
            {[50, 75, 100, 150, 200, 250, 300, 400, 500]
              .filter((n) => n <= span)
              .map((n) => (
                <option key={n} value={n}>
                  {n} ms
                </option>
              ))}
          </Select>
        </label>
      </div>
      <p>
        For nonnegative signals such as speed. Each trace starts at 0% and reaches 100% of its own
        area at the selected event.
      </p>
      {'error' in a || 'error' in b ? (
        <div role="status">
          {'error' in a && <p>A · {a.error}</p>}
          {'error' in b && <p>B · {b.error}</p>}
        </div>
      ) : (
        <Comparison curves={[a, b]} width={width} colors={colors} />
      )}
      <p className="text-white/75">
        Times are estimates from straight lines between samples. The bars span 25% to 75% on the
        same clock. This compares timing only. Check event labels and sampling gaps.
      </p>
    </section>
  );
}

export function AreaPanel(props: Props) {
  const [open, toggle] = useState(false);
  return (
    <details onToggle={(e) => toggle(e.currentTarget.open)}>
      <summary className="cursor-pointer py-3 font-semibold">Signal Area Timing</summary>
      {open && <Analysis {...props} />}
    </details>
  );
}
