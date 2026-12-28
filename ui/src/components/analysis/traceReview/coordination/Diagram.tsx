import { memo, type MouseEvent } from 'react';
import { fmt } from '../traceDisplay';
import { nearest, type Chart } from './model';

interface Props {
  chart: Chart;
  cursor: number;
  seek: (ms: number) => void;
  colors: string[];
  dots: ({ x: number; y: number } | null)[];
  label: string;
  direction: boolean;
}

const Paths = memo(function Paths({
  chart,
  direction,
  colors,
}: Pick<Props, 'chart' | 'direction' | 'colors'>) {
  return (
    <>
      {[6, 28, 50, 72, 94].map((d) => (
        <g key={d} stroke="#354a60" strokeWidth="0.26">
          <line x1={6} x2={94} y1={d} y2={d} />
          <line y1={6} y2={94} x1={d} x2={d} />
        </g>
      ))}
      {chart.lines.map(({ path, event, arrows }, i) => (
        <g key={i} stroke={colors[i]} fill="none">
          <path
            d={path}
            strokeWidth="2.25"
            strokeLinecap="round"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
            strokeDasharray={i ? '6 5' : undefined}
          />
          {direction &&
            arrows.map(({ x, y, angle }, index) => (
              <polyline
                key={index}
                transform={`translate(${x} ${y}) rotate(${angle})`}
                points="-1.8,-1.7 1.2,0 -1.8,1.7"
                strokeWidth="0.85"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ))}
          {event && <circle cx={event.x} cy={event.y} r={i ? 3.1 : 4.3} strokeWidth="0.55" />}
        </g>
      ))}
    </>
  );
});

function Scale({ axis, vertical = false }: { axis: Chart['x']; vertical?: boolean }) {
  const fixed = axis.low === axis.high;
  const middle = axis.low + (axis.high - axis.low) / 2;
  const values = fixed ? [axis.low] : [axis.low, middle, axis.high];
  if (vertical)
    return (
      <div className="relative text-right text-xs">
        {values.map((n, i) => (
          <div key={i}>
            <span className="invisible" aria-hidden="true">
              {fmt(n)}
            </span>
            <span
              className="absolute right-0 -translate-y-1/2"
              style={{ top: (fixed ? 50 : 94 - 44 * i) + '%' }}
            >
              {fmt(n)}
            </span>
          </div>
        ))}
      </div>
    );
  return (
    <div
      className={'col-start-2 flex gap-1 text-xs ' + (fixed ? 'justify-center' : 'justify-between')}
    >
      {values.map((n, i) => (
        <span key={i}>{fmt(n)}</span>
      ))}
    </div>
  );
}

export function Diagram({ chart, dots, label, cursor, seek, direction, colors }: Props) {
  function pick(event: MouseEvent<SVGSVGElement>) {
    const transform = event.currentTarget.getScreenCTM();
    if (!transform) return;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    const dot = nearest(chart, p.x, p.y, cursor);
    if (dot) seek(dot.ms);
  }
  return (
    <div className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] gap-1">
      <Scale axis={chart.y} vertical />
      <svg
        role="img"
        aria-label={label}
        viewBox="0 0 100 100"
        className="block aspect-square w-full cursor-crosshair rounded-lg bg-[#0a1522]"
        onClick={pick}
      >
        <Paths chart={chart} direction={direction} colors={colors} />
        {dots.map(
          (p, i) =>
            p &&
            (i ? (
              <rect
                key={i}
                x={p.x - 1.3}
                y={p.y - 1.3}
                width="2.6"
                height="2.6"
                fill={colors[i]}
                stroke="white"
                strokeWidth="0.4"
              />
            ) : (
              <circle
                key={i}
                cx={p.x}
                cy={p.y}
                r="2.1"
                fill={colors[i]}
                stroke="white"
                strokeWidth="0.4"
              />
            )),
        )}
      </svg>
      <Scale axis={chart.x} />
    </div>
  );
}
