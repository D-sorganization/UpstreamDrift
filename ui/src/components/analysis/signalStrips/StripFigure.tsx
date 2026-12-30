import { memo, useEffect, useRef, useState, type PointerEvent, type RefObject } from 'react';
import { sample } from '../traceReview/traceSamples';
import { change, curve, milliseconds, type Lane, type Trial, type Windowed } from './series';

const left = 64;
const right = 16;
const rowHeight = 137;
const top = 82;
const ink = 'midnightblue';
const grid = 'lightsteelblue';
const pinInk = 'darkmagenta';
const paper = 'white';

const number = (x: number) => String(Number(x.toPrecision(5)));
const tick = (n: number) => (number(n).length <= 9 ? number(n) : n.toExponential(2));
const signed = (value: number | null) =>
  value === null ? '—' : (value > 0 ? '+' : '') + number(value);
const label = (s: string, length: number) =>
  s.length <= length ? s : s.slice(0, length - 1) + '…';

interface PlotSpace {
  w: Windowed;
  width: number;
}
interface LineProps extends PlotSpace {
  row: Lane;
  color: string;
}
function x({ w, width }: PlotSpace, ms: number) {
  return left + ((width - left - right) * (ms - w.start)) / (w.end - w.start);
}
function y([low, high]: [number, number], value: number) {
  return 102 - 64 * ((value - low) / (high - low));
}
function relative(w: Windowed, index: number) {
  return w.points[index - w.first].ms;
}

/** Geometry is static during scrubbing. Render one bounded series per contiguous run. */
const Line = memo(function Line({ row, color, w, width }: LineProps) {
  const limits = row.limits;
  if (!limits) return null;
  const plot = { w, width };
  const columns = Math.ceil(width - left - right);
  const marks = row.runs
    .map((run) => {
      const pts = curve(run, w.start, w.end, columns);
      return (
        pts
          .map(
            ({ ms, value }, j) =>
              (j ? 'L' : 'M') + x(plot, ms).toFixed(2) + ' ' + y(limits, value).toFixed(2),
          )
          .join(' ') + (run.length === 1 ? 'h0.01' : '')
      );
    })
    .join(' ');
  return (
    <>
      {[0, 1, 2].map((t) => (
        <line
          key={t}
          x1={left}
          x2={width - right}
          y1={38 + 32 * t}
          y2={38 + 32 * t}
          stroke={grid}
          opacity={t === 1 ? 0.35 : 0.6}
        />
      ))}
      <g fontSize={10} textAnchor="end" fill={ink}>
        <text x={left - 6} y={42}>
          {tick(limits[1])}
        </text>
        <text x={left - 6} y={105}>
          {tick(limits[0])}
        </text>
      </g>
      <line
        x1={x(plot, 0)}
        x2={x(plot, 0)}
        y1={34}
        y2={106}
        stroke={ink}
        strokeDasharray="3 3"
        opacity=".6"
      />
      <path
        d={marks}
        fill="none"
        stroke={ink}
        strokeWidth={3.2}
        strokeLinecap="round"
        strokeLinejoin="round"
        opacity=".62"
      />
      <path
        d={marks}
        fill="none"
        stroke={color}
        strokeWidth={2}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </>
  );
});

interface Props extends PlotSpace {
  trial: Trial;
  rows: Lane[];
  colors: Record<string, string>;
  current: number;
  pin: number;
  zero: string;
  shared: boolean;
  select: (i: number) => void;
  chart: RefObject<SVGSVGElement | null>;
}

function Band({ row, k, view }: { row: Lane; k: number; view: Props }) {
  const { trial, width, w, current, pin } = view;
  const values = trial.channels[row.key].values;
  const value = values[current];
  const delta = change(value, values[pin]);
  const raw = view.colors[row.key];
  const color = /^#[a-f\d]{6}$/i.test(raw) ? raw : ink;
  const pos = x(view, relative(w, current)),
    marker = x(view, relative(w, pin));
  const name = row.key.replace(/_/g, ' ');
  const unit = ' (' + row.unit + ')';
  const capacity = Math.floor((width - 36) / 9);
  return (
    <g data-signal={row.key} transform={'translate(0 ' + (top + rowHeight * k) + ')'}>
      <title>
        {name}
        {unit} · {row.definition} · {row.frame}
      </title>
      <rect
        x="3"
        y="2"
        width={width - 6}
        height={rowHeight - 4}
        rx="6"
        fill={k % 2 ? 'aliceblue' : paper}
      />
      <rect x={12} y={11} width={5} height={14} rx={2} fill={color} stroke={ink} strokeWidth=".5" />
      <text x={24} y={23} fontWeight="bold" fontSize={13}>
        {label(name, Math.max(3, capacity - unit.length)) + label(unit, capacity - 3)}
      </text>
      {row.limits ? (
        <>
          <Line row={row} color={color} w={w} width={width} />
          <line
            x1={marker}
            x2={marker}
            y1={35}
            y2={105}
            stroke={pinInk}
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />
          <line x1={pos} x2={pos} y1={35} y2={105} stroke={ink} strokeWidth={1.4} />
          {value !== null && Number.isFinite(value) && (
            <circle
              cx={pos}
              cy={y(row.limits, value)}
              r={4.5}
              fill={color}
              stroke={ink}
              strokeWidth={1.5}
            />
          )}
          <text fontSize={12} fontWeight="bold" x={left} y={124}>
            {value === null || !Number.isFinite(value) ? 'Gap' : number(value)} · Δ {signed(delta)}
          </text>
        </>
      ) : (
        <text x={20} y={75} fontSize={12}>
          No samples in this window
        </text>
      )}
    </g>
  );
}

function Drawing(view: Props) {
  const { chart, width, w, rows, select, current, pin, zero, shared } = view;
  const height = top + rowHeight * rows.length + 30;
  function move(e: PointerEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    if (!box.width) return;
    const fraction = Math.max(
      0,
      Math.min(1, (((e.clientX - box.left) * width) / box.width - left) / (width - left - right)),
    );
    const ms = fraction === 1 ? w.end : w.start + (w.end - w.start) * fraction;
    const hit = sample(w.points, ms);
    if (hit?.value != null) select(hit.value);
  }
  return (
    <svg
      ref={chart}
      role="img"
      aria-label="Selected channels on one time axis"
      viewBox={'0 0 ' + width + ' ' + height}
      width={width}
      height={height}
      fontFamily="sans-serif"
      fill={ink}
      className="w-full h-auto cursor-crosshair touch-pan-y"
      onPointerDown={(e) => {
        if (e.isPrimary && e.button === 0) {
          e.currentTarget.setPointerCapture(e.pointerId);
          move(e);
        }
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) move(e);
      }}
    >
      <rect width={width} height={height} fill={paper} />
      <text x="12" y="21" fontSize={14} fontWeight="bold">
        {'Zero · ' + label(zero, Math.floor((width - 80) / 9))}
      </text>
      <text x="12" y="41" fontSize={11}>
        Cursor {milliseconds(relative(w, current))} · Pin {milliseconds(relative(w, pin))}
      </text>
      <text x="12" y="57" fontSize={11}>
        {shared ? 'Shared by unit' : 'Independent scales'} · Δ cursor minus pin
      </text>
      <text x={left} y={77} fontSize={11}>
        {milliseconds(w.start)}
      </text>
      <text x={width - right} y={77} fontSize={11} textAnchor="end">
        {milliseconds(w.end)}
      </text>
      {rows.map((row, k) => (
        <Band row={row} view={view} key={row.key} k={k} />
      ))}
      <text x="12" y={height - 11} fontSize={11}>
        UpstreamDrift · Signals at recorded samples
      </text>
    </svg>
  );
}

export function StripFigure(props: Omit<Props, 'width'>) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(700);
  useEffect(() => {
    const node = wrap.current;
    if (!node || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(276, Math.round(entry.contentRect.width))),
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <div ref={wrap} className="min-w-0 overflow-hidden rounded-lg">
      <Drawing {...props} width={width} />
    </div>
  );
}
