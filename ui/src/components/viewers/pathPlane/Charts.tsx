import { memo, useMemo } from 'react';
import { projectPath, type Measurement } from './geometry';

const info = 'var(--sidekick-color-info)';
const highlight = 'var(--sidekick-color-warning)';
const border = 'var(--sidekick-color-border)';
const muted = 'var(--sidekick-color-text-muted)';
const canvas = 'var(--sidekick-color-canvas)';
const R = 116;

type Projection = ReturnType<typeof projectPath>;
type ChartProps = { measurement: Measurement; index: number };

function Cursor({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <circle r={6} stroke={highlight} strokeWidth={2} fill={canvas} />
      <circle r={2} fill={highlight} />
    </g>
  );
}

/** Static measured geometry. A moving cursor never forces a re-projection. */
const Surface = memo(function Surface({ view }: { view: Projection }) {
  const k = R / view.radius;
  const points = view.points;
  const first = points[0],
    last = points[points.length - 1];
  const coordinates = points.map((p) => [k * p.x, -k * p.y].join(',')).join(' ');
  const shadow = points.map((p) => [k * p.x, -k * p.footY].join(',')).join(' ');
  return (
    <>
      <g stroke={muted} strokeWidth={0.75} fill="none">
        <ellipse rx={R} ry={R * view.height} fill={info} fillOpacity={0.08} />
        <g opacity={0.5}>
          {[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75].map((t) => {
            const r = R * Math.sqrt(1 - t * t);
            return (
              <g key={t}>
                <line x1={t * R} x2={t * R} y1={-r * view.height} y2={r * view.height} />
                <line y1={t * R * view.height} y2={t * R * view.height} x1={-r} x2={r} />
              </g>
            );
          })}
        </g>
        <polyline points={shadow} strokeWidth={1.5} strokeDasharray="4 3" />
        {points.map(
          (p, i) =>
            i % Math.max(1, Math.ceil(points.length / 24)) === 0 && (
              <line key={i} x1={k * p.x} x2={k * p.x} y1={-k * p.footY} y2={-k * p.y} />
            ),
        )}
      </g>
      <polyline
        points={coordinates}
        stroke={info}
        strokeWidth={2.5}
        fill="none"
        strokeLinejoin="round"
      />
      <circle cx={k * first.x} cy={-k * first.y} r="4" fill={canvas} stroke={info} strokeWidth={2} />
      <rect x={k * last.x - 4} y={-k * last.y - 4} width="8" height="8" fill={info} />
    </>
  );
});

export function PlaneView({
  measurement,
  index,
  azimuth,
  tilt,
  name,
}: ChartProps & { azimuth: number; tilt: number; name: string }) {
  const view = useMemo(
    () => projectPath(measurement.points, measurement.fit, measurement.up, azimuth, tilt),
    [measurement, azimuth, tilt],
  );
  const k = R / view.radius;
  const { x, y, footY } = view.points[index];
  return (
    <svg
      viewBox="-153 -137 306 274"
      className="mx-auto block w-full max-w-sm"
      role="img"
      aria-label={name + ' path and fitted plane'}
    >
      <Surface view={view} />
      <line x1={k * x} x2={k * x} y1={-k * footY} y2={-k * y} stroke={highlight} strokeWidth={2} />
      <Cursor x={k * x} y={-k * y} />
      <text x={0} y={132} textAnchor="middle" fontSize={11} fill={muted}>
        Grid diameter · {(2 * view.radius).toFixed(3)} m
      </text>
    </svg>
  );
}

const W = 246,
  H = 92;
function distancePlot({ fit, rate, start }: Measurement) {
  const peak = Math.max(1, Math.ceil(1000 * Math.abs(fit.distances[fit.peak])));
  const points = fit.distances.map((v, i) => ({
    x: (i * W) / (fit.distances.length - 1),
    y: (-1000 * v * H) / peak,
  }));
  const path = points.map(({ x, y }) => x + ',' + y).join(' ');
  return { peak, points, path, from: start / rate, to: (start + points.length - 1) / rate };
}

const Curve = memo(function Curve({ plot }: { plot: ReturnType<typeof distancePlot> }) {
  return (
    <>
      <g fill={muted} fontSize={11}>
        <text x={0} y={-H - 14}>
          Distance (mm)
        </text>
        {[-1, -0.5, 0, 0.5, 1].map((q) => (
          <g key={q}>
            <path d={`M0 ${-q * H}h${W}`} stroke={q === 0 ? muted : border} />
            <text textAnchor="end" y={-q * H + 4} x={-7}>
              {(q * plot.peak).toString().replace('-', '−')}
            </text>
          </g>
        ))}
        <text x={0} y={H + 21}>
          {plot.from.toFixed(3)} s
        </text>
        <text x={W} y={H + 21} textAnchor="end">
          {plot.to.toFixed(3)} s
        </text>
      </g>
      <polyline points={plot.path} stroke={info} fill="none" strokeLinejoin="round" strokeWidth={2} />
    </>
  );
});

export function DistanceView({ measurement, index }: ChartProps) {
  const plot = useMemo(() => distancePlot(measurement), [measurement]);
  const { x, y } = plot.points[index];
  return (
    <svg
      className="mx-auto block w-full max-w-sm"
      viewBox="-48 -137 306 274"
      role="img"
      aria-label="Signed distance to the fitted plane over clip time"
    >
      <Curve plot={plot} />
      <line x1={x} x2={x} y1={-H} y2={H} stroke={highlight} strokeDasharray="3 3" />
      <Cursor x={x} y={y} />
    </svg>
  );
}
