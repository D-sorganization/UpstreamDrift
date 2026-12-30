import { memo, useMemo } from 'react';
import { coordinate, segments, SIZE, type Axes } from './scales';
import type { Observation, Track } from './trajectory';

const colours = ['var(--sidekick-color-info)', 'var(--sidekick-color-warning)'] as const;

function tick(value: number) {
  return String(Number(value.toFixed(2))).replace('-', '−');
}

/** Keep the paths static while only the two moving cursors change. */
const Trace = memo(function Trace({
  track,
  axes,
  side,
  points,
}: {
  track: Track;
  axes: Axes;
  side: number;
  points: boolean;
}) {
  const { paths, start, end } = useMemo(() => segments(track, axes), [track, axes]);
  return (
    <g stroke={colours[side]} strokeWidth={2} fill="none">
      {paths.map((path, i) => (
        <g key={i}>
          <polyline
            points={path.map((p) => p.join(',')).join(' ')}
            strokeLinejoin="round"
            strokeDasharray={side ? '6 3' : undefined}
          />
          {(points || path.length === 1) &&
            path.map(([x, y], j) => <circle key={j} cx={x} cy={y} r={1.2} fill={colours[side]} />)}
        </g>
      ))}
      {start && <circle cx={start[0]} cy={start[1]} r={4.6} fill="var(--sidekick-color-canvas)" />}
      {end && <rect x={end[0] - 4} y={end[1] - 4} width={8} height={8} fill={colours[side]} />}
    </g>
  );
});

const Grid = memo(function Grid({ axes }: { axes: Axes }) {
  const { x, y, mode } = axes;
  return (
    <>
      <g stroke="var(--sidekick-color-border)" fill="none">
        {x.ticks.map((v) => (
          <path key={v} d={`M${x.map(v)} 0v${SIZE}`} />
        ))}
        {y.ticks.map((v) => (
          <path key={v} d={`M0 ${y.map(v)}h${SIZE}`} stroke={v === 0 ? 'currentColor' : undefined} />
        ))}
      </g>
      <g fill="var(--sidekick-color-text-muted)" fontSize={11}>
        {x.ticks.map((v) => (
          <text key={v} x={x.map(v)} y={SIZE + 18} textAnchor="middle">
            {tick(v)}
          </text>
        ))}
        {y.ticks.map((v) => (
          <text key={v} x={-8} y={y.map(v) + 4} textAnchor="end">
            {tick(v)}
          </text>
        ))}
        <text x={SIZE / 2} y={SIZE + 40} fontSize={13} textAnchor="middle">
          {mode === 'angles' ? 'Pelvis turn (°)' : mode === 'phase' ? 'Downswing (%)' : 'From top (ms)'}
        </text>
      </g>
    </>
  );
});

export function Plot({
  axes,
  tracks,
  rows,
  title,
  vertical,
  points,
  progress,
}: {
  axes: Axes;
  tracks: Track[];
  rows: (Observation | null)[];
  title: string;
  vertical: string;
  points: boolean;
  progress: number;
}) {
  return (
    <figure className="min-w-0 rounded-lg border border-token-border bg-canvas p-2">
      <figcaption className="px-2 py-1 text-sm font-semibold">{title}</figcaption>
      <svg className="mx-auto block w-full max-w-md" viewBox="0 0 330 338" role="img" aria-label={title}>
        <g transform="translate(48 30)">
          <text x="0" y="-13" fontSize={13} fill="currentColor">
            {vertical} (°)
          </text>
          <Grid axes={axes} />
          {tracks.map((track, i) => (
            <Trace key={i} track={track} axes={axes} side={i} points={points} />
          ))}
          {axes.mode !== 'angles' && (
            <line
              x1={SIZE * progress}
              x2={SIZE * progress}
              y2={SIZE}
              stroke="currentColor"
              opacity={0.7}
              strokeDasharray="4 3"
            />
          )}
          {tracks.map((track, i) => {
            const p = coordinate(rows[i], track, axes);
            if (!p) return null;
            return (
              <g
                key={i}
                data-cursor={i}
                transform={`translate(${p[0]} ${p[1]})`}
                stroke={colours[i]}
                strokeWidth={2.6}
                fill="var(--sidekick-color-canvas)"
              >
                {i === 0 ? <circle r={7} /> : <path d="M0 -6L6 0L0 6L-6 0Z" />}
                <circle r={1.5} fill={colours[i]} />
              </g>
            );
          })}
        </g>
      </svg>
    </figure>
  );
}
