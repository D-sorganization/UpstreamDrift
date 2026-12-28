import { useState, type KeyboardEvent } from 'react';
import {
  TRACKS,
  MAX_MARKS,
  edit,
  gridPoint,
  markAt,
  trail,
  type Draft,
  type Point,
  type Track,
} from './motion';
import type { TracePlayer } from './useTracePlayer';

const keys = Object.keys(TRACKS) as Track[];
const colors = {
  club: 'var(--sidekick-color-warning)',
  hands: 'var(--sidekick-color-info)',
  head: 'var(--sidekick-color-success)',
};

type Layer = { draft: Draft; ms: number; span: number; track: Track; solo: boolean; dots: boolean };

function Connector({ track, run }: { track: Track; run: Point[] }) {
  const points = run.map((m) => m.x + ',' + m.y).join(' ');
  return (
    <>
      <polyline
        points={points}
        vectorEffect="non-scaling-stroke"
        stroke="black"
        strokeOpacity={0.65}
        strokeWidth={5}
        fill="none"
      />
      <polyline
        points={points}
        vectorEffect="non-scaling-stroke"
        strokeWidth={2.5}
        fill="none"
        strokeDasharray={track === 'head' ? '2 3' : track === 'hands' ? '7 3' : undefined}
      />
    </>
  );
}

function TraceLayer({ draft, ms, span, track, solo, dots }: Layer) {
  return (solo ? [track] : keys).map((key) => (
    <g key={key} stroke={colors[key]} fill={colors[key]} opacity={track === key ? 1 : 0.8}>
      {trail(draft.marks, key, ms, span).map((run) => (
        <g key={run[0].ms}>
          {!dots && run.length > 1 && <Connector track={key} run={run} />}
          {run.map((m) => (
            <circle
              key={m.ms}
              cx={m.x}
              cy={m.y}
              r=".75%"
              stroke="black"
              strokeWidth={1}
              vectorEffect="non-scaling-stroke"
              data-observation={key}
            />
          ))}
        </g>
      ))}
    </g>
  ));
}

function cursorStep({ x, y }: Point, grid: Draft, e: KeyboardEvent) {
  const step = e.shiftKey ? 1 : Math.max(2, Math.round(Math.max(grid.width, grid.height) / 80));
  const delta: Record<string, number[]> = {
    ArrowUp: [0, -step],
    ArrowDown: [0, step],
    ArrowLeft: [-step, 0],
    ArrowRight: [step, 0],
  };
  const change = delta[e.key];
  if (!change) return;
  return {
    x: Math.max(0, Math.min(grid.width, x + change[0])),
    y: Math.max(0, Math.min(grid.height, y + change[1])),
  };
}

export function TraceSurface({
  player,
  draft,
  track,
  span,
  solo,
  dots,
  disabled,
}: Omit<Layer, 'ms'> & { player: TracePlayer; disabled: boolean }) {
  const { ms, pausedTime, update, seeking, invalid } = player;
  const [cursor, move] = useState<Point | null>(null);
  const current = markAt(draft, track, ms);
  const center = { x: draft.width / 2, y: draft.height / 2 };
  const point = cursor ?? current ?? center;
  const full = !current && draft.marks.length >= MAX_MARKS;
  function mark(target: Point) {
    const time = pausedTime();
    if (time === null || disabled) return;
    update(edit(draft, { x: target.x, y: target.y, ms: time, track }));
    move(null);
  }
  return (
    <button
      type="button"
      aria-label={'Place ' + TRACKS[track]}
      className="absolute inset-0 h-full w-full cursor-crosshair focus-visible:ring-2 focus-visible:ring-primary disabled:cursor-default"
      disabled={disabled || full}
      onClick={(e) => {
        const target =
          e.detail === 0
            ? point
            : gridPoint(e.currentTarget.getBoundingClientRect(), draft, e.clientX, e.clientY);
        if (target) mark(target);
      }}
      onKeyDown={(e) => {
        const next = cursorStep(point, draft, e);
        if (next) {
          e.preventDefault();
          move(next);
        } else if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          mark(point);
        }
      }}
      onBlur={() => move(null)}
    >
      <svg
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full"
        viewBox={'0 0 ' + draft.width + ' ' + draft.height}
      >
        {!seeking && !invalid && (
          <TraceLayer solo={solo} dots={dots} draft={draft} ms={ms} track={track} span={span} />
        )}
        {cursor && !disabled && (
          <circle
            cx={cursor.x}
            cy={cursor.y}
            r="1.5%"
            fill="none"
            stroke="white"
            vectorEffect="non-scaling-stroke"
            strokeWidth={2}
          />
        )}
      </svg>
    </button>
  );
}
