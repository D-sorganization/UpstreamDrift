import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { fraction, nearest, type plot, type Target, type inspect } from './window';

type Study = ReturnType<typeof inspect>;
type Layout = ReturnType<typeof plot>;
const width = 396,
  height = 246,
  left = 79,
  top = 24;
const px = (v: number) => left + width * v;
const py = (v: number) => top + height * (1 - v);
const tick = (v: number) => Number(v.toPrecision(4)).toString();
const steps = [0, 0.25, 0.5, 0.75, 1];

function tickScale([lo, hi]: Layout['x']) {
  const plain = steps.map((t) => tick(lo * (1 - t) + hi * t));
  if (new Set(plain).size === steps.length && plain.every((v) => v.length <= 7))
    return { labels: plain };
  const span = hi - lo;
  const unit = 10 ** Math.floor(Math.log10(span)) || span;
  return { labels: steps.map((t) => tick(t * (span / unit))), origin: lo, unit };
}

/** Batch marks into three paths to keep large sessions interactive. */
function glyphs(dots: Layout['dots'], points: Study['points']) {
  const paths = ['', '', ''];
  dots.forEach(({ x, y, off }, i) => {
    const group = off ? 2 : points[i].hit ? 1 : 0;
    const symbol = off
      ? 'l4 5 -4 5 -4 -5z'
      : group
        ? 'h3v6h-6v-6z'
        : 'a3 3 0 1 0 0 6a3 3 0 1 0 0-6';
    paths[group] += 'M' + px(x).toFixed(2) + ' ' + (py(y) - (off ? 5 : 3)).toFixed(2) + symbol;
  });
  return paths;
}

function Box({ limits, layout }: { limits: Target; layout: Layout }) {
  const [x1, x2, y1, y2] = limits;
  const x = px(fraction(x1, layout.x)),
    y = py(fraction(y2, layout.y));
  return (
    <rect
      x={x}
      y={y}
      width={px(fraction(x2, layout.x)) - x}
      height={py(fraction(y1, layout.y)) - y}
      fill="#34d399"
      fillOpacity=".09"
      stroke="#56dfb4"
      strokeDasharray="5 3"
    />
  );
}

export function WindowPlot({
  layout,
  points,
  limits,
}: {
  layout: Layout;
  points: Study['points'];
  limits: Target | null;
}) {
  const [row, select] = useState<number>();
  const index = Math.max(
    0,
    points.findIndex((p) => p.row === row),
  );
  const active = points[index],
    dot = layout.dots[index];
  const paths = useMemo(() => glyphs(layout.dots, points), [layout.dots, points]);
  const x = tickScale(layout.x),
    y = tickScale(layout.y);
  const clipped =
    limits &&
    (limits[0] < layout.x[0] ||
      limits[1] > layout.x[1] ||
      limits[2] < layout.y[0] ||
      limits[3] > layout.y[1]);
  const label = dot.off
    ? 'Off scale'
    : active.hit === null
      ? 'Pair'
      : active.hit
        ? 'Inside'
        : 'Outside';
  return (
    <div className="min-w-0 space-y-2">
      <svg
        viewBox="0 0 508 310"
        role="img"
        aria-label="Paired observations. Use the row slider to inspect each pair."
        className="w-full rounded-lg cursor-crosshair"
        onClick={(e) => {
          const m = e.currentTarget.getScreenCTM();
          if (!m) return;
          const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
          const selected = nearest(
            layout.dots,
            (p.x - left) / width,
            1 - (p.y - top) / height,
            width / height,
          );
          select(selected?.row);
        }}
      >
        <rect width={508} height={310} fill="#0b1727" />
        {steps.map((t, i) => (
          <g key={t} fontSize={14} fill="#c4d7e8">
            <path stroke="#29405a" d={`M${px(t)} ${top}v${height}M${left} ${py(t)}h${width}`} />
            <text x={left - 12} y={py(t) + 5} textAnchor="end">
              {y.labels[i]}
            </text>
            <text x={px(t)} y={296} textAnchor="middle">
              {x.labels[i]}
            </text>
          </g>
        ))}
        {limits && <Box limits={limits} layout={layout} />}
        {paths.map((path, i) => (
          <path key={i} d={path} fill={['#84c4f7', '#57ebbc', '#ffbe71'][i]} fillOpacity={0.8} />
        ))}
        <circle cx={px(dot.x)} cy={py(dot.y)} r={8} fill="none" stroke="#fff" strokeWidth={2} />
      </svg>
      {x.origin !== undefined && (
        <p className="break-words text-xs">
          X ticks start at {x.origin}. Add the tick value × {x.unit}.
        </p>
      )}
      {y.origin !== undefined && (
        <p className="break-words text-xs">
          Y ticks start at {y.origin}. Add the tick value × {y.unit}.
        </p>
      )}
      {clipped && (
        <p className="text-xs">Some limits extend beyond the axes. Counts use all pairs.</p>
      )}
      <div className="flex flex-wrap gap-x-4 text-xs text-token-muted">
        <span>
          <span style={{ color: '#84c4f7' }}>●</span> {limits ? 'Outside' : 'Pairs'}
        </span>
        {limits && (
          <span>
            <span style={{ color: '#57ebbc' }}>■</span> Inside
          </span>
        )}
        <span>
          <span style={{ color: '#ffbe71' }}>◆</span> Off scale ({layout.outside})
        </span>
      </div>
      <div className="flex flex-wrap justify-between gap-1 tabular-nums">
        <output className="break-all">
          Row {active.row} · {active.x} × {active.y}
        </output>
        <span>
          {label}
          {dot.off && limits ? (active.hit ? ' · Inside' : ' · Outside') : ''}
        </span>
      </div>
      <div className="flex items-center gap-2">
        <Button
          variant="secondary"
          size="sm"
          aria-label="Previous pair"
          disabled={index === 0}
          disabledReason="First pair"
          onClick={() => select(points[index - 1].row)}
        >
          −1
        </Button>
        <input
          className="min-w-0 flex-1"
          type="range"
          aria-label="Inspect pair"
          value={index}
          min={0}
          max={points.length - 1}
          onChange={(e) => select(points[e.target.valueAsNumber].row)}
        />
        <Button
          variant="secondary"
          size="sm"
          aria-label="Next pair"
          disabled={index === points.length - 1}
          disabledReason="Last pair"
          onClick={() => select(points[index + 1].row)}
        >
          +1
        </Button>
      </div>
    </div>
  );
}
