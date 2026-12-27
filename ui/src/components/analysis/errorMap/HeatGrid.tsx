import { memo, useId, useMemo, useRef, useLayoutEffect } from 'react';
import { Button } from '@/components/ui/Button';
import {
  binSeries,
  formatDistance,
  frameNear,
  level,
  timeFraction,
  type MarkerRow,
} from './series';

// One ordered ramp for every row. Reserve the darkest solid for exact zero.
const ramp = [
  'fill-slate-800',
  'fill-indigo-900',
  'fill-blue-800',
  'fill-sky-700',
  'fill-cyan-600',
  'fill-teal-400',
  'fill-lime-300',
  'fill-yellow-100',
];

interface Display {
  clock: number[];
  ceiling: number;
  statistic: 'maximum' | 'rms';
  size: number;
}

type BandProps = Display & { row: MarkerRow };

const Band = memo(function Band({ clock, ceiling, statistic, size, row }: BandProps) {
  const id = useId();
  const bins = useMemo(() => binSeries(clock, row.values, size), [clock, row, size]);
  const paths = Array.from({ length: ramp.length + 3 }, () => '');
  bins.forEach((bin, x) => {
    const color = level(bin[statistic], ceiling);
    const bucket = color ?? (bin.count ? ramp.length : ramp.length + 1);
    paths[bucket] += 'M' + x + ' 0h1v20h-1Z';
    if (bin.observed && bin.observed < bin.count) paths[ramp.length + 2] += 'M' + x + ' 17h1v3h-1Z';
  });
  return (
    <svg
      className="w-full h-7 rounded"
      viewBox={'0 0 ' + size + ' 20'}
      preserveAspectRatio="none"
      shapeRendering="crispEdges"
      aria-hidden="true"
    >
      <defs>
        <pattern id={id} width="2" height="6" patternUnits="userSpaceOnUse">
          <rect width="2" height="6" className="fill-gray-700" />
          <path d="M-1 3L1 -3M0 6L2 0M1 9L3 3" className="stroke-gray-400" strokeWidth=".4" />
        </pattern>
      </defs>
      {paths.map(
        (path, i) =>
          path && (
            <path
              key={i}
              d={path}
              fill={i === ramp.length ? 'url(#' + id + ')' : undefined}
              className={
                ramp[i] ??
                (i === ramp.length + 1
                  ? 'fill-gray-950'
                  : i === ramp.length + 2
                    ? 'fill-orange-400'
                    : undefined)
              }
            />
          ),
      )}
    </svg>
  );
});

export function Legend({ ceiling }: { ceiling: number }) {
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-gray-300">
      {ceiling === 0 ? (
        <span>Solid slate · 0 mm</span>
      ) : (
        <>
          <span>0</span>
          <svg width="104" height="10" aria-hidden="true">
            {ramp.map((color, i) => (
              <rect key={color} x={13 * i} width="13" height="10" className={color} />
            ))}
          </svg>
          <span>{formatDistance(ceiling)} ceiling</span>
        </>
      )}
      <span>⁄⁄ Missing</span>
      <span className="border-b-2 border-orange-400">Partial</span>
      <span>Black · no frame</span>
    </div>
  );
}

interface GridProps extends Display {
  rows: MarkerRow[];
  active: number;
  frame: number;
  onPick: (index: number, frame: number) => void;
}

export function HeatGrid({ rows, active, frame, onPick, ...display }: GridProps) {
  const { clock } = display;
  const list = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const container = list.current;
    const item = container?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (container && item) {
      const offset = item.getBoundingClientRect().top - container.getBoundingClientRect().top;
      if (offset < 0 || offset + item.offsetHeight > container.clientHeight)
        container.scrollTop += offset - (container.clientHeight - item.offsetHeight) / 2;
    }
  }, [active, rows]);
  const position = timeFraction(clock, clock[frame]) * 100;
  return (
    <div className="space-y-1">
      <div className="flex justify-between pl-28 pr-1 @md:pr-[4.5rem] text-xs text-gray-300 tabular-nums">
        <span>{clock[0].toFixed(3)} s</span>
        {clock.length > 1 && <span>{clock[clock.length - 1].toFixed(3)} s</span>}
      </div>
      <div ref={list} className="max-h-80 overflow-y-auto overscroll-contain">
        {rows.map((row) => {
          const current = row.values[frame];
          const label = formatDistance(current);
          return (
            <Button
              key={row.index}
              variant={row.index === active ? 'secondary' : 'ghost'}
              size="sm"
              className="w-full !px-1 gap-1 !justify-start focus-visible:ring-inset"
              aria-pressed={active === row.index}
              aria-label={
                'Select ' +
                row.name +
                ', ' +
                (current === null ? 'unobserved' : label) +
                ', ' +
                row.observed +
                ' of ' +
                clock.length +
                ' recorded'
              }
              title={row.name + ' · ' + row.observed + ' of ' + clock.length + ' observed'}
              onClick={(event) => {
                const track = event.currentTarget.querySelector('svg')?.getBoundingClientRect();
                if (
                  !event.detail ||
                  !track ||
                  event.clientX < track.left ||
                  event.clientX > track.right ||
                  !track.width
                ) {
                  onPick(row.index, frame);
                  return;
                }
                const ratio = (event.clientX - track.left) / track.width;
                const time = clock[0] + ratio * (clock[clock.length - 1] - clock[0]);
                onPick(row.index, frameNear(clock, time));
              }}
            >
              <span className="w-[6.5rem] shrink-0 text-left">
                <span className="block truncate">{row.name}</span>
                <span className="block text-gray-400 text-[11px] tabular-nums">
                  <span className="hidden @md:inline">
                    {row.observed}/{clock.length}
                  </span>
                  <span className="@md:hidden">{label}</span>
                </span>
              </span>
              <span className="min-w-0 flex-1 relative">
                <Band row={row} {...display} />
                <span
                  className="absolute top-0 bottom-0 w-0.5 bg-white ring-1 ring-black"
                  style={{ left: 'clamp(0px, ' + position + '%, 100% - 2px)' }}
                />
              </span>
              <span className="hidden @md:block w-16 text-right tabular-nums break-all">
                {label}
              </span>
            </Button>
          );
        })}
      </div>
    </div>
  );
}
