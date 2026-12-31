import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { fmt, suffix } from '../traceDisplay';
import type { Point } from '../traceSamples';
import { measureBands, type Band, type Edge } from './model';

interface Props {
  lines: Point[][];
  span: number;
  unit: string;
  colors: string[];
}

const names = ['A', 'B'];
const time = (ms: number) => fmt(ms).replace(/^-/, '−') + ' ms';
const reason = {
  missing: 'Missing reading',
  end: 'Recording ends',
  window: 'Window ends',
  interval: 'Sample interval exceeds limit',
};

function edgeText(edge: Edge) {
  if (edge.stop === 'below') return 'Next lower sample at ' + time(edge.outside!);
  return reason[edge.stop];
}

function inspect(line: Point[], span: number, interval: number) {
  try {
    return { bands: measureBands(line, span, interval) };
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return { error: error.message };
  }
}

function Track({
  row,
  extent,
  color,
  player,
}: {
  row: Band;
  extent: number;
  color: string;
  player: boolean;
}) {
  const x = (ms: number) => 150 + (ms / extent) * 144;
  const left = x(row.before.inside);
  const right = x(row.after.inside);
  return (
    <svg aria-hidden="true" viewBox="0 0 300 20" preserveAspectRatio="none" className="h-6 w-full">
      <path d="M6 10H294" stroke="currentColor" opacity={0.25} />
      <path d="M150 0V20" stroke="currentColor" />
      {[row.before, row.after].map(
        ({ inside, outside }, i) =>
          outside !== null && (
            <path
              key={i}
              d={`M${x(inside)} 10H${x(outside)}m0 -5v10`}
              stroke={color}
              strokeWidth="2"
              strokeDasharray="3 2"
            />
          ),
      )}
      <path d={`M${left} 10H${right}`} stroke={color} strokeWidth="6" />
      {[left, right].map((cx, i) =>
        player ? (
          <rect key={i} x={cx - 4} y="6" width="8" height="8" fill={color} />
        ) : (
          <circle key={i} cx={cx} cy="10" r="4" fill={color} />
        ),
      )}
    </svg>
  );
}

function Profile({ lines, colors, span, unit }: Props) {
  const [interval, setIntervalMs] = useState(10);
  const [index, setIndex] = useState(2);
  const results = useMemo(
    () => lines.map((line) => inspect(line, span, interval)),
    [lines, span, interval],
  );
  const rows = results.flatMap(({ bands }) => bands ?? []);
  const extent = Math.max(
    1,
    ...rows.flatMap(({ before, after }) => [
      -(before.outside ?? before.inside),
      after.outside ?? after.inside,
    ]),
  );
  const options = results.find((result) => result.bands)?.bands;
  return (
    <div className="mt-3 space-y-3">
      <p>
        Choose a fraction of each event reading. Use a marked peak to study peak width. Other events
        can have higher readings nearby.
      </p>
      <label className="flex flex-wrap items-center gap-2">
        Maximum Interval
        <Select
          aria-label="Maximum Interval"
          value={interval}
          onChange={(e) => setIntervalMs(Number(e.target.value))}
        >
          {[2, 5, 10, 20, 40, 50, 100].map((n) => (
            <option key={n} value={n}>
              {n} ms
            </option>
          ))}
        </Select>
      </label>
      <div className="flex flex-wrap gap-2">
        {options?.map(({ percent }, i) => (
          <Button
            key={percent}
            variant={i === index ? 'primary' : 'secondary'}
            aria-label={`Inspect ${percent}%`}
            aria-pressed={index === i}
            onClick={() => setIndex(i)}
          >
            {percent}%
          </Button>
        ))}
      </div>
      <div
        aria-live="polite"
        className="space-y-3 rounded-lg bg-[#101b2b] p-3 text-white tabular-nums"
      >
        {options && (
          <div className="flex justify-between gap-1 text-xs">
            <span>{time(-extent)}</span>
            <strong>Event</strong>
            <span>{time(extent)}</span>
          </div>
        )}
        {results.map(({ bands, error }, i) => {
          const row = bands?.[index];
          if (!row)
            return (
              <p key={i}>
                {names[i]} · {error}
              </p>
            );
          return (
            <div key={i}>
              <Track row={row} extent={extent} color={colors[i]} player={i === 1} />
              <div className="flex flex-wrap justify-between gap-x-2">
                <strong style={{ color: colors[i] }}>
                  {names[i]} · {fmt(row.cutoff)}
                  {suffix(unit)}
                </strong>
                <span>
                  {row.duration === null
                    ? 'One sample · span unresolved'
                    : row.count + ' samples · ' + time(row.duration)}
                </span>
              </div>
              <p>
                From {time(row.before.inside)} to {time(row.after.inside)}
              </p>
              <div className="text-xs">Earlier · {edgeText(row.before)}</div>
              <div className="text-xs">Later · {edgeText(row.after)}</div>
            </div>
          );
        })}
      </div>
      <p className="text-xs">
        Solid spans join consecutive samples at or above the threshold. Dashes reach the adjacent
        lower reading where available. Crossing times and behavior between samples are unknown. The
        plot window limits the search.
      </p>
    </div>
  );
}

export function EventBands(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <section aria-label="Event Bands">
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Event Bands
      </Button>
      {open && <Profile {...props} />}
    </section>
  );
}
