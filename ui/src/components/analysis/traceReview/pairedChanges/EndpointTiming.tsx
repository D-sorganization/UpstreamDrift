import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { Clip } from '../traceSamples';
import { signed } from './paired';
import { sensitivity, type Check } from './sensitivity';

type Props = {
  example: Clip;
  trials: { clip: Clip }[];
  channel: string;
  from: string;
  to: string;
  selected: number;
  onSelect: (index: number) => void;
};
type Range = Check['example'];

function clock(ms: number[] | null) {
  return ms ? ms.map((t) => signed(t, 'ms')).join(' to ') : 'Unavailable';
}

function bounds(data: Check) {
  const values = [data.example, ...data.rows].flatMap((row) =>
    row.low === null || row.high === null ? [] : [row.low, row.high],
  );
  const min = Math.min(...values),
    max = Math.max(...values);
  if (!Number.isFinite(max - min)) return null;
  return { min, max, x: (n: number) => (max === min ? 150 : 8 + 284 * ((n - min) / (max - min))) };
}

function RangeLine({
  row,
  example,
  scale,
}: {
  row: Range;
  example: Range;
  scale: ReturnType<typeof bounds>;
}) {
  if (!scale || row.low === null || row.high === null || row.nominal === null) return null;
  const { x } = scale;
  const color = row === example ? '#ffca75' : '#69e6da';
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 300 20"
      className="block w-full"
      preserveAspectRatio="none"
      height={22}
    >
      <path d="M8 10H292" stroke="#567184" />
      {!example.reason && example.low !== null && example.high !== null && (
        <rect
          x={x(example.low) - 1}
          width={x(example.high) - x(example.low) + 2}
          y={1}
          height={18}
          fill="#ffca75"
          opacity={0.28}
        />
      )}
      <line
        x1={x(row.low)}
        y1={10}
        x2={x(row.high)}
        y2={10}
        strokeWidth={4}
        stroke={color}
        strokeDasharray={row.reason ? '4 3' : undefined}
      />
      <path d={`M${x(row.low)} 4v12M${x(row.high)} 4v12`} stroke={color} strokeWidth={2} />
      <path d={`M${x(row.nominal)} 3l5 7-5 7-5-7Z`} fill={color} stroke="#102435" />
    </svg>
  );
}

function RangeReadings({ row, unit, total }: { row: Range; unit: string; total: number }) {
  return (
    <span className="block text-xs">
      {row.low !== null && row.high !== null && row.nominal !== null && (
        <span>
          {signed(row.low, unit)} to {signed(row.high, unit)} · Recorded {signed(row.nominal, unit)}{' '}
          ·{' '}
        </span>
      )}
      {row.valid}/{total} pairs {row.reason && '· ' + row.reason}
    </span>
  );
}

function SessionRanges({ example, trials, channel, from, to, selected, onSelect }: Props) {
  const [radius, setRadius] = useState(1);
  const data = useMemo(
    () =>
      sensitivity(
        example,
        trials.map((t) => t.clip),
        channel,
        from,
        to,
        radius,
      ),
    [example, trials, channel, from, to, radius],
  );
  const unit = example.channels.get(channel)!.unit;
  const scale = bounds(data);
  const selectedRow = data.rows[selected];
  const ref = data.example;
  return (
    <section
      aria-label="Endpoint Timing"
      className="mx-auto mt-2 max-w-xl space-y-3 rounded-lg bg-[#102435] p-3 text-sm text-white tabular-nums"
    >
      <label className="block">
        Shift Each Event
        <Select
          className="block w-full"
          value={String(radius)}
          onChange={(e) => setRadius(Number(e.target.value))}
        >
          {[1, 2, 3].map((n) => (
            <option key={n} value={n}>
              ±{n} {n === 1 ? 'sample' : 'samples'}
            </option>
          ))}
        </Select>
      </label>
      <p>
        Each diamond marks a recorded change. The bars span all usable changes when either endpoint
        moves. Shading shows the full reference range.
      </p>
      <p className="text-xs">
        Above and below require complete ranges separated at the precision shown. Dashed bars show
        partial coverage. Timing shifts do not measure statistical confidence.
      </p>
      <p role="status" className="font-semibold">
        {['Above', 'Overlap', 'Below', 'Incomplete']
          .map((label) => label + ' ' + data.rows.filter((row) => row.label === label).length)
          .join(' · ')}
      </p>
      <div aria-live="polite" className="text-xs">
        <p>
          Reference start {clock(ref.startMs)} · End {clock(ref.endMs)}
        </p>
        <p>
          Swing {selected + 1} start {clock(selectedRow.startMs)} · End {clock(selectedRow.endMs)}
        </p>
      </div>
      {scale && (
        <div className="flex justify-between gap-2 text-xs">
          <span>{signed(scale.min, unit)}</span>
          <span>{signed(scale.max, unit)}</span>
        </div>
      )}
      <div className="px-2 text-[#ffca75]">
        <strong>Reference</strong>
        <RangeLine row={ref} example={ref} scale={scale} />
        <RangeReadings row={ref} unit={unit} total={data.total} />
      </div>
      {ref.reason && <p>Reference incomplete. No directional comparisons are available.</p>}
      {data.rows.map((row, i) => (
        <button
          key={i}
          type="button"
          aria-pressed={i === selected}
          onClick={() => onSelect(i)}
          className="block min-h-11 w-full rounded-lg border border-[#48667a] p-2 text-left aria-pressed:border-[#69e6da] aria-pressed:bg-[#153d48] focus-visible:outline-2"
        >
          <span className="flex flex-wrap justify-between gap-1">
            <strong>Swing {i + 1}</strong>
            <span>{row.label}</span>
          </span>
          <RangeLine row={row} example={ref} scale={scale} />
          <RangeReadings row={row} unit={unit} total={data.total} />
        </button>
      ))}
    </section>
  );
}

export function EndpointTiming(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Check Endpoint Timing
      </Button>
      {open && <SessionRanges {...props} />}
    </div>
  );
}
