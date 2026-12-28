import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { saveBlob } from '@/utils/saveBlob';
import { prepare, scenarios, type Reading } from './timingScenarios';
import type { Point } from './traceSamples';

interface Props {
  lines: Point[][];
  cursor: number;
  label: string;
  unit: string;
  event: string;
  channel: string;
  colors: string[];
  previous: number;
  next: number;
  seek: (ms: number) => void;
}
const signed = (v: number) => (v > 0 ? '+' : '') + Number(v.toPrecision(5));
const formatted = (v: number | null) => (v === null ? '—' : signed(v));
const time = (v: number) => Number(v.toFixed(4)) + ' ms';

function Observation({ name, reading: r }: { name: string; reading: Reading }) {
  return (
    <div className="min-w-0 break-words">
      <strong>
        {name} · {signed(r.shift)}
      </strong>
      {r.anchorMs !== null && (
        <p>
          Event #{r.anchorIndex} ({time(r.anchorMs)})
        </p>
      )}
      {r.actualMs !== null && (
        <p>
          Read #{r.index} ({time(r.actualMs)})
        </p>
      )}
      <p>{r.reason ?? 'Value ' + Number(r.value!.toPrecision(6))}</p>
    </div>
  );
}

function Shifts({
  lines,
  cursor,
  label,
  unit,
  event,
  channel,
  colors,
  previous,
  next,
  seek,
}: Props) {
  const [radius, setRadius] = useState(1);
  const [[i, j], pick] = useState([0, 0]);
  const clocks = useMemo(() => {
    try {
      return [prepare(lines[0]), prepare(lines[1])] as const;
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      return error;
    }
  }, [lines]);
  if (clocks instanceof RangeError) return <p role="alert">{clocks.message}</p>;
  const grid = scenarios(clocks, cursor, radius);
  const clockGapsMs = clocks.map((c) => c.gapMs);
  const active = grid.cells[i + radius][j + radius];
  const extent = Math.max(Math.abs(grid.min ?? 0), Math.abs(grid.max ?? 0));
  const count = grid.shifts.length;
  const suffix = unit === '1' ? '' : ' ' + unit;
  function save() {
    const record = {
      event,
      channel,
      label,
      unit,
      cursorMs: cursor,
      radius,
      selected: { a: i, b: j },
      difference: 'B minus A',
      anchorMs: 'from original event',
      actualMs: 'from shifted event',
      indexBase: 0,
      clockGapsMs,
      ...grid,
    };
    saveBlob(
      new Blob([JSON.stringify(record, null, 2)], { type: 'application/json' }),
      'event-timing.json',
    );
  }
  return (
    <div className="mt-3 space-y-3 text-xs">
      <h5 className="font-semibold text-sm">Move each event by a few samples</h5>
      <div className="flex flex-wrap gap-1">
        {[1, 2, 3].map((n) => (
          <Button
            key={n}
            size="sm"
            variant={radius === n ? 'primary' : 'secondary'}
            aria-pressed={radius === n}
            onClick={() => {
              setRadius(n);
              pick([0, 0]);
            }}
          >
            ±{n} {n === 1 ? 'sample' : 'samples'}
          </Button>
        ))}
      </div>
      <p>
        Rows shift A. Columns shift B. A positive shift moves the event later. Each cell compares B
        − A at {time(cursor)} from the shifted events.
      </p>
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <strong className="text-sm">{grid.direction}</strong>
        <span>
          {grid.count} of {count * count} pairs
        </span>
        {grid.count > 0 && (
          <span>
            {formatted(grid.min)} to {formatted(grid.max)}
            {suffix}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="sm"
          variant="secondary"
          aria-label="Previous A sample"
          disabled={previous === cursor}
          disabledReason="First A sample"
          onClick={() => seek(previous)}
        >
          −1 A
        </Button>
        <Button
          size="sm"
          variant="secondary"
          aria-label="Next A sample"
          disabled={next === cursor}
          disabledReason="Last A sample"
          onClick={() => seek(next)}
        >
          +1 A
        </Button>
        <Button
          size="sm"
          variant="secondary"
          aria-label="Reset timing cursor"
          onClick={() => seek(0)}
        >
          Zero
        </Button>
        <strong>{time(cursor)}</strong>
      </div>
      <div className="max-w-xl">
        <table
          className="w-full table-fixed border-separate border-spacing-0.5 text-center"
          aria-label="Event shifts in samples"
        >
          <thead>
            <tr>
              <th scope="col">A/B</th>
              {grid.shifts.map((b) => (
                <th key={b} scope="col">
                  {signed(b)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {grid.cells.map((row, k) => (
              <tr key={k}>
                <th scope="row">{signed(grid.shifts[k])}</th>
                {row.map((c, l) => {
                  const { delta, a, b } = c;
                  const title =
                    'A ' +
                    signed(a.shift) +
                    ', B ' +
                    signed(b.shift) +
                    ', ' +
                    (delta === null ? 'unavailable' : formatted(delta) + suffix);
                  const fill =
                    delta === null || delta === 0 ? 'transparent' : colors[Number(delta > 0)];
                  return (
                    <td key={l}>
                      <button
                        type="button"
                        aria-pressed={active === c}
                        aria-label={title}
                        title={title}
                        className="relative min-h-10 w-full rounded border border-white/30 text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-white aria-pressed:ring-2 aria-pressed:ring-white"
                        onClick={() => pick([a.shift, b.shift])}
                      >
                        <span
                          aria-hidden="true"
                          className="absolute inset-0 rounded-sm"
                          style={{
                            backgroundColor: fill,
                            opacity: extent ? 0.18 + (0.26 * Math.abs(delta ?? 0)) / extent : 0,
                          }}
                        />
                        <span className="relative font-bold">
                          {delta === null ? '×' : delta > 0 ? '+' : delta === 0 ? '0' : '−'}
                        </span>
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div aria-live="polite" className="space-y-2">
        <div className="flex flex-wrap justify-between gap-1">
          <strong aria-label="Selected difference" className="text-base">
            B − A {formatted(active.delta)}
            {active.delta === null ? '' : suffix}
          </strong>
          <span>
            Original {formatted(grid.nominal)}
            {grid.nominal === null ? '' : suffix}
          </span>
        </div>
        <div className="flex flex-wrap gap-4">
          <Observation name="A" reading={active.a} />
          <Observation name="B" reading={active.b} />
        </div>
      </div>
      <p>
        Darker cells are closer to zero. × means unavailable. Event times are shifts from the
        original anchors. Read times use the new anchors. Indices start at zero.
      </p>
      <p>
        Uses both full recordings, skipping intervals longer than three median steps. This range
        describes the tested alignments only. It does not estimate probability or confirm contact.
      </p>
      <Button size="sm" variant="secondary" onClick={save}>
        Save timing grid
      </Button>
    </div>
  );
}
export function EventGrid(props: Props) {
  const [open, toggle] = useState(false);
  return (
    <div className="mt-3">
      <Button size="sm" variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        {open ? 'Hide event timing' : 'Check event timing'}
      </Button>
      {open && <Shifts {...props} />}
    </div>
  );
}
