import { useMemo } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { sample, stepTime, type Clip } from '../traceSamples';
import { fmt, suffix } from '../traceDisplay';
import { buildChart, pairRows, position, time, type Pair, type Pairing } from './model';
import { Diagram } from './Diagram';

export interface Comparison {
  a: Clip;
  b: Clip;
  event: string;
  channels: string[];
  channel: string;
  pairing: Pairing;
  setPairing: (next: Pairing) => void;
}

type Props = Comparison & {
  colors: string[];
  span: number;
  cursor: number;
  seek: (ms: number) => void;
};
const MAX_ROWS = 12000;
const AT_END = 'aria-disabled:cursor-not-allowed aria-disabled:opacity-50';

function Panel({
  a,
  b,
  event,
  channel,
  options,
  second,
  colors,
  span,
  cursor,
  seek,
  pairing,
  setPairing,
}: Props & { options: string[]; second: string }) {
  const { direction, equal, step } = pairing;
  const change = (patch: Partial<Pairing>) => setPairing({ ...pairing, ...patch });
  const x = a.channels.get(channel)!;
  const y = a.channels.get(second)!;
  const same = x.unit === y.unit;
  const rows = useMemo(
    () => pairRows(a, b, event, channel, second, span),
    [a, b, event, channel, second, span],
  );
  const dense = rows.some((line) => line.length > MAX_ROWS);
  const chart = useMemo(
    () => (dense ? null : buildChart(rows, step, same && equal)),
    [dense, rows, step, same, equal],
  );
  const current = rows.map((line) => sample(line, cursor) as Pair | null);
  const dots = current.map((p) =>
    !p || !chart || p.value === null || p.other === null
      ? null
      : { x: position(chart.x, p.value), y: 100 - position(chart.y, p.other) },
  );
  const previous = stepTime(rows[0], cursor, -1);
  const next = stepTime(rows[0], cursor, 1);
  const horizontal = x.label + suffix(x.unit);
  const vertical = y.label + suffix(y.unit);
  return (
    <section
      aria-label="Channel Coordination"
      className="mt-3 space-y-3 [&_button]:min-h-11 [&_select]:min-h-11"
    >
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex min-w-0 flex-auto flex-col gap-1">
          Vertical Channel
          <Select
            aria-label="Vertical Channel"
            value={second}
            onChange={(e) => change({ second: e.target.value })}
          >
            {options.map((key) => (
              <option key={key} value={key}>
                {a.channels.get(key)!.label}
              </option>
            ))}
          </Select>
        </label>
        <label className="flex flex-col gap-1">
          Connect Steps Up To
          <Select
            aria-label="Connect Steps Up To"
            value={step}
            onChange={(e) => change({ step: +e.target.value })}
          >
            {[5, 10, 20, 50, 100].map((ms) => (
              <option key={ms} value={ms}>
                {ms} ms
              </option>
            ))}
          </Select>
        </label>
        <label className="flex min-h-11 items-center gap-2">
          <input type="checkbox" checked={direction} onChange={() => change({ direction: !direction })} />
          Show Direction
        </label>
        {same && (
          <label className="flex min-h-11 items-center gap-2">
            <input type="checkbox" checked={equal} onChange={() => change({ equal: !equal })} />
            Equal Axis Scales
          </label>
        )}
      </div>
      <p className="text-xs">
        {y.definition} · {y.frame}
      </p>
      {!chart ? (
        <p role="status">
          {dense
            ? 'Choose a shorter window to show up to 12,000 samples per clip.'
            : 'No plottable pairs in this window.'}
        </p>
      ) : (
        <div className="grid items-center gap-4 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
          <div className="mx-auto w-full min-w-0 max-w-md space-y-2">
            <p>Y · {vertical}</p>
            <Diagram
              chart={chart}
              direction={direction}
              dots={dots}
              colors={colors}
              cursor={cursor}
              seek={seek}
              label={`X: ${horizontal}. Y: ${vertical}. Reference solid, player dashed.`}
            />
            <p className="text-center">X · {horizontal}</p>
          </div>
          <div className="min-w-0 space-y-3">
            <p className="font-semibold">From event · {time(cursor)}</p>
            {current.map((p, i) => (
              <div key={i} className="space-y-1 border-t border-[#40576b] pt-2">
                <div className="font-semibold" style={{ color: colors[i] }}>
                  {i ? 'B' : 'A'} · {p ? `Sample ${p.index + 1} · ${time(p.ms)}` : 'Outside Clip'}
                </div>
                {p && (
                  <div>
                    X {p.value === null ? 'Gap' : fmt(p.value) + suffix(x.unit)} · Y{' '}
                    {p.other === null ? 'Gap' : fmt(p.other) + suffix(y.unit)}
                  </div>
                )}
                <p className="text-xs">
                  {i ? 'Dashed' : 'Solid'} · {chart.lines[i].samples.length} of {rows[i].length}{' '}
                  pairs
                </p>
              </div>
            ))}
            <div className="flex flex-wrap gap-2">
              {/* Stay focusable at either end so that the keyboard keeps its place. */}
              <Button
                variant="secondary"
                className={AT_END}
                aria-disabled={previous === cursor}
                onClick={() => seek(previous)}
              >
                Previous A Sample
              </Button>
              <Button
                variant="secondary"
                className={AT_END}
                aria-disabled={next === cursor}
                onClick={() => seek(next)}
              >
                Next A Sample
              </Button>
              <Button variant="secondary" onClick={() => seek(0)}>
                Return to Event
              </Button>
            </div>
            <p className="text-xs">
              Tap near a path to select a recorded pair. Rings mark the event. The circle and square
              show A and B at their own nearest times. Gaps and long steps break the path.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

export function Coordination(props: Props) {
  const { pairing, setPairing } = props;
  const options = props.channels.filter((key) => key !== props.channel);
  if (!options.length) return null;
  const second = options.find((key) => key === pairing.second) ?? options[0];
  return (
    <div className="mt-4 border-t border-[#40576b] pt-3">
      <Button
        variant="secondary"
        aria-expanded={pairing.open}
        onClick={() => setPairing({ ...pairing, open: !pairing.open })}
      >
        Plot Two Channels
      </Button>
      {pairing.open && <Panel {...props} options={options} second={second} />}
    </div>
  );
}
