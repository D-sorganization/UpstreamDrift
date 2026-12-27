import { reading } from '../referenceGroup/distribution';
import { signed, type Pair, type Study } from './paired';

interface Props {
  data: Study;
  selected: number;
  unit: string;
  start: string;
  end: string;
}

function Stroke({
  pair,
  color,
  example = false,
  y,
}: {
  pair: Pair;
  color: string;
  example?: boolean;
  y: (n: number) => number;
}) {
  return (
    <g stroke={color} strokeWidth={3} fill="#102435">
      <line
        x1={15}
        x2={305}
        y1={y(pair.start)}
        y2={y(pair.end)}
        strokeDasharray={example ? '7 5' : undefined}
      />
      {[pair.start, pair.end].map((value, i) => {
        const x = i ? 305 : 15;
        return example ? (
          <path key={i} d={`M${x} ${y(value) - 11}l11 11-11 11-11-11Z`} />
        ) : (
          <circle key={i} cx={x} cy={y(value)} r={5} fill={color} />
        );
      })}
    </g>
  );
}

function SlopeChart({ data, selected, unit, start, end }: Props) {
  const { example, rows } = data;
  const current = rows[selected];
  const values = [...rows, example].flatMap((row) =>
    row.change === null ? [] : [row.start, row.end],
  );
  if (!values.length) return <p>No complete pair to draw.</p>;
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (!Number.isFinite(max - min)) return <p role="alert">Unsupported plot range</p>;
  const y = (n: number) => (max === min ? 100 : 16 + ((max - n) / (max - min)) * 168);
  return (
    <div className="space-y-1">
      <div className="flex justify-between gap-2 font-medium">
        <span>{start}</span>
        <span>{end}</span>
      </div>
      <div className="grid grid-cols-[min(28%,6rem)_1fr] items-center gap-1">
        <div className="relative h-full text-xs text-slate-200">
          {(max === min ? [min] : [max, min]).map((value) => (
            <span
              key={value}
              className="absolute right-0 max-w-full -translate-y-1/2 text-right"
              style={{ top: y(value) / 2 + '%' }}
            >
              {reading(value, unit)}
            </span>
          ))}
        </div>
        <svg
          viewBox="0 0 320 200"
          className="block w-full"
          role="img"
          aria-label={`Paired readings from ${start} to ${end}, ${data.count} swings. Details below.`}
        >
          <path d="M15 16H305M15 184H305M15 100H305" stroke="#456177" strokeDasharray="3 4" />
          <path d="M15 16V184M305 16V184" stroke="#7494a9" />
          {rows.map(
            (row, i) =>
              row.change !== null &&
              i !== selected && (
                <line
                  key={i}
                  x1={15}
                  y1={y(row.start)}
                  x2={305}
                  y2={y(row.end)}
                  stroke="#b2c6d6"
                  strokeOpacity={0.55}
                  strokeWidth={1.6}
                />
              ),
          )}
          {example.change !== null && <Stroke pair={example} color="#ffca75" example y={y} />}
          {current.change !== null && <Stroke pair={current} color="#58edda" y={y} />}
        </svg>
      </div>
      <p className="text-xs">
        Grey lines show other swings. Lines connect measured endpoints only. Horizontal distance is
        the same for every swing.
      </p>
    </div>
  );
}

export function PairReading({
  label,
  row,
  unit,
}: {
  label: string;
  row: Study['example'];
  unit: string;
}) {
  if (row.change === null)
    return (
      <p>
        {label} · {row.reason}
      </p>
    );
  return (
    <div>
      <p className="font-semibold">
        {label} · {signed(row.change, unit)}
      </p>
      <p className="text-sm">
        {reading(row.start, unit)} → {reading(row.end, unit)} · {reading(row.duration, 'ms')}
      </p>
      <p className="text-xs">
        Sample indices {row.first} → {row.last}
      </p>
    </div>
  );
}

export function PairPlot(props: Props) {
  const { data, selected, unit } = props;
  const { summary, example, rows } = data;
  return (
    <figure className="mx-auto max-w-xl space-y-3 rounded-lg bg-[#102435] p-3 text-white tabular-nums">
      <figcaption>
        {summary ? (
          <>
            <strong className="text-base">Median change {signed(summary.median, unit)}</strong>
            <p>
              Middle half {signed(summary.low, unit)} to {signed(summary.high, unit)}
            </p>
          </>
        ) : (
          'Three complete session pairs are needed for a median.'
        )}
      </figcaption>
      <SlopeChart {...props} />
      <div className="grid gap-3 sm:grid-cols-2" aria-live="polite">
        <div className="text-[#58edda]">
          <PairReading label={`● Swing ${selected + 1}`} row={rows[selected]} unit={unit} />
        </div>
        <div className="text-[#ffca75]">
          <PairReading label="◇ Reference" row={example} unit={unit} />
        </div>
      </div>
    </figure>
  );
}
