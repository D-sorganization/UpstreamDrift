import { reading, type distribution } from './distribution';

type Result = ReturnType<typeof distribution>;

export function EventStrip({ result, unit }: { result: Result; unit: string }) {
  const { summary, rows, value, contributors } = result;
  if (!summary) return <p>At least three golfers need usable readings to show a distribution.</p>;
  const points = rows.flatMap((row) => row.value === null ? [] : [row.value]);
  const all = value === null ? points : [...points, value];
  const min = Math.min(...all);
  const max = Math.max(...all);
  if (!Number.isFinite(max - min)) return <p role="alert">Unsupported value range</p>;
  const x = (n: number) => min === max ? 225 : 14 + (n - min) / (max - min) * 422;
  const label = (n: number) => reading(n, unit);
  return (
    <figure className="mx-auto max-w-2xl space-y-2 rounded-lg bg-[#102435] p-3 text-white tabular-nums">
      <figcaption className="flex flex-wrap justify-between gap-2">
        <strong>Group median {label(summary.median)}</strong>
        <span>Middle half {label(summary.low)} to {label(summary.high)}</span>
      </figcaption>
      <svg viewBox="0 0 450 110" className="block w-full"
        role="img" aria-label="Individual medians with group middle half and player reading">
        <path d="M14 57H436" stroke="#7297ad" />
        <rect x={x(summary.low)} width={x(summary.high) - x(summary.low)}
          y={32} height={50} fill="#2b6369" rx={5} />
        <path d={`M${x(summary.median)} 26v62`} stroke="#eafdf8" strokeWidth={3} />
        {rows.map(({ id, value: n }) => n !== null &&
          <circle key={id} cx={x(n)} cy={41 + (id % 5) * 8} r={5}
            fill="#64ede0" stroke="#0b2335" />)}
        {value !== null && <path d={`M${x(value)} 5l8 9-8 9-8-9Z`} fill="#ffc76c" />}
      </svg>
      <div className="flex justify-between gap-2 text-xs">
        <span>{label(min)}</span><span>{label(max)}</span>
      </div>
      <p>◆ Player {value === null ? 'unavailable' : label(value)} · ● One median per golfer</p>
      <p className="text-xs">Horizontal position shows value. Dots can overlap.
        Shading marks the middle half of these {contributors} golfers, interpolated
        between their medians. It carries no performance grade.</p>
    </figure>
  );
}
