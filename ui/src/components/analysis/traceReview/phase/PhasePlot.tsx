import { useState, type ReactNode } from 'react';
import { fmt, suffix } from '../traceDisplay';
import type { Comparison, Observation } from './checkpoints';

const time = (n: number) => `${Number(n.toFixed(2))} ms`;

function Reading({ point, unit }: { point: Observation | null; unit: string }) {
  if (!point) return <p>No sample in tolerance</p>;
  const { value, index, ms, actual } = point;
  return <>
    <strong>{value === null ? `Gap at sample ${index}` : fmt(value) + suffix(unit)}</strong>
    <p className="text-xs">{time(ms)} · {fmt(actual)}% · #{index}</p>
  </>;
}

/** One vertical pair per checkpoint. The open circle leaves an equal diamond visible. */
function Pairs({ rows, selected, colors, children }: {
  rows: Comparison[];
  selected: number;
  colors: string[];
  children: ReactNode;
}) {
  const values = rows.flatMap(({ a, b }) => [a?.value, b?.value]).filter(v => v != null);
  if (!values.length) return <><p>No measured values at these checkpoints.</p>{children}</>;
  const low = Math.min(...values), high = Math.max(...values);
  const top = (value: number) => {
    if (high === low) return 50;
    const span = high - low;
    const ratio = Number.isFinite(span) ? (value - low) / span :
      (value / 2 - low / 2) / (high / 2 - low / 2);
    return 100 * (1 - ratio);
  };
  return <div className="grid grid-cols-[auto_1fr] gap-3 text-xs">
    <div className="flex flex-col justify-between text-right" aria-hidden="true">
      {low === high ? <span className="my-auto">{fmt(low)}</span> :
        <><span>{fmt(high)}</span><span>{fmt(low)}</span></>}
    </div>
    <div className="relative mx-2 my-2 h-40 border-y border-[#43566d]" role="img"
      aria-label="Measurements by phase. A circles and B diamonds. Use Checkpoint for exact values.">
      {rows.map(({ a, b, percent }, i) => {
        const first = a?.value == null ? null : top(a.value);
        const second = b?.value == null ? null : top(b.value);
        return <div key={percent} className="absolute inset-y-0 w-px"
          style={{ left: percent + '%', background: i === selected ? 'white' : '#304359' }}>
          {first !== null && second !== null && <span className="absolute w-px bg-[#aec1d6]"
            style={{ top: Math.min(first, second) + '%', height: Math.abs(first - second) + '%' }} />}
          {first !== null && <span className="absolute size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2"
            style={{ top: first + '%', borderColor: colors[0] }} />}
          {second !== null && <span className="absolute size-1.5 -translate-x-1/2 -translate-y-1/2 rotate-45"
            style={{ top: second + '%', background: colors[1] }} />}
        </div>;
      })}
    </div>
    <div className="col-start-2 flex justify-between"><span>0%</span><span>50%</span><span>100%</span></div>
    <div className="col-start-2 min-w-0">{children}</div>
  </div>;
}

type Props = { rows: Comparison[]; durations: number[]; label: string; unit: string; colors: string[] };

export function PhasePlot({ rows, durations, label, unit, colors }: Props) {
  const [index, select] = useState(Math.floor(rows.length / 2));
  const row = rows[index];
  const delta = row.delta;
  const paired = rows.filter(r => r.a?.value != null && r.b?.value != null).length;
  const duration = durations[1] - durations[0];
  return <div className="space-y-3 rounded-lg bg-[#101c2b] p-3 text-white tabular-nums">
    <div className="flex flex-wrap justify-between gap-2">
      <strong>{label} ({unit === '1' ? 'Unitless' : unit})</strong>
      <span>{paired} of {rows.length} paired</span>
    </div>
    <div className="space-y-1">
      {durations.map((ms, i) => <div key={i} className="flex items-center gap-2 text-xs">
        <span className="min-w-20">{i ? 'B' : 'A'} · {time(ms)}</span>
        <div className="flex-1"><div className="h-1.5 rounded-full"
          style={{ background: colors[i], width: 100 * (ms / Math.max(...durations)) + '%' }} /></div>
      </div>)}
      <p className="text-xs">Duration B − A · {duration > 0.005 ? '+' : ''}{time(duration)}</p>
    </div>
    <Pairs rows={rows} selected={index} colors={colors}>
      <input type="range" aria-label="Checkpoint" aria-valuetext={row.percent + '% of phase'}
        className="min-h-11 w-full min-w-0 accent-white" min={0} max={rows.length - 1}
        value={index} onChange={e => select(Number(e.target.value))} />
    </Pairs>
    <div className="flex flex-wrap justify-between gap-2">
      <strong>{row.percent}% of phase</strong>
      <span>B − A · {delta === null ? '—' : (delta > 0 ? '+' : '') + fmt(delta) + suffix(unit)}</span>
    </div>
    <div className="grid grid-cols-2 gap-3">
      {[row.a, row.b].map((point, i) => <div key={i}>
        <p style={{ color: colors[i] }}>{i ? 'B · Diamond' : 'A · Circle'}</p>
        <Reading point={point} unit={unit} />
      </div>)}
    </div>
  </div>;
}
