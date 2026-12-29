import { useState } from 'react';
import type { Clip } from '../traceSamples';
import { assess, type Plan } from './range';

function time(ms: number | null) {
  if (ms === null) return '—';
  if (ms === 0) return '0 ms';
  const sign = ms < 0 ? '−' : '+';
  return sign + Number(Math.abs(ms).toPrecision(4)) + ' ms';
}

export function RangeChart({ clip, plan }: { clip: Clip; plan: Plan }) {
  const [full, setFull] = useState(false);
  const { rows, summary } = assess(clip, plan);
  const { lower, upper, unit } = plan;
  function display(value: number) {
    if (full || value === lower || value === upper) return value;
    const rounded = Number(value.toPrecision(5));
    // Do not move a displayed reading onto or across either threshold.
    if (
      !Number.isFinite(rounded) ||
      [lower, upper].some((edge) => Math.sign(value - edge) !== Math.sign(rounded - edge))
    )
      return value;
    return rounded;
  }
  const values = rows.flatMap((row) => (row.value === null ? [] : [row.value]));
  const min = Math.min(lower, ...values);
  const max = Math.max(upper, ...values);
  // Avoid overflow when a reading and a bound are on opposite numeric extremes.
  const scale = Number.isFinite(max - min) ? 1 : 2;
  const position = (n: number) => 100 * ((n / scale - min / scale) / (max / scale - min / scale));
  const from = position(lower);
  const to = position(upper);
  return (
    <section
      aria-label="Range Check"
      className="@container -mx-2 rounded-lg border border-token-border bg-surface p-2 tabular-nums sm:mx-0 sm:p-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-1">
        <span className="font-semibold" role="status">
          {summary}
        </span>
        <span>
          {lower} to {upper} {unit} · inclusive
        </span>
      </div>
      <p className="mt-1 text-xs">
        The shaded band is your range. Each dot is one recorded sample. Indices start at zero.
      </p>
      <label className="flex min-h-11 items-center gap-2">
        <input type="checkbox" checked={full} onChange={(e) => setFull(e.currentTarget.checked)} />
        Full Precision
      </label>
      <div className="mt-3 flex justify-between gap-2 text-xs text-token-muted" aria-hidden="true">
        <span>
          {display(min)} {unit}
        </span>
        <span>
          {display(max)} {unit}
        </span>
      </div>
      <ol>
        {rows.map(({ index, ms, value, offset, status }) => (
          <li
            key={offset}
            className={
              'space-y-1 border-b border-token-border py-2 ' + (offset === 0 ? 'font-bold' : '')
            }
          >
            <div className="grid grid-cols-2 items-center gap-x-1 gap-y-1 text-xs @min-[26rem]:grid-cols-4 @min-[26rem]:text-sm">
              <span>
                {offset === 0 ? 'Event' : offset > 0 ? '+' + offset : offset}
                {index !== null ? ' · #' + index : ''}
              </span>
              <span className="text-right @min-[26rem]:text-left">{time(ms)}</span>
              {value === null ? (
                <span>—</span>
              ) : (
                <span className="@min-[26rem]:text-right">
                  {display(value)} {unit}
                </span>
              )}
              <span className="text-right">{status}</span>
            </div>
            <div aria-hidden="true" className="relative mx-1.5 h-4">
              <span className="absolute inset-x-0 top-1/2 border-t border-token-border" />
              <span
                className="absolute inset-y-0 border-x border-primary bg-primary/25"
                style={{ left: from + '%', width: to - from + '%' }}
              />
              {value !== null && (
                <span
                  className={
                    'absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 border-2 border-current bg-token-text ' +
                    (offset === 0 ? 'rotate-45' : 'rounded-full')
                  }
                  style={{ left: position(value) + '%' }}
                />
              )}
            </div>
          </li>
        ))}
      </ol>
      <p className="mt-2 text-xs text-token-muted">
        The diamond marks the event when present. Rows use adjacent samples. Their time gaps can
        differ. This check says nothing about motion between samples.
      </p>
    </section>
  );
}
