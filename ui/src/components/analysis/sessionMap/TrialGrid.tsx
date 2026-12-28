import { useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { Button } from '@/components/ui/Button';
import type { Clip, Point } from '../traceReview/traceSamples';
import { suffix } from '../traceReview/traceDisplay';
import { contrastMap, type Attempt, type Cell, type Settings } from './measurements';

function signed(value: number) {
  const sign = value > 0 ? '+' : value < 0 ? '−' : '';
  return sign + Number(Math.abs(value).toPrecision(6));
}

function color(delta: number | null, limit: number) {
  if (delta === null) return '#273041';
  if (delta === 0) return '#eef2f6';
  const hue = delta > 0 ? 33 : 202;
  const lightness = 96 - 33 * Math.abs(delta / limit);
  return 'hsl(' + hue + ' 87% ' + lightness + '%)';
}

function value(point: Point | null, unit: string) {
  if (!point) return 'outside recording';
  const n = point.value === null ? 'missing' : Number(point.value.toPrecision(6)) + suffix(unit);
  return n + ' at ' + point.ms + ' ms';
}

function summary(cell: Cell, unit: string) {
  return cell.delta === null ? cell.reason : signed(cell.delta) + suffix(unit);
}

export function TrialGrid({
  reference,
  attempts,
  settings,
}: {
  reference: Clip;
  attempts: Attempt[];
  settings: Settings;
}) {
  const { rows, limit, offsets, support } = useMemo(
    () => contrastMap(reference, attempts, settings),
    [reference, attempts, settings],
  );
  const [[r, c], choose] = useState([0, 5]);
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const unit = reference.channels.get(settings.channel)!.unit;
  const selected = rows[r].cells[c];
  const viewport = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const container = viewport.current;
    if (container)
      container.scrollLeft = Math.max(0, (container.scrollWidth - container.clientWidth) / 2);
  }, []);
  const scale =
    limit > 0
      ? 'Scale ±' + Number(limit.toPrecision(5)) + suffix(unit)
      : support.some(Boolean)
        ? 'All supported differences are zero.'
        : 'No supported comparisons. Check timing and exclusions.';

  function move(e: KeyboardEvent, row: number, col: number) {
    const next: Record<string, number[]> = {
      ArrowLeft: [row, col - 1],
      ArrowRight: [row, col + 1],
      ArrowDown: [row + 1, col],
      ArrowUp: [row - 1, col],
      Home: [row, 0],
      End: [row, offsets.length - 1],
    };
    const target = next[e.key];
    if (!target) return;
    e.preventDefault();
    const [i, j] = target;
    if (i >= 0 && i < rows.length && j >= 0 && j < offsets.length)
      buttons.current[i * offsets.length + j]?.focus();
  }

  return (
    <>
      <div
        role="status"
        className="space-y-1 rounded-lg border border-token-border bg-surface p-3 text-sm tabular-nums"
      >
        <p className="flex flex-wrap items-baseline justify-between gap-x-2">
          <strong>
            Attempt {r + 1} · {signed(offsets[c])} ms
          </strong>
          <span>
            {support[c]} of {rows.length} paired here
          </span>
        </p>
        <p className="text-xl font-semibold">{summary(selected, unit)}</p>
        <p>
          Reference {value(selected.reference, unit)}
          <br />
          Attempt {r + 1} {rows[r].reason ?? value(selected.attempt, unit)}
        </p>
        <div className="flex gap-0.5 sm:hidden" aria-hidden="true">
          {rows[r].cells.map(({ delta }, i) => (
            <span
              key={i}
              className="h-3 flex-1 rounded-sm"
              style={{
                backgroundColor: color(delta, limit),
                outline: i === c ? '2px solid currentColor' : undefined,
              }}
            />
          ))}
        </div>
        {selected.delta !== null && (
          <details>
            <summary className="cursor-pointer">Stored Values</summary>
            {selected.attempt?.value} − ({selected.reference?.value}) = {selected.delta}
            {suffix(unit)}
          </details>
        )}
      </div>
      <p className="text-xs">
        Attempt minus reference · {scale}
        <br />
        Blue − lower · Orange + higher · = equal · × unavailable. Scroll or use arrow keys.
      </p>
      <div
        className="max-h-[22rem] max-w-full overflow-auto rounded-lg border border-token-border"
        ref={viewport}
        role="region"
        aria-label="Session Measurements"
        tabIndex={0}
        style={{ scrollPaddingTop: 44, scrollPaddingLeft: 50 }}
      >
        <table className="w-full border-separate border-spacing-0.5 text-center text-xs tabular-nums">
          <caption className="sr-only">
            Attempt minus reference by offset from {settings.event}, in milliseconds
          </caption>
          <thead className="sticky top-0 z-10 bg-surface">
            <tr>
              <th scope="col" className="sticky left-0 z-10 bg-surface">
                Trial
              </th>
              {offsets.map((ms) => (
                <th key={ms} scope="col" className="h-9">
                  {ms === 0 ? '0 ms' : signed(ms)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(({ cells }, i) => (
              <tr key={i}>
                <th scope="row" className="sticky left-0 z-[1] min-w-10 bg-surface">
                  {i + 1}
                </th>
                {cells.map((cell, j) => {
                  const active = i === r && j === c;
                  const name =
                    'Attempt ' + (i + 1) + ', ' + offsets[j] + ' ms, ' + summary(cell, unit);
                  const n = cell.delta;
                  return (
                    <td key={j}>
                      <Button
                        variant="ghost"
                        className="size-11 w-full min-w-11 font-bold focus-visible:ring-inset"
                        style={{
                          backgroundColor: color(n, limit),
                          color: n === null ? 'white' : 'black',
                          boxShadow: active
                            ? 'inset 0 0 0 2px black, inset 0 0 0 4px white'
                            : undefined,
                        }}
                        aria-label={name}
                        title={name}
                        aria-pressed={active}
                        tabIndex={active ? 0 : -1}
                        ref={(el) => {
                          buttons.current[i * offsets.length + j] = el;
                        }}
                        onKeyDown={(e) => move(e, i, j)}
                        onFocus={() => choose([i, j])}
                        onClick={() => choose([i, j])}
                      >
                        {n === null ? '×' : n > 0 ? '+' : n < 0 ? '−' : '='}
                      </Button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
