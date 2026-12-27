import { useEffect, useMemo, useState } from 'react';
import { fetchErrorMap, type MarkerErrorData } from '@/api/markerErrorMap';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { Input } from '@/components/ui/Input';
import { HeatGrid, Legend } from './HeatGrid';
import { formatDistance, inspectMap, type MarkerRow } from './series';

const peakButton = 'flex-col gap-0.5 !px-1 @lg:flex-row @lg:gap-1';
const maxValue = (row: MarkerRow) => (row.peak === null ? -1 : (row.values[row.peak] ?? -1));

function useRows(rows: MarkerRow[], query: string, sort: string) {
  return useMemo(() => {
    const needle = query.trim().toLowerCase();
    const shown = rows.filter((row) => row.name.toLowerCase().includes(needle));
    if (sort === 'peak') shown.sort((a, b) => maxValue(b) - maxValue(a));
    if (sort === 'coverage') shown.sort((a, b) => a.observed - b.observed);
    return shown;
  }, [rows, query, sort]);
}

export function MarkerInspector({ data }: { data: MarkerErrorData }) {
  const { rows, peak, rmsPeak, observed } = useMemo(() => inspectMap(data), [data]);
  const [marker, setMarker] = useState(peak?.marker ?? 0);
  const [frame, setFrame] = useState(peak?.frame ?? 0);
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState('peak');
  const [scale, setScale] = useState('auto');
  const [statistic, setStatistic] = useState<'maximum' | 'rms'>('maximum');
  const [resolution, setResolution] = useState('96');
  const shown = useRows(rows, query, sort);
  if (!peak || rmsPeak === null) return <p>No observed pairs in this recording.</p>;
  const clock = data.time_s;
  const size = clock.length === 1 ? 1 : Number(resolution);
  const row = rows[marker];
  const value = row.values[frame];
  const ceiling = scale === 'auto' ? peak.value : Number(scale) / 1000;
  const support = data.distances_m[frame].filter((d) => d !== null).length;
  function pick(index: number, next: number) {
    setMarker(index);
    setFrame(next);
  }
  return (
    <div className="@container space-y-2 text-sm tabular-nums">
      <p className="text-xs text-token-muted">
        {rows.length} markers · {observed.toLocaleString()} of{' '}
        {(clock.length * rows.length).toLocaleString()} pairs observed · {data.layout} archive
      </p>
      {peak.value === 0 && (
        <p className="font-semibold text-token-text">
          All observed distances are zero. Check for copied targets or a shared source before
          interpreting this fit.
        </p>
      )}
      <div className="grid grid-cols-3 gap-1">
        <Button
          size="sm"
          className={peakButton}
          variant="secondary"
          onClick={() => {
            setQuery('');
            pick(peak.marker, peak.frame);
          }}
        >
          <span>Largest distance</span> {formatDistance(peak.value)}
        </Button>
        <Button
          size="sm"
          className={peakButton}
          variant="secondary"
          onClick={() => setFrame(rmsPeak)}
        >
          <span>Largest frame RMS</span> {formatDistance(data.frame_rms_m[rmsPeak])}
        </Button>
        <Button
          size="sm"
          className={peakButton}
          variant="secondary"
          disabled={row.peak === null}
          disabledReason="No observations for this marker."
          onClick={() => {
            setQuery('');
            if (row.peak !== null) setFrame(row.peak);
          }}
        >
          <span>Marker peak</span> {formatDistance(row.peak === null ? null : row.values[row.peak])}
        </Button>
      </div>
      <div className="sticky top-0 z-10 rounded-lg bg-canvas px-3 py-2">
        <div role="status" className="flex flex-wrap justify-between gap-x-4 gap-y-1">
          <strong className="break-all text-token-text">
            {row.name} · {value === null ? 'unobserved' : formatDistance(value)}
          </strong>
          <span>
            Frame RMS · {formatDistance(data.frame_rms_m[frame])} ({support}/{rows.length})
          </span>
        </div>
        <input
          className="w-full touch-target accent-cyan-400"
          aria-label="Recorded frame"
          aria-valuetext={'Frame ' + (frame + 1) + ' of ' + clock.length}
          type="range"
          value={frame}
          min={0}
          max={clock.length - 1}
          onChange={(e) => setFrame(Number(e.target.value))}
        />
        <div className="flex justify-between flex-wrap gap-1 text-xs">
          <span>
            Frame {frame + 1} of {clock.length}
          </span>
          <span>{clock[frame].toFixed(4)} s</span>
        </div>
      </div>
      <details className="text-xs text-token-muted">
        <summary className="cursor-pointer touch-target py-2 font-medium">
          Map options · {statistic === 'maximum' ? 'Max' : 'RMS'} ·{' '}
          {size === 1 ? '1 bin' : size + ' bins'} {query.trim() ? '· filtered' : ''}
        </summary>
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,7.25rem),1fr))] gap-2">
          <label>
            Find marker
            <Input
              inputSize="sm"
              className="block w-full"
              type="search"
              placeholder="All markers"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <label>
            Row order
            <Select
              inputSize="sm"
              className="block w-full"
              value={sort}
              onChange={(e) => setSort(e.target.value)}
            >
              <option value="peak">Peak first</option>
              <option value="coverage">Sparse first</option>
              <option value="source">Source order</option>
            </Select>
          </label>
          <label>
            Cell statistic
            <Select
              inputSize="sm"
              className="block w-full"
              value={statistic}
              onChange={(e) => setStatistic(e.target.value === 'rms' ? 'rms' : 'maximum')}
            >
              <option value="maximum">Maximum</option>
              <option value="rms">RMS</option>
            </Select>
          </label>
          <label>
            Color ceiling
            <Select
              inputSize="sm"
              className="block w-full"
              value={scale}
              onChange={(e) => setScale(e.target.value)}
            >
              <option value="auto">Fit peak</option>
              {[10, 25, 50, 100, 250, 500].map((n) => (
                <option key={n} value={n}>
                  {n} mm
                </option>
              ))}
            </Select>
          </label>
          {clock.length > 1 && (
            <label>
              Time bins
              <Select
                inputSize="sm"
                className="block w-full"
                value={resolution}
                onChange={(e) => setResolution(e.target.value)}
              >
                {[32, 64, 96, 160].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </Select>
            </label>
          )}
        </div>
        <p className="py-2">
          Each cell summarizes observed distances in an equal time interval. Values above the
          ceiling share the brightest color. The slider steps by frame.
        </p>
      </details>
      <Legend ceiling={ceiling} />
      <p className="text-xs text-token-muted">
        Select a marker or tap its row for the nearest recorded frame.
      </p>
      {shown.length ? (
        <HeatGrid
          clock={clock}
          rows={shown}
          active={marker}
          frame={frame}
          onPick={pick}
          ceiling={ceiling}
          statistic={statistic}
          size={size}
        />
      ) : (
        <p>No marker matches this search.</p>
      )}
    </div>
  );
}

function LoadedMap({ runId }: { runId: string }) {
  const [data, setData] = useState<MarkerErrorData | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // Skip effects torn down in the same turn, including a Strict Mode remount.
    queueMicrotask(() => {
      if (signal.aborted) return;
      fetchErrorMap(runId, signal)
        .then((result) => {
          if (!signal.aborted) setData(result);
        })
        .catch(() => {
          if (!signal.aborted) setFailed(true);
        });
    });
    return () => controller.abort();
  }, [runId]);
  if (failed)
    return (
      <p role="alert">
        Marker errors unavailable. This local view needs paired markers, recorded times and an
        explicit validity mask. Close and reopen to retry.
      </p>
    );
  return data ? <MarkerInspector data={data} /> : <p>Reading marker errors…</p>;
}

export function ErrorMap({ runId, verdict }: { runId: string; verdict: string }) {
  const [open, setOpen] = useState(false);
  return (
    <section
      aria-label="Marker error map"
      className="shrink-0 rounded-lg border border-token-border bg-surface text-token-text p-3 text-sm space-y-3"
    >
      <div className="flex flex-wrap items-center gap-2 justify-between">
        <Button variant="secondary" size="sm" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? 'Hide marker errors' : 'Inspect marker errors'}
        </Button>
        <span className="text-xs text-token-muted">Model to target · mm</span>
      </div>
      {open && (
        <>
          <p className="text-xs text-token-muted">
            Ledger · {verdict}. Marker distances alone cannot validate physics or rate a golfer.
          </p>
          <LoadedMap key={runId} runId={runId} />
        </>
      )}
    </section>
  );
}
