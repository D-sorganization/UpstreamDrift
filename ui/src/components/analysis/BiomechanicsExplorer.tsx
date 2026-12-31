/** Scientific values and conversions are supplied by the shared Python service. */
import { PlotLayoutPanel } from './plotLayout/PlotLayoutPanel';
import { axisText, chartDomain, validLimits, type Layout, type Plot } from './plotLayout/layout';
import { SessionMap } from './sessionMap/SessionMap';
import { TraceReview } from './traceReview/TraceReview';
import { SignalStrips } from './signalStrips/SignalStrips';
import { useRef, useState } from 'react';
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiFetch } from '@/api/fetch';

interface Result extends Plot {
  times: number[]; source: string;
  unavailable: Record<string, string>; events?: Record<string, number>;
  summaries?: Record<string, number>;
}
const COLORS = ['#60a5fa', '#34d399', '#fbbf24', '#f87171', '#a78bfa'];

function download(content: string, filename: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement('a');
  anchor.href = url; anchor.download = filename; anchor.click();
  URL.revokeObjectURL(url);
}

export function BiomechanicsExplorer() {
  const [raw, setRaw] = useState<unknown>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [layout, apply] = useState<Layout>({
    selected: [], colors: {}, axes: [], min: '', max: '', showEvents: true,
  });
  const { selected, colors, min, max, showEvents } = layout;
  const [unit, setUnit] = useState('deg');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const plots = useRef<HTMLDivElement>(null);
  const validRange = validLimits(layout);

  async function display(value: unknown, angleUnit = unit, preserveSelection = false) {
    const prepared = await apiFetch<Result>('/api/biomechanics/display', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ result: value, angle_unit: angleUnit }),
    });
    const names = Object.keys(prepared.channels);
    const available = new Set(Object.values(prepared.channels).map((c) => c.unit));
    const keep = preserveSelection && selected.every((name) => names.includes(name));
    // Commit the display unit and its data together. Never reuse degree bounds in radians.
    setUnit(angleUnit);
    setRaw(value);
    setResult(prepared);
    apply({
      selected: keep ? selected : names.slice(0, 4),
      colors: Object.fromEntries(names.map((name, index) => [
        name, (keep && colors[name]) || COLORS[index % COLORS.length],
      ])),
      min: '', max: '', showEvents,
      axes: keep ? layout.axes.filter((a) => available.has(a.unit)) : [],
    });
  }
  async function run(operation: () => Promise<void>) {
    setBusy(true); setError('');
    try { await operation(); }
    catch (e) { setError(e instanceof Error ? e.message : 'Unable to Load Biomechanics'); }
    finally { setBusy(false); }
  }
  const units = [...new Set(selected.map((key) => result?.channels[key]?.unit).filter((u): u is string => Boolean(u)))];
  const rows = result?.times.map((time, index) => ({
    time, ...Object.fromEntries(selected.map((key) => [key, result.channels[key].values[index]])),
  })) ?? [];

  return <section className="space-y-3 p-3" aria-label="Biomechanics Explorer">
    <h3 className="font-semibold">Biomechanics Explorer</h3>
    <TraceReview />
    <SessionMap />
    <p className="text-sm text-token-muted">Compare joint conventions, segment motion, golf metrics and centers of mass. Missing samples remain gaps. Each unit has its own plot.</p>
    <div className="flex flex-wrap gap-3">
      <label className="min-w-0 max-w-full">Import Model Binding<input className="max-w-full" aria-label="Import Model Binding JSON" type="file" accept=".json,application/json" disabled={busy} onChange={(event) => {
        const file = event.target.files?.[0];
        if (file) void run(async () => {
          const binding = JSON.parse(await file.text());
          await apiFetch('/api/biomechanics/bindings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(binding) });
          setNotice('Model Binding Loaded. Start a New Simulation, Then Load Recorded Biomechanics.');
        });
      }} /></label>
      <button disabled={busy} onClick={() => void run(async () => display(await apiFetch('/api/biomechanics/results')))}>Load Recorded Biomechanics</button>
      <label className="min-w-0 max-w-full">Import Trajectory or Result JSON<input className="max-w-full" aria-label="Import Biomechanics JSON" type="file" accept=".json,application/json" disabled={busy} onChange={(event) => {
        const file = event.target.files?.[0];
        if (file) void run(async () => {
          const payload = JSON.parse(await file.text());
          const computed = payload.channels ? payload : await apiFetch('/api/biomechanics/compute', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
          });
          await display(computed);
        });
      }} /></label>
      <label>Angle Units<select aria-label="Angle Units" value={unit} disabled={busy} onChange={(event) => {
        const next = event.target.value;
        if (raw) void run(() => display(raw, next, true));
        else setUnit(next);
      }}><option value="deg">Degrees</option><option value="rad">Radians</option></select></label>
    </div>
    {busy && <p role="status">Loading Biomechanics…</p>}
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert">{error}</p>}
    {result && <>
      <p className="text-xs">Source: {result.source}</p>
      <SignalStrips
        trial={result}
        selected={selected}
        colors={Object.fromEntries(Object.keys(result.channels).map((key, i) => [
          key, colors[key] ?? COLORS[i % COLORS.length],
        ]))}
      />
      <details><summary>Availability and Definitions</summary>
        {Object.entries(result.unavailable ?? {}).map(([key, reason]) => <p key={key}>{key}: {reason}</p>)}
        {Object.entries(result.channels).map(([key, channel]) => <p key={key}>{key}: {channel.definition} · Frame: {channel.frame} · Unit: {channel.unit}</p>)}
        {Object.entries(result.summaries ?? {}).map(([key, value]) => <p key={key}>{key}: {value} (Canonical Units)</p>)}
      </details>
      <fieldset disabled={busy} className="max-h-48 overflow-auto"><legend>Channels</legend>
        {Object.entries(result.channels).map(([key, channel], index) => <div key={key} className="flex gap-2">
          <label><input aria-label={`Select ${key}`} type="checkbox" checked={selected.includes(key)} onChange={(event) => apply({ ...layout, selected: event.target.checked ? [...selected, key] : selected.filter((name) => name !== key) })} /> {key} ({channel.unit})</label>
          <input aria-label={`Color for ${key}`} type="color" value={colors[key] ?? COLORS[index % COLORS.length]} onChange={(event) => apply({ ...layout, colors: { ...colors, [key]: event.target.value } })} />
        </div>)}
      </fieldset>
      <div className="flex flex-wrap gap-3">
        <label>Y Minimum<input aria-label="Y Minimum" disabled={busy} type="number" value={min} onChange={(event) => apply({ ...layout, min: event.target.value })} placeholder="Auto" /></label>
        <label>Y Maximum<input aria-label="Y Maximum" disabled={busy} type="number" value={max} onChange={(event) => apply({ ...layout, max: event.target.value })} placeholder="Auto" /></label>
        <label><input type="checkbox" disabled={busy} checked={showEvents} onChange={(event) => apply({ ...layout, showEvents: event.target.checked })} /> Show Events</label>
      </div>
      {!validRange && <p role="alert">Y Minimum Must Be Less Than Y Maximum.</p>}
      <PlotLayoutPanel plot={result} layout={layout} apply={(next) => apply({ ...next, colors: { ...colors, ...next.colors } })} busy={busy} run={run} />
      <div ref={plots}>{units.map((axisUnit) => <div key={axisUnit} className="h-80" aria-label={`Biomechanics Plot (${axisUnit})`}>
        <ResponsiveContainer width="100%" height="100%"><LineChart data={rows} margin={{ bottom: 8, left: 6, right: 22 }}>
          <CartesianGrid stroke="#64748b" strokeDasharray="3 3" />
          <XAxis dataKey="time" type="number" height={42} tick={{ fontSize: 11 }} tickFormatter={axisText} domain={['dataMin', 'dataMax']} label={{ value: 'Time (s)', position: 'insideBottom', offset: 0 }} />
          <YAxis width={80} tick={{ fontSize: 11 }} tickFormatter={axisText} label={{ value: axisUnit, angle: -90, position: 'insideLeft' }} domain={chartDomain(layout, axisUnit, result)} allowDataOverflow />
          <Tooltip /><Legend verticalAlign="top" wrapperStyle={{ paddingBottom: 10, fontSize: 12 }} />
          {selected.filter((key) => result.channels[key].unit === axisUnit).map((key) => <Line key={key} dataKey={key} name={key} type="linear" connectNulls={false} dot={false} isAnimationActive={false} stroke={colors[key] ?? COLORS[Object.keys(result.channels).indexOf(key) % COLORS.length]} />)}
          {showEvents && Object.entries(result.events ?? {}).map(([name, time]) => <ReferenceLine key={name} x={time} label={name} strokeDasharray="4 4" />)}
        </LineChart></ResponsiveContainer>
      </div>)}</div>
      <button disabled={!selected.length} onClick={() => {
        const quote = (value: unknown) => `"${String(value ?? '').replace(/"/g, '""')}"`;
        const header = ['Time (s)', ...selected.map((key) => `${key} (${result.channels[key].unit})`)];
        const data = result.times.map((time, i) => [time, ...selected.map((key) => result.channels[key].values[i])]);
        download([header, ...data].map((row) => row.map(quote).join(',')).join('\r\n'), 'biomechanics.csv', 'text/csv');
      }}>Export CSV</button>
      <button disabled={!selected.length} onClick={() => {
        plots.current?.querySelectorAll('svg.recharts-surface').forEach((svg, index) => download(new XMLSerializer().serializeToString(svg), `biomechanics-${index + 1}.svg`, 'image/svg+xml'));
      }}>Export Plots (SVG)</button>
      <button onClick={() => download(JSON.stringify(raw, null, 2), 'biomechanics-result.json', 'application/json')}>Export Result JSON</button>
    </>}
  </section>;
}
